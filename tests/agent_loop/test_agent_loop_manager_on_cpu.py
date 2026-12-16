from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import NonTensorStack, TensorDict

from pear.agent_loop import manager as manager_module
from pear.agent_loop.manager import PearAgentLoopManager
from pear.sim.server import ServerPool
from verl.experimental.agent_loop.agent_loop import AgentLoopManager

SERVER_N = "3"  # the tool config's server count, as its environment variable gives it


class RecordedEnv:
    """An env class as the manager finds it in a tool config."""


class RecordingStart:
    """Stands in for ServerPool.start: records each env class and config and returns a pool named after the class."""

    def __init__(self) -> None:
        self.calls: list[tuple[type, dict]] = []

    def __call__(self, env_class: type, config: dict) -> str:
        self.calls.append((env_class, config))
        return f"the pool of {env_class.__name__}"


def test_the_manager_starts_a_pool_for_each_tool_s_env_from_its_resolved_config_and_holds_it(tmp_path, monkeypatch):
    tool_config = tmp_path / "tool_config.yaml"
    tool_config.write_text(
        f"tools:\n  - class_name: pear.envs.tool.EnvironmentTool\n    config:\n"
        f"      env_class: {__name__}.RecordedEnv\n      server_n: ${{oc.env:SIM_SERVER_N}}\n"
    )
    monkeypatch.setenv("SIM_SERVER_N", SERVER_N)
    start = RecordingStart()
    monkeypatch.setattr(ServerPool, "start", start)
    config = OmegaConf.create(
        {"actor_rollout_ref": {"model": {}, "rollout": {"multi_turn": {"tool_config_path": str(tool_config)}}}}
    )

    manager = PearAgentLoopManager(config=config, llm_client=None)

    assert start.calls == [(RecordedEnv, {"env_class": f"{__name__}.RecordedEnv", "server_n": SERVER_N})]
    assert manager.server_pools == ["the pool of RecordedEnv"]


def test_generate_sequences_deals_a_nested_batch_round_robin(monkeypatch):
    """A prompt batch read back from TransferQueue (nested tensor fields) is dealt to the workers row by row, continuing
    from where the previous dispatch stopped, without tensor indexing."""
    calls = []
    manager = PearAgentLoopManager.__new__(PearAgentLoopManager)
    manager.agent_loop_workers = [
        SimpleNamespace(generate_sequences=SimpleNamespace(remote=lambda batch, w=w: calls.append((w, batch))))
        for w in range(3)
    ]
    manager._next_worker = 2
    monkeypatch.setattr(manager_module.ray, "get", lambda refs: refs)
    rows = 5
    prompts = TensorDict(
        {
            "dummy_tensor": torch.nested.as_nested_tensor(
                [torch.ones(1) * i for i in range(rows)], layout=torch.jagged
            ),
            "uid": NonTensorStack(*[f"u{i}" for i in range(rows)]),
        },
        batch_size=rows,
    )

    manager.generate_sequences(prompts)

    assert sorted(w for w, _ in calls) == [0, 1, 2]
    by_worker = {w: batch for w, batch in calls}
    assert [list(by_worker[w]["uid"]) for w in (0, 1, 2)] == [["u1", "u4"], ["u2"], ["u0", "u3"]]
    assert [by_worker[w]["dummy_tensor"].unbind()[0].item() for w in (0, 1, 2)] == [1.0, 2.0, 0.0]
    assert manager._next_worker == (2 + rows) % 3


class RecordingWorkerClass:
    """Stands in for the agent-loop worker's Ray class: records the node each worker is pinned to."""

    def __init__(self) -> None:
        self.nodes: list[tuple[str, bool]] = []

    def options(self, name: str, scheduling_strategy):
        self.nodes.append((scheduling_strategy.node_id, scheduling_strategy.soft))
        return SimpleNamespace(remote=lambda *args: f"worker on {scheduling_strategy.node_id}")


def _placing_manager(resource: str | None, worker_n: int) -> PearAgentLoopManager:
    manager = PearAgentLoopManager.__new__(PearAgentLoopManager)
    manager.config = OmegaConf.create({"agent_loop_node_resource": resource})
    manager.rollout_config = OmegaConf.create({"agent": {"num_workers": worker_n}})
    manager.agent_loop_workers_class = RecordingWorkerClass()
    manager.llm_client = manager.teacher_client = manager.reward_loop_worker_handles = None
    return manager


HEAD, WORKER, GONE = "aa" * 28, "bb" * 28, "cc" * 28  # Ray's node ids: 28 bytes in hex
NODES = [
    {"NodeID": HEAD, "Alive": True, "Resources": {"CPU": 384.0, "trainer": 8.0, "rollout": 8.0}},
    {"NodeID": WORKER, "Alive": True, "Resources": {"CPU": 384.0, "rollout": 8.0, "bulk_memory": 1.0}},
    {"NodeID": GONE, "Alive": False, "Resources": {"CPU": 384.0, "bulk_memory": 1.0}},
]


def test_with_a_node_resource_the_agent_loop_workers_go_only_to_the_machines_that_offer_it(monkeypatch):
    monkeypatch.setattr(manager_module.ray, "nodes", lambda: NODES)
    manager = _placing_manager("bulk_memory", worker_n=3)

    asyncio.run(manager._init_agent_loop_workers())

    assert manager.agent_loop_workers_class.nodes == [(WORKER, False)] * 3
    assert manager.agent_loop_workers == [f"worker on {WORKER}"] * 3


def test_a_node_resource_no_machine_offers_is_refused(monkeypatch):
    monkeypatch.setattr(manager_module.ray, "nodes", lambda: NODES)

    with pytest.raises(ValueError, match="no alive Ray machine offers agent_loop_node_resource 'robolab'"):
        asyncio.run(_placing_manager("robolab", worker_n=3)._init_agent_loop_workers())


def test_without_a_node_resource_the_agent_loop_workers_are_placed_as_verl_places_them(monkeypatch):
    placed = []

    async def verl_placement(self):
        placed.append(self)

    monkeypatch.setattr(AgentLoopManager, "_init_agent_loop_workers", verl_placement)
    manager = _placing_manager(None, worker_n=3)

    asyncio.run(manager._init_agent_loop_workers())

    assert placed == [manager] and manager.agent_loop_workers_class.nodes == []
