from __future__ import annotations

import asyncio
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from pear.agent_loop.episode import Episode
from pear.envs.libero_atomic import episodes, tasks
from pear.envs.libero_atomic.env import AtomicTaskEnv, CallLimit
from pear.envs.libero_atomic.tool import AtomicTool
from pear.envs.libero_pro.env import LiberoProEnv
from pear.utils.episode_files import read_episodes

MOVE = {"arm": {"x": 1.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 0.0}}
CLOSE = {**MOVE, "gripper": {"width": -8.0}}
OPEN = {**MOVE, "gripper": {"width": 8.0}}
# libero_10/4: the white mug on the left plate, then the yellow and white mug on the right plate
MUGS = tasks.steps("libero_10", 4)
# libero_10/8: either moka pot onto the stove, then the stove on
POTS = tasks.steps("libero_10", 8)


def probe(holds: list[bool], preds: list[bool] | None = None, rose=(), lifted=()) -> dict:
    """An end probe's result (AtomicEnv._probe) with the given readings."""
    return {"holds": holds, "preds": holds if preds is None else preds, "rose": list(rose), "lifted": list(lifted)}


# ---- the tasks and the judge ----


def test_a_place_reads_what_the_gripper_holds_and_its_sides_mirrored_once():
    place = tasks.assign(MUGS, [False, False], ["porcelain_mug_1"])

    assert (place["type"], place["step"], place["final"]) == ("place", 0, False)
    assert tasks.task_text(place) == "The white mug is already in the gripper. Place it on the left plate"
    # the frames are rotated 180 degrees: the scene's left plate is on the right of the image
    assert tasks.instruction(place) == "The white mug is already in the gripper. Place it on the right plate"


def test_the_task_at_a_start_is_the_carried_object_s_place_else_the_first_unfinished_step():
    assert tasks.assign(MUGS, [False, False], [])["type"] == "grasp"
    assert tasks.assign(MUGS, [True, False], [])["step"] == 1
    assert tasks.assign(MUGS, [True, False], ["white_yellow_mug_1"])["final"]
    assert tasks.assign(MUGS, [True, True], []) is None
    # libero_goal/3: the open drawer is a precondition, never final, and the bowl's place completes the task alone
    drawer = tasks.steps("libero_goal", 3)
    assert tasks.assign(drawer, [False, False], [])["final"] is False
    assert tasks.assign(drawer, [False, False], ["akita_black_bowl_1"])["final"]


def test_the_env_s_goal_ends_a_final_step_by_libero_s_criterion_and_a_middle_place_never():
    grasp = tasks.assign(MUGS, [False, False], [])
    middle_place = tasks.assign(MUGS, [False, False], ["porcelain_mug_1"])
    final_place = tasks.assign(MUGS, [True, False], ["white_yellow_mug_1"])
    middle_unary = tasks.assign(POTS, [True, True, False], [])
    middle_unary = {**middle_unary, "final": False}

    assert tasks.attempt_goal(grasp) is None
    assert tasks.attempt_goal(middle_place) == []
    assert tasks.attempt_goal(final_place) is None
    assert tasks.attempt_goal(middle_unary) == [["turnon", "flat_stove_1"]]


def test_a_grasp_ends_at_its_close_a_place_at_its_release_and_a_unary_task_at_neither():
    grasp, place = tasks.assign(MUGS, [False, False], []), tasks.assign(MUGS, [False, False], ["porcelain_mug_1"])
    unary = tasks.assign(tasks.steps("libero_goal", 7), [False], [])

    assert tasks.ends_attempt(grasp, CLOSE) and not tasks.ends_attempt(grasp, OPEN)
    assert tasks.ends_attempt(place, OPEN) and not tasks.ends_attempt(place, CLOSE)
    assert not tasks.ends_attempt(unary, CLOSE) and not tasks.ends_attempt(unary, OPEN)


@pytest.mark.parametrize("width", [-0.15, -0.9, -8.0])
def test_any_close_ends_a_grasp_as_the_controller_closes_the_gripper_all_the_way_for_it(width):
    grasp = tasks.assign(MUGS, [False, False], [])

    assert tasks.ends_attempt(grasp, {**MOVE, "gripper": {"width": width}})


@pytest.mark.parametrize("width", [0.4, 8.0])
def test_any_release_ends_a_place_and_lets_its_object_go(width):
    place = tasks.assign(MUGS, [False, False], ["porcelain_mug_1"])
    release = {**MOVE, "gripper": {"width": width}}

    assert tasks.ends_attempt(place, release)
    assert tasks.judge(MUGS, [False, False], place, probe([True, False]), release)


@pytest.mark.parametrize("width", [0.0, -0.0])
def test_a_held_gripper_ends_neither_a_grasp_nor_a_place(width):
    grasp, place = tasks.assign(MUGS, [False, False], []), tasks.assign(MUGS, [False, False], ["porcelain_mug_1"])
    hold = {**MOVE, "gripper": {"width": width}}

    assert not tasks.ends_attempt(grasp, hold) and not tasks.ends_attempt(place, hold)
    assert not tasks.judge(MUGS, [False, False], place, probe([True, False]), hold)  # it never let go


def test_a_grasp_succeeds_with_an_object_its_instruction_names_and_nothing_undone():
    grasp = tasks.assign(MUGS, [False, False], [])
    second = tasks.assign(MUGS, [True, False], [])
    end = tasks.end_probe(MUGS, [False, False], grasp)

    assert end["lift"] == ["porcelain_mug_1"]
    assert tasks.judge(MUGS, [False, False], grasp, probe([False, False], lifted=["porcelain_mug_1"]), CLOSE)
    # the other mug is not the instructed one
    assert not tasks.judge(MUGS, [False, False], grasp, probe([False, False], rose=["white_yellow_mug_1"]), CLOSE)
    # the first mug knocked off its plate on the way: undone
    assert not tasks.judge(MUGS, [True, False], second, probe([False, False], lifted=["white_yellow_mug_1"]), CLOSE)


def test_either_moka_pot_is_the_one_a_grasp_asks_for():
    grasp = tasks.assign(POTS, [False, False, False], [])

    assert tasks.grasp_targets(POTS, [False, False, False], grasp) == ["moka_pot_1", "moka_pot_2"]
    assert tasks.judge(POTS, [False, False, False], grasp, probe([False] * 3, lifted=["moka_pot_2"]), CLOSE)


def test_a_middle_place_succeeds_released_on_its_target_with_the_object_left_behind():
    place = tasks.assign(MUGS, [False, False], ["porcelain_mug_1"])
    on_plate = probe([True, False])

    assert tasks.end_probe(MUGS, [False, False], place)["lift"] == ["porcelain_mug_1"]
    assert tasks.judge(MUGS, [False, False], place, on_plate, OPEN)
    assert not tasks.judge(MUGS, [False, False], place, on_plate, MOVE)  # it never let go
    assert not tasks.judge(MUGS, [False, False], place, probe([True, False], lifted=["porcelain_mug_1"]), OPEN)
    assert not tasks.judge(MUGS, [False, False], place, probe([False, False]), OPEN)


def test_a_final_step_succeeds_when_the_whole_goal_holds():
    place = tasks.assign(MUGS, [True, False], ["white_yellow_mug_1"])

    assert "lift" not in tasks.end_probe(MUGS, [True, False], place)
    assert tasks.judge(MUGS, [True, False], place, probe([True, True]), OPEN)
    assert not tasks.judge(MUGS, [True, False], place, probe([False, True]), OPEN)


# ---- the episode file ----


def start(**fields) -> dict:
    """A row of the dataset's starts: the demonstration start of libero_10/4's first place."""
    task = tasks.assign(MUGS, [False, False], ["porcelain_mug_1"])
    row = {
        "id": "demo:libero_10/4/demo_0/t60",
        "suite": "libero_10",
        "task_id": 4,
        "type": "place",
        "step_index": 0,
        "instruction": tasks.instruction(task),
        "goal": task["goal"],
        "completes_task": False,
        "steps_done": [False, False],
        "start_kind": "place_close",
        "source": "demo",
        "source_trial": None,
        "sim_state": [0.5, 1.5, 2.5],
        "gripper_command": 1.0,
    }
    return {**row, **fields}


TRIAL_START = {"id": "trial:libero_10/4/tr7", "source": "trial", "source_trial": 7, "sim_state": None}


def written_env_args(path) -> list[dict]:
    """The env args of an episode file's episodes, which the family's env class takes."""
    constructor = inspect.signature(AtomicTaskEnv.__init__)
    specs = list(read_episodes(path))
    for spec in specs:
        assert spec.env_class == f"{AtomicTaskEnv.__module__}.{AtomicTaskEnv.__qualname__}"
        constructor.bind(None, **spec.env_args)
    return [spec.env_args for spec in specs]


def test_a_start_becomes_an_episode_of_the_family_s_env_class(tmp_path):
    episode_file = episodes.write_episodes([start(), start(**TRIAL_START)], tmp_path)

    from_demo, from_trial = written_env_args(episode_file)
    assert from_demo["task"] == tasks.assign(MUGS, [False, False], ["porcelain_mug_1"])
    assert (from_demo["start_holds"], from_demo["kind"]) == ([False, False], "place_close")
    assert AtomicTaskEnv.metric_groups(from_demo) == ("type/place", "kind/place_close")
    assert AtomicTaskEnv.task_path(from_demo) == ("libero_10", "libero_10/task_4")
    # a trial start is LIBERO's own initial state, which the simulator loads by the trial's number
    assert from_trial["trial_id"] == 7 and "demo" not in from_trial


def test_the_state_files_hold_each_demonstration_start_where_the_env_reads_it(tmp_path):
    starts = [start(), start(id="demo:2", sim_state=[3.0, 4.0, 5.0], gripper_command=-1.0)]

    env_args = written_env_args(episodes.write_episodes(starts, tmp_path))

    for row, args in zip(starts, env_args, strict=True):
        demo = args["demo"]
        with np.load(demo["npz"]) as states:
            assert states["states"][demo["t"]].tolist() == row["sim_state"]
            assert states["actions"][demo["t"] - 1, -1] == row["gripper_command"]  # the command before the start


def test_a_start_whose_instruction_is_not_its_task_s_is_refused(tmp_path):
    with pytest.raises(ValueError, match="instruction"):
        episodes.write_episodes([start(instruction="place the white mug on the left plate")], tmp_path)


def test_a_folder_that_is_not_the_dataset_s_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="LIBERO-Atomic"):
        episodes.read_starts(tmp_path)


# ---- the env's attempt, the simulator stood in for ----


class Scene:
    """What the stand-in of LiberoProEnv.rollout returns: each action two native steps; ``done`` ends one there."""

    def __init__(self) -> None:
        self.done, self.rewards, self.probes = False, [0.0, 0.0], []

    def rollout(self, env, history, action) -> dict:
        actions = [] if action is None else [[0.0] * 7] * 2
        return {
            "images": None if self.done else ["agentview", "wrist"],
            "state": {"arm": {"x": float(len(history))}},
            "actions": actions,
            "rewards": self.rewards[: len(actions)],
            "done": self.done,
            "executed": len(actions),
            "outcome": None if action is None else "reached",
            "instruction": env._instruction(),
        }


@pytest.fixture
def scene(monkeypatch) -> Scene:
    scene = Scene()
    monkeypatch.setattr(LiberoProEnv, "_bind_rendering", lambda self: None)  # no simulator on the CPU tests' side
    monkeypatch.setattr(LiberoProEnv, "rollout", lambda env, history, action: scene.rollout(env, history, action))

    def fake_probe(env, history, predicates, lift_names=(), settle=None):
        scene.probes.append((len(history), predicates, list(lift_names)))
        return probe([True, False], lifted=[])

    monkeypatch.setattr(AtomicTaskEnv, "_probe", fake_probe)
    return scene


def env(**task_fields) -> AtomicTaskEnv:
    env_args = episodes.env_args(start(**TRIAL_START), episodes.StateFiles(Path()))
    return AtomicTaskEnv(**{**env_args, "task": {**env_args["task"], **task_fields}})


def test_the_start_s_observation_asks_for_the_task(scene):
    result = env().rollout([], None)

    assert result["instruction"] == "The white mug is already in the gripper. Place it on the left plate"
    assert result["atomic_end"] is None and not result["done"]


def test_an_action_that_ends_nothing_goes_on(scene):
    result = env().rollout([], {"action": MOVE, "turn": 1})

    assert not result["done"] and result["images"] and result["atomic_end"] is None
    assert scene.probes == []


def test_a_release_ends_the_attempt_with_its_end_probe_s_verdict_on_the_last_native_action(scene):
    result = env().rollout([[0.0] * 7] * 3, {"action": OPEN, "turn": 4})

    # the probe replays the history and the action's two native steps, and lifts the placed object
    assert scene.probes == [(5, [step["pred"] for step in MUGS], ["porcelain_mug_1"])]
    assert result["done"] and result["images"] is None and result["atomic_end"] == "gripper"
    assert result["rewards"] == [0.0, 1.0] and Episode.is_success(result)
    assert result["atomic_probe"]["holds"] == [True, False]


def test_the_turn_cap_ends_the_attempt_with_no_reward(scene):
    result = env().rollout([], {"action": MOVE, "turn": tasks.CAP})

    assert result["done"] and result["atomic_end"] == "cap" and not Episode.is_success(result)
    assert scene.probes == []


def test_the_env_s_own_end_keeps_its_reward(scene):
    scene.done, scene.rewards = True, [0.0, 1.0]  # the goal held at the second native step

    result = env(final=True).rollout([], {"action": MOVE, "turn": 2})

    assert result["atomic_end"] == "env" and Episode.is_success(result) and scene.probes == []


# ---- the tool ----


class FakeClient:
    """A client that records the actions it is sent."""

    def __init__(self, env_class) -> None:
        self.sent = []

    async def step(self, uid: str, action):
        self.sent.append(action)
        return {
            "images": None,
            "state": None,
            "actions": [[0.0] * 7],
            "rewards": [0.0],
            "done": False,
            "executed": 1,
            "outcome": "reached",
            "instruction": "",
            "atomic_end": None,
            "atomic_probe": None,
        }


def test_the_tool_sends_each_action_with_its_turn(monkeypatch, tmp_path):
    monkeypatch.setattr(AtomicTaskEnv, "CLIENT_CLASS_PATH", f"{FakeClient.__module__}.{FakeClient.__qualname__}")
    tool = AtomicTool({"env_class": f"{AtomicTaskEnv.__module__}.{AtomicTaskEnv.__qualname__}", "log_dir": tmp_path})
    episode = Episode({"start": "trial:libero_10/4/tr0"})

    async def play():
        for _ in range(2):
            _, result = await tool.step(episode, MOVE)
            episode.update(result)

    asyncio.run(play())

    assert tool.client.sent == [{"action": MOVE, "turn": 1}, {"action": MOVE, "turn": 2}]
    # the call log records the model's action as it gave it, and how the attempt stands
    records = [json.loads(line) for line in next(tmp_path.glob("actions_*.jsonl")).read_text().splitlines()]
    assert [record["action"] for record in records] == [MOVE, MOVE]
    assert all(record["atomic_end"] is None for record in records)


# ---- a simulator process's call limit ----


class Pipe:
    """A process's end of its pipe: the requests it is sent, and what it sends back."""

    def __init__(self, requests: list) -> None:
        self.requests, self.sent = list(requests), []

    def recv(self):
        if not self.requests:
            raise EOFError
        return self.requests.pop(0)

    def send(self, message) -> None:
        self.sent.append(message)


def test_a_simulator_process_ends_its_pipe_after_its_calls():
    pipe = Pipe([{"call": 1}, {"call": 2}, {"call": 3}])
    limit = CallLimit(pipe, calls=2)

    assert [limit.recv(), limit.recv()] == [{"call": 1}, {"call": 2}]
    with pytest.raises(EOFError):  # the third request is not read: the process ends as if its server had closed it
        limit.recv()
    limit.send("reply")
    assert pipe.sent == ["reply"] and pipe.requests == [{"call": 3}]
