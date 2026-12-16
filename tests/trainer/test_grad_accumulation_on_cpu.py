# The tests of an actor update accumulated over chunks of its batch (actor_update_chunks): PearFSDPEngine.train_batch
# adds every chunk's gradients, normalized by the whole batch's loss tokens, and steps the optimizer and the learning
# rate once, as one call with the whole batch would; a GPU backend's rerun of a chunk goes back to the gradients from
# before it; and PearTrainer splits a step's batch into the chunks, tells each the update's tokens and merges their
# metrics.
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from transfer_queue import KVBatchMeta

from pear.trainer import trainer as trainer_module
from pear.trainer.engine import PearFSDPEngine
from pear.trainer.trainer import PearTrainer, merge_chunk_metrics
from verl.utils import tensordict_utils as tu
from verl.workers.engine.fsdp import transformer_impl

# ---- the engine ----


def fake_forward_backward(self, data, loss_function, forward_only=False):
    """verl's FSDP forward and backward in two micro-batches: the batch's loss tokens as batch_num_tokens, then each
    micro-batch's loss (the loss function's) backward."""
    tu.assign_non_tensor(data, batch_num_tokens=int(data["loss_mask"].sum()), dp_size=1)
    metrics = []
    half = len(data) // 2
    for rows in (slice(0, half), slice(half, len(data))):
        micro = data[rows]
        tu.assign_non_tensor(
            micro, batch_num_tokens=tu.get_non_tensor_data(data=data, key="batch_num_tokens", default=None)
        )
        loss, micro_metrics = loss_function(model_output={"y": self.module(micro["x"])}, data=micro, dp_group=None)
        loss.backward()
        metrics.append(micro_metrics)
    return {"metrics": {"actor/pg_loss": [m["actor/pg_loss"] for m in metrics]}}


def token_mean_loss(model_output, data, dp_group=None):
    """A token-mean loss: the squared error of every masked token over the batch's loss tokens."""
    loss_mat = (model_output["y"].squeeze(-1) - data["target"]) ** 2
    loss = (loss_mat * data["loss_mask"]).sum() / tu.get_non_tensor_data(
        data=data, key="batch_num_tokens", default=None
    )
    return loss, {"actor/pg_loss": float(loss)}


class RerunKernels:
    """A GPU backend that gives up the batches run while rerun_at is True: before_rerun(), then the batch again."""

    def __init__(self) -> None:
        self.rerun = False
        self.reruns = 0

    def run_checked(self, run, before_rerun):
        out = run()
        if self.rerun:
            self.reruns += 1
            before_rerun()
            out = run()
        return out


def make_engine(seed: int = 0, kernels=None) -> PearFSDPEngine:
    torch.manual_seed(seed)
    engine = PearFSDPEngine.__new__(PearFSDPEngine)
    engine.module = torch.nn.Linear(3, 1)
    engine.optimizer = torch.optim.SGD(engine.module.parameters(), lr=0.1)
    engine.lr_scheduler = torch.optim.lr_scheduler.StepLR(engine.optimizer, step_size=1, gamma=0.5)
    engine.optimizer_config = SimpleNamespace(clip_grad=1e9)
    engine.engine_config = SimpleNamespace(optimizer_offload_step=False)
    engine._qat_enabled = False
    engine.streamed_adamw = None
    engine.accumulation = None
    engine.kernels = kernels
    engine.use_gpu_backend = kernels is not None
    engine.device_mesh = SimpleNamespace(ndim=1)
    engine.is_mp_src_rank_with_outputs = lambda: True
    return engine


@pytest.fixture(autouse=True)
def fake_fsdp(monkeypatch):
    monkeypatch.setattr(transformer_impl.FSDPEngine, "forward_backward_batch", fake_forward_backward)


def batch(rows: int = 16, seed: int = 1) -> TensorDict:
    g = torch.Generator().manual_seed(seed)
    mask = (torch.rand(rows, 5, generator=g) > 0.3).float()  # uneven loss tokens per row
    return TensorDict(
        {"x": torch.randn(rows, 5, 3, generator=g), "target": torch.randn(rows, 5, generator=g), "loss_mask": mask},
        batch_size=rows,
    )


def run_update(engine: PearFSDPEngine, data: TensorDict, chunks: int, rerun_chunk: int | None = None) -> list:
    """The update as the worker runs it: per chunk, train_batch in train mode, the mode's zero_grad at its end, then
    the learning rate's step."""
    outputs = []
    bounds = np.linspace(0, len(data), chunks + 1).astype(int)
    tokens = int(data["loss_mask"].sum())
    for index, (start, end) in enumerate(zip(bounds, bounds[1:])):
        chunk = data[start:end]
        if chunks > 1:
            tu.assign_non_tensor(
                chunk, grad_accumulation_index=index, grad_accumulation_count=chunks, grad_accumulation_tokens=tokens
            )
        if engine.kernels is not None:
            engine.kernels.rerun = index == rerun_chunk
        outputs.append(engine.train_batch(chunk, token_mean_loss))
        engine.optimizer_zero_grad()  # the train mode's exit
        engine.lr_scheduler_step()
    return outputs


def weights(engine: PearFSDPEngine) -> torch.Tensor:
    return torch.cat([p.detach().flatten() for p in engine.module.parameters()])


@pytest.mark.parametrize("chunks", [2, 4, 8])
def test_an_update_accumulated_over_chunks_is_the_update_on_the_whole_batch(chunks):
    whole, chunked = make_engine(), make_engine()
    data = batch()

    reference = run_update(whole, data, 1)
    outputs = run_update(chunked, data, chunks)

    torch.testing.assert_close(weights(chunked), weights(whole))
    # one optimizer step's gradient norm, on the last chunk; the learning rate stepped once
    assert ["grad_norm" in out["metrics"] for out in outputs] == [False] * (chunks - 1) + [True]
    assert outputs[-1]["metrics"]["grad_norm"] == pytest.approx(reference[0]["metrics"]["grad_norm"], rel=1e-5)
    assert chunked.lr_scheduler.get_last_lr() == whole.lr_scheduler.get_last_lr() == [0.05]
    # the chunks' losses, each over the whole batch's tokens, add up to the whole batch's
    chunk_loss = sum(sum(out["metrics"]["actor/pg_loss"]) for out in outputs)
    assert chunk_loss == pytest.approx(sum(reference[0]["metrics"]["actor/pg_loss"]), rel=1e-5)
    assert chunked.accumulation is None


def test_the_gradients_outlive_the_train_mode_s_zero_grad_between_chunks():
    engine, data = make_engine(), batch()
    first = data[:8]
    tu.assign_non_tensor(first, grad_accumulation_index=0, grad_accumulation_count=2, grad_accumulation_tokens=10)

    engine.train_batch(first, token_mean_loss)
    engine.optimizer_zero_grad()

    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in engine.module.parameters())
    assert engine.accumulation.is_open


@pytest.mark.parametrize("rerun_chunk", [0, 1, 3])
def test_a_rerun_of_a_chunk_on_the_gpu_backend_goes_back_to_the_gradients_from_before_it(rerun_chunk):
    whole, chunked = make_engine(), make_engine(kernels=RerunKernels())
    data = batch()

    run_update(whole, data, 1)
    run_update(chunked, data, 4, rerun_chunk=rerun_chunk)

    assert chunked.kernels.reruns == 1
    torch.testing.assert_close(weights(chunked), weights(whole))


def test_a_rerun_outside_an_accumulation_still_starts_from_zero():
    whole, rerun = make_engine(), make_engine(kernels=RerunKernels())
    data = batch()

    run_update(whole, data, 1)
    run_update(rerun, data, 1, rerun_chunk=0)

    torch.testing.assert_close(weights(rerun), weights(whole))


def test_a_chunk_out_of_order_is_refused_and_an_hsdp_mesh_too():
    engine, data = make_engine(), batch()
    chunk = data[:8]
    tu.assign_non_tensor(chunk, grad_accumulation_index=1, grad_accumulation_count=2, grad_accumulation_tokens=10)

    with pytest.raises(RuntimeError, match="out of order"):
        engine.train_batch(chunk, token_mean_loss)

    engine.device_mesh = SimpleNamespace(ndim=2)
    tu.assign_non_tensor(chunk, grad_accumulation_index=0)
    with pytest.raises(ValueError, match="HSDP"):
        engine.train_batch(chunk, token_mean_loss)


def test_without_the_chunk_keys_the_engine_trains_as_verl_s():
    engine, data = make_engine(), batch()

    out = engine.train_batch(data, token_mean_loss)

    assert "grad_norm" in out["metrics"] and engine.accumulation is None


# ---- the trainer ----


def test_the_chunks_metrics_merge_into_the_update_s():
    chunks = [
        {"actor/pg_loss": 0.1, "actor/loss": 0.1, "actor/ppo_kl": 0.0, "actor/lr": 1e-6,
         "actor/perf/max_memory_allocated_gb": 120.0, "perf/mfu/actor": 0.3},
        {"actor/pg_loss": -0.3, "actor/loss": -0.3, "actor/ppo_kl": 0.2, "actor/lr": 1e-6, "actor/grad_norm": 0.7,
         "actor/perf/max_memory_allocated_gb": 125.0, "perf/mfu/actor": 0.5},
    ]  # fmt: skip

    merged = merge_chunk_metrics(chunks)

    assert merged["actor/pg_loss"] == pytest.approx(-0.2) and merged["actor/loss"] == pytest.approx(-0.2)
    assert merged["actor/ppo_kl"] == pytest.approx(0.1) and merged["perf/mfu/actor"] == pytest.approx(0.4)
    assert merged["actor/grad_norm"] == 0.7 and merged["actor/lr"] == 1e-6
    assert merged["actor/perf/max_memory_allocated_gb"] == 125.0


def trainer_config(chunks: int, dp_gpus: int = 4, sp: int = 4, epochs: int = 1, mini: int = 4) -> dict:
    return OmegaConf.create(
        {
            "actor_update_chunks": chunks,
            "data": {"train_batch_size": 4},
            "trainer": {
                "nnodes": 1,
                "n_gpus_per_node": dp_gpus,
                "v1": {"trainer_mode": "separate_async", "sampler": {}},
            },
            "actor_rollout_ref": {
                "actor": {
                    "ppo_mini_batch_size": mini,
                    "ppo_epochs": epochs,
                    "calculate_entropy": False,
                    "entropy_coeff": 0,
                    "policy_loss": {"rollout_correction": {"score_centering": True}},
                    "data_loader_seed": 7,
                    "shuffle": False,
                    "fsdp_config": {"ulysses_sequence_parallel_size": sp},
                },
                "rollout": {"n": 2, "temperature": 1.0},
            },
        }
    )


@pytest.mark.parametrize("dp_gpus, rows, chunks, expected", [
    (4, 8, 4, [(0, 2), (2, 4), (4, 6), (6, 8)]),
    (4, 8, 3, [(0, 3), (3, 5), (5, 8)]),
    (8, 10, 3, [(0, 4), (4, 6), (6, 10)]),  # 2 data-parallel ranks: chunks of an even size
    (4, 2, 4, [(0, 1), (1, 2)]),  # no more chunks than rows
])  # fmt: skip
def test_a_batch_splits_into_chunks_that_the_data_parallel_ranks_divide(dp_gpus, rows, chunks, expected):
    trainer = PearTrainer.__new__(PearTrainer)
    trainer.config = trainer_config(chunks, dp_gpus=dp_gpus)
    trainer._update_chunks = chunks

    assert trainer._update_chunk_bounds(rows) == expected


class FakeActor:
    """The actor's worker group: the chunks it updates on, and metrics for each."""

    def __init__(self) -> None:
        self.chunks = []

    def update_actor(self, chunk: KVBatchMeta):
        self.chunks.append(chunk)
        last = chunk.extra_info["grad_accumulation_index"] == chunk.extra_info["grad_accumulation_count"] - 1
        metrics = {"pg_loss": [0.1, 0.2], "mfu": [0.4], "perf/max_memory_allocated_gb": [100.0 + len(self.chunks)]}
        if last:
            metrics["grad_norm"] = [0.9]
        return {"metrics": metrics}


class FakeQueue:
    def __init__(self, masks: dict) -> None:
        self.masks = masks

    def kv_batch_get(self, keys, partition_id, select_fields):
        assert select_fields == ["loss_mask"]
        nested = torch.nested.as_nested_tensor([torch.tensor(self.masks[k]) for k in keys], layout=torch.jagged)
        return TensorDict({"loss_mask": nested}, batch_size=len(keys))


def test_the_trainer_updates_the_actor_chunk_by_chunk_with_the_whole_update_s_tokens(monkeypatch):
    keys = [f"g{i}_{j}_0" for i in range(4) for j in range(2)]
    monkeypatch.setattr(trainer_module, "tq", FakeQueue({k: [1, 1, 0, 1][: 1 + n % 4] for n, k in enumerate(keys)}))
    trainer = PearTrainer.__new__(PearTrainer)
    trainer.config = trainer_config(4)
    trainer._update_chunks, trainer._refill_during_update = 4, False
    trainer.actor_rollout_wg = actor = FakeActor()
    batch = KVBatchMeta(partition_id="train", keys=keys, tags=[{} for _ in keys], extra_info={"temperature": 1.0})
    metrics = {}

    assert trainer._update_actor(batch, metrics) is batch

    tokens = sum(sum([1, 1, 0, 1][: 1 + n % 4]) for n in range(8))
    assert [chunk.keys for chunk in actor.chunks] == [keys[0:2], keys[2:4], keys[4:6], keys[6:8]]
    infos = [chunk.extra_info for chunk in actor.chunks]
    assert [info["grad_accumulation_index"] for info in infos] == [0, 1, 2, 3]
    assert {info["grad_accumulation_count"] for info in infos} == {4}
    assert {info["grad_accumulation_tokens"] for info in infos} == {tokens}
    # each chunk one mini-batch; the losses' global batch the whole update's (4 groups x 2)
    assert {info["mini_batch_size"] for info in infos} == {2} and {info["global_batch_size"] for info in infos} == {8}
    assert infos[0]["score_centering"] is True and infos[0]["epochs"] == 1
    assert metrics["actor/pg_loss"] == pytest.approx(4 * 0.15)
    assert metrics["actor/grad_norm"] == 0.9 and metrics["actor/perf/max_memory_allocated_gb"] == 104.0
    assert metrics["perf/mfu/actor"] == pytest.approx(0.4) and metrics["training/actor_update_chunks"] == 4


@pytest.mark.parametrize("epochs, mini, message", [(2, 4, "one epoch"), (1, 2, "one mini-batch")])
def test_chunks_are_refused_for_an_update_of_several_mini_batches_or_epochs(epochs, mini, message):
    with pytest.raises(ValueError, match="actor_update_chunks splits an update of one mini-batch and one epoch"):
        PearTrainer(trainer_config(4, epochs=epochs, mini=mini))


def test_a_run_without_chunks_updates_as_verl(monkeypatch):
    monkeypatch.setattr(trainer_module.PPOTrainerSeparateAsync, "__init__", lambda self, config: None)

    assert PearTrainer(trainer_config(1))._update_chunks == 1
