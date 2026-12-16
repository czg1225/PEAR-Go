# The tests of trainer.save_transfer_queue: verl's checkpoint save, as PearTrainer calls it, with the transfer queue's
# snapshot or, the setting off, with the rest of its state and without the snapshot; and of keep_best after a save.
import json
from types import SimpleNamespace

import pytest
import transfer_queue as tq
from omegaconf import OmegaConf

import pear.trainer.trainer as trainer_module
from pear.trainer.best_weights import BestWeights
from pear.trainer.trainer import PearTrainer, without_queue_snapshot


class Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))


def saving_trainer(tmp_path, save_queue: bool | None) -> PearTrainer:
    """A trainer at step 3 as verl's _save_checkpoint reads it: its actor's save and its loader's state stubbed."""
    trainer = PearTrainer.__new__(PearTrainer)
    settings = {} if save_queue is None else {"save_transfer_queue": save_queue}
    trainer.config = OmegaConf.create(
        {
            "trainer": {"default_local_dir": str(tmp_path), "default_hdfs_dir": None, "max_actor_ckpt_to_keep": 2,
                        "v1": {"trainer_mode": "separate_async", "sampler": {}}, **settings},
            "actor_rollout_ref": {"actor": {}},
        }
    )  # fmt: skip
    if save_queue is not None:
        trainer._save_queue = save_queue
    trainer.global_steps = 3
    trainer.trainer_mode = "separate_async"
    trainer.use_critic = False
    trainer.actor_rollout_wg = SimpleNamespace(save_checkpoint=Recorder())
    trainer.train_dataloader = SimpleNamespace(state_dict=lambda: {"taken": 384})
    trainer.checkpoint_callback = SimpleNamespace(on_save=Recorder())
    return trainer


@pytest.fixture
def queue_save(monkeypatch):
    recorder = Recorder()
    monkeypatch.setattr(tq, "save_checkpoint", recorder)
    return recorder


@pytest.mark.parametrize("save_queue", [None, True])
def test_a_checkpoint_has_the_queue_s_snapshot_by_default(tmp_path, queue_save, save_queue):
    trainer = saving_trainer(tmp_path, save_queue)

    trainer._save_checkpoint()

    assert queue_save.calls == [
        ((str(tmp_path / "global_step_3" / "transfer_queue"),), {"metadata": {"global_steps": 3}})
    ]
    assert (tmp_path / "latest_checkpointed_iteration.txt").read_text() == "3"


def test_without_the_snapshot_a_checkpoint_has_the_rest_of_its_state_and_the_queue_s_save_is_back_after_it(
    tmp_path, queue_save
):
    trainer = saving_trainer(tmp_path, save_queue=False)

    trainer._save_checkpoint()

    # the actor, the loader's state and the tracker, as with the snapshot; no queue save, and none in the folder
    assert queue_save.calls == []
    assert len(trainer.actor_rollout_wg.save_checkpoint.calls) == 1
    assert sorted(path.name for path in (tmp_path / "global_step_3").iterdir()) == ["data.pt"]
    assert (tmp_path / "latest_checkpointed_iteration.txt").read_text() == "3"
    assert tq.save_checkpoint is queue_save


def test_the_queue_s_save_is_back_after_a_save_that_fails(queue_save):
    with pytest.raises(OSError), without_queue_snapshot():
        tq.save_checkpoint("/nowhere/transfer_queue", metadata={})
        raise OSError("the disk is full")

    assert queue_save.calls == [] and tq.save_checkpoint is queue_save


@pytest.mark.parametrize("given, expected", [({}, True), ({"save_transfer_queue": False}, False)])
def test_the_trainer_reads_the_setting_from_its_config(monkeypatch, given, expected):
    monkeypatch.setattr(trainer_module.PPOTrainerSeparateAsync, "__init__", lambda self, config: None)
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {"rollout": {"n": 2}},
            "trainer": {"v1": {"trainer_mode": "separate_async", "sampler": {}}, **given},
        }
    )

    assert PearTrainer(config)._save_queue is expected


def test_with_keep_best_a_save_keeps_the_weights_of_the_checkpoint_before_it(tmp_path, queue_save):
    trainer = saving_trainer(tmp_path, save_queue=False)
    trainer._best = BestWeights(window=1)
    actor = tmp_path / "global_step_2" / "actor"
    actor.mkdir(parents=True)
    (actor / "model_world_size_1_rank_0.pt").write_text("weights")
    (actor / "optim_world_size_1_rank_0.pt").write_text("optimizer")
    trainer._observe_group(("libero_goal", "libero_goal/0"), [1.0, 0.0])

    trainer._save_checkpoint()

    assert [path.name for path in (tmp_path / "best" / "actor").iterdir()] == ["model_world_size_1_rank_0.pt"]
    assert json.loads((tmp_path / "best" / "best.json").read_text())["step"] == 2


@pytest.mark.parametrize("save_freq, window", [(1, 5), (2, None)])
def test_keep_best_needs_a_save_every_step(monkeypatch, save_freq, window):
    monkeypatch.setattr(trainer_module.PPOTrainerSeparateAsync, "__init__", lambda self, config: None)
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {"rollout": {"n": 2}},
            "trainer": {"v1": {"trainer_mode": "separate_async", "sampler": {}}, "save_freq": save_freq},
            "keep_best": {"enable": True, "window": 5},
        }
    )

    if window is None:
        with pytest.raises(ValueError, match="save_freq 1"):
            PearTrainer(config)
    else:
        assert PearTrainer(config)._best.window == window
