import json
import os

import pytest

from pear.trainer.best_weights import BestWeights


def _checkpoint(checkpoint_dir, step):
    """A checkpoint's actor as verl's FSDP save writes it, one rank."""
    actor = checkpoint_dir / f"global_step_{step}" / "actor"
    (actor / "huggingface").mkdir(parents=True)
    for name in ("model_world_size_1_rank_0.pt", "optim_world_size_1_rank_0.pt", "extra_state_world_size_1_rank_0.pt",
                 "fsdp_config.json", "huggingface/config.json"):  # fmt: skip
        (actor / name).write_text(f"{name} of step {step}")
    return actor


def _observe(best, step, rates):
    """Groups of two sessions judged at step: {cell: [pass rates]}, each 0, 0.5 or 1."""
    for cell, group_rates in rates.items():
        for rate in group_rates:
            best.observe(step, cell, [float(rate >= 0.5), float(rate >= 1.0)])


def test_the_pass_rate_is_balanced_over_tasks_then_suites():
    best = BestWeights(window=2)
    _observe(best, 1, {("a", "a/0"): [1.0, 1.0, 1.0], ("a", "a/1"): [0.0], ("b", "b/0"): [0.5]})
    assert best.score(1) is None  # not a whole window

    _observe(best, 2, {("a", "a/1"): [1.0]})
    rate, suites = best.score(2)

    # a: task 0 at 1, task 1 at 0.5 over its two groups; b: 0.5
    assert suites == {"a": pytest.approx(0.75), "b": pytest.approx(0.5)}
    assert rate == pytest.approx(0.625)


def test_the_best_window_keeps_the_weights_of_the_checkpoint_before_the_save(tmp_path):
    best = BestWeights(window=2)
    source = _checkpoint(tmp_path, 1)
    _checkpoint(tmp_path, 2)
    for step in (1, 2):
        _observe(best, step, {("a", "a/0"): [0.5]})
    best.keep(2, str(tmp_path))

    kept = tmp_path / "best" / "actor"
    assert sorted(p.name for p in kept.iterdir()) == ["fsdp_config.json", "huggingface", "model_world_size_1_rank_0.pt"]
    assert os.path.samefile(kept / "model_world_size_1_rank_0.pt", source / "model_world_size_1_rank_0.pt")
    assert (kept / "huggingface" / "config.json").read_text() == "huggingface/config.json of step 1"
    record = json.loads((tmp_path / "best" / "best.json").read_text())
    assert record == {"step": 1, "rollout_steps": [1, 2], "pass_rate": 0.5, "suites": {"a": 0.5}}


def test_a_worse_window_keeps_the_best_and_a_better_one_replaces_it_after_the_rotation(tmp_path):
    best = BestWeights(window=1)
    for step in (1, 2):
        _checkpoint(tmp_path, step)
    _observe(best, 2, {("a", "a/0"): [0.5]})
    best.keep(2, str(tmp_path))
    _checkpoint(tmp_path, 3)
    _observe(best, 3, {("a", "a/0"): [0.0]})
    best.keep(3, str(tmp_path))
    assert json.loads((tmp_path / "best" / "best.json").read_text())["step"] == 1

    # the rotation removes step 1's checkpoint: its kept weights stay
    for name in os.listdir(tmp_path / "global_step_1" / "actor" / "huggingface"):
        os.remove(tmp_path / "global_step_1" / "actor" / "huggingface" / name)
    for name in ("model_world_size_1_rank_0.pt", "optim_world_size_1_rank_0.pt", "extra_state_world_size_1_rank_0.pt",
                 "fsdp_config.json"):  # fmt: skip
        os.remove(tmp_path / "global_step_1" / "actor" / name)
    assert (tmp_path / "best" / "actor" / "model_world_size_1_rank_0.pt").read_text().endswith("of step 1")

    _checkpoint(tmp_path, 4)
    _observe(best, 4, {("a", "a/0"): [1.0]})
    best.keep(4, str(tmp_path))
    assert json.loads((tmp_path / "best" / "best.json").read_text())["step"] == 3
    assert not (tmp_path / "best.partial").exists()


def test_a_resumed_run_keeps_only_a_window_better_than_its_best_so_far(tmp_path):
    first = BestWeights(window=1)
    for step in (1, 2, 3):
        _checkpoint(tmp_path, step)
    _observe(first, 2, {("a", "a/0"): [1.0]})
    first.keep(2, str(tmp_path))

    resumed = BestWeights(window=1)
    _observe(resumed, 3, {("a", "a/0"): [0.5]})
    resumed.keep(3, str(tmp_path))

    assert json.loads((tmp_path / "best" / "best.json").read_text())["step"] == 1


def test_a_missing_checkpoint_keeps_nothing(tmp_path):
    best = BestWeights(window=1)
    _observe(best, 5, {("a", "a/0"): [1.0]})
    best.keep(5, str(tmp_path))

    assert not (tmp_path / "best").exists()


def test_the_window_is_a_step_or_more():
    with pytest.raises(ValueError, match="keep_best.window"):
        BestWeights(window=0)
