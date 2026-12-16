# The tests of the Thinking Allowance Reward (pear/trainer/thinking_allowance.py): the thinking of each turn, the excess
# over the allowances and the factors of the rewards, and of the trainer's rewrite of a batch's token-level rewards
# before verl's advantage and its clip of the successes' advantages after it.
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from transfer_queue import KVBatchMeta

from pear.trainer import trainer as trainer_module
from pear.trainer.thinking_allowance import METRICS_PREFIX, Session, ThinkingAllowance, sessions_of, turn_thinking
from pear.trainer.trainer import PearTrainer
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
from verl.trainer.ppo.v1 import trainer_base

THINK_END = 99  # the test's token that ends a turn's thinking


def test_a_session_counts_the_tokens_of_all_its_outputs_and_the_reward_of_its_last():
    keys = ["u1_0_0", "u1_0_1", "u1_1_0", "pad9_0_0"]

    sessions = sessions_of(
        keys,
        scores=[0.0, 1.0, 0.0, 0.0],
        tokens=[10, 20, 5, 1],
        num_turns=[3, 7, 4, 0],
        padding=[0, 0, 0, 1],
        thinking=[[], [], [], []],
    )

    assert sessions == [
        Session(uid="u1", rows=[0, 1], score=1.0, tokens=30, num_turns=7),
        Session(uid="u1", rows=[2], score=0.0, tokens=5, num_turns=4),
    ]


class FakeQueue:
    """A transfer queue of one partition: per key, a response's token-level rewards, its mask and its turns, and when
    given its token ids; the advantages verl's advantage (the fixture) writes."""

    def __init__(
        self, rows: dict[str, tuple[list[float], list[int], int]], responses: dict[str, list[int]] | None = None
    ) -> None:
        self.rows = {
            key: (torch.tensor(scores), torch.tensor(mask), turns) for key, (scores, mask, turns) in rows.items()
        }
        self.responses = {key: torch.tensor(ids) for key, ids in (responses or {}).items()}
        self.advantages: dict[str, torch.Tensor] = {}
        self.puts: list[list[str]] = []  # the keys of each put of rewards
        self.advantage_puts: list[list[str]] = []

    def kv_batch_get(self, keys, partition_id, select_fields):
        assert partition_id == "train"
        jagged = lambda values: torch.nested.as_nested_tensor(values, layout=torch.jagged)  # noqa: E731
        if select_fields == ["advantages"]:
            return TensorDict({"advantages": jagged([self.advantages[key] for key in keys])}, batch_size=len(keys))
        assert set(select_fields) - {"responses"} == {"rm_scores", "response_mask", "num_turns"}
        fields = {
            "rm_scores": jagged([self.rows[key][0] for key in keys]),
            "response_mask": jagged([self.rows[key][1] for key in keys]),
            "num_turns": torch.tensor([self.rows[key][2] for key in keys]),
        }
        if "responses" in select_fields:
            fields["responses"] = jagged([self.responses[key] for key in keys])
        return TensorDict(fields, batch_size=len(keys))

    def kv_batch_put(self, keys, partition_id, fields):
        if "advantages" in fields.keys():
            self.advantage_puts.append(list(keys))
            self.advantages.update(zip(keys, fields["advantages"].unbind(), strict=True))
        else:
            self.puts.append(list(keys))
            for key, scores in zip(keys, fields["rm_scores"].unbind(), strict=True):
                self.rows[key] = (scores, *self.rows[key][1:])
        return KVBatchMeta(partition_id=partition_id, keys=list(keys), tags=[{} for _ in keys])


@pytest.fixture
def advantage(monkeypatch):
    """verl's advantage in the place of its own: records the batch it was given."""
    batches = []

    def compute_advantage(self, batch, metrics):
        batches.append(batch)
        return batch

    monkeypatch.setattr(trainer_base.PPOTrainer, "_compute_advantage", compute_advantage)
    return batches


def _config(thinking_allowance: dict | None) -> dict:
    config = {"trainer": {"v1": {"trainer_mode": "separate_async", "sampler": {}}}}
    config["actor_rollout_ref"] = {"rollout": {"n": 8}}
    if thinking_allowance is not None:
        config["thinking_allowance"] = thinking_allowance
    return OmegaConf.create(config)


def test_a_turn_is_a_run_of_generated_tokens_and_its_thinking_the_tokens_before_its_think_end():
    # a turn of 2 thinking tokens and its action, an observation, a turn that never closed its thinking
    ids = [1, 2, THINK_END, 3, 0, 0, 4, 5, 6]
    mask = [1, 1, 1, 1, 0, 0, 1, 1, 1]

    assert turn_thinking(ids, mask, THINK_END) == [2, 3]
    # injected tokens around a turn, a turn that closes its thinking at once, no turn at all
    assert turn_thinking([0, 7, THINK_END, 8, 0], [0, 1, 1, 1, 0], THINK_END) == [1]
    assert turn_thinking([THINK_END, 8], [1, 1], THINK_END) == [0]
    assert turn_thinking([], [], THINK_END) == []
    # a think_end the model did not generate (an observation's) ends no turn's thinking
    assert turn_thinking([5, 5, THINK_END, 5], [1, 1, 0, 1], THINK_END) == [2, 1]


def test_the_excess_sums_what_each_turn_thinks_beyond_its_allowance_the_first_turn_s_its_own():
    allowance = ThinkingAllowance(scale=4000, first_turn=7000, later_turns=2500)

    assert allowance.excess([8000, 2000, 3000, 9000]) == 1000 + 500 + 6500
    assert allowance.excess([6000, 2500]) == 0
    assert allowance.excess([]) == 0


def test_a_session_s_turns_are_those_of_its_outputs_in_their_order():
    keys = ["u_0_1", "u_0_0", "u_1_0"]

    sessions = sessions_of(
        keys,
        scores=[1.0, 0.0, 0.0],
        tokens=[10, 20, 5],
        num_turns=[7, 3, 4],
        padding=[0, 0, 0],
        thinking=[[30, 40], [10], [5, 6]],
    )

    assert sessions == [
        Session(uid="u", rows=[1, 0], score=1.0, tokens=30, num_turns=7, thinking=(10, 30, 40)),
        Session(uid="u", rows=[2], score=0.0, tokens=5, num_turns=4, thinking=(5, 6)),
    ]


def _thinker(uid: str, rows: list[int], score: float, thinking: tuple[int, ...]) -> Session:
    return Session(
        uid=uid, rows=rows, score=score, tokens=sum(thinking) + 50 * len(thinking), num_turns=2, thinking=thinking
    )


def test_only_a_success_s_reward_shrinks_by_its_excess_and_every_success_s_rows_are_returned_for_the_clip():
    sessions = [
        _thinker("a", [0, 1], 1.0, (9000, 4500)),  # excess 2000 + 2000
        _thinker("a", [2], 1.0, (6000, 2000, 2400)),  # within its allowances
        _thinker("a", [3], 0.0, (20000, 9000)),  # a failure, however long, keeps 0
        _thinker("b", [4], 1.0, (7000, 10500)),  # excess 8000, a lone success: rescaled all the same
    ]

    allowance = ThinkingAllowance(scale=4000, first_turn=7000, later_turns=2500)
    factors, success_rows, metrics = allowance.factors(sessions, row_n=5)

    np.testing.assert_allclose(factors, [0.5, 0.5, 1, 1, 1 / 3])
    assert success_rows == [[0, 1], [2], [4]]
    assert metrics[f"{METRICS_PREFIX}/success_excess/mean"] == pytest.approx(4000)
    assert metrics[f"{METRICS_PREFIX}/success_reward/mean"] == pytest.approx((0.5 + 1 + 1 / 3) / 3)
    assert metrics[f"{METRICS_PREFIX}/successes_over_allowance"] == pytest.approx(2 / 3)
    assert metrics[f"{METRICS_PREFIX}/success_first_turn_thinking/mean"] == pytest.approx((9000 + 6000 + 7000) / 3)
    assert metrics[f"{METRICS_PREFIX}/success_later_turn_thinking/mean"] == pytest.approx(
        (4500 + 2000 + 2400 + 10500) / 4
    )
    assert metrics[f"{METRICS_PREFIX}/failure_first_turn_thinking/mean"] == 20000
    assert metrics[f"{METRICS_PREFIX}/failure_later_turn_thinking/mean"] == 9000
    assert metrics[f"{METRICS_PREFIX}/success_num_turns/mean"] == 2.0


def test_every_success_s_reward_stays_above_a_failure_s():
    allowance = ThinkingAllowance(scale=1000, first_turn=1, later_turns=1)

    factors, _, _ = allowance.factors([_thinker("a", [0], 1.0, (200_000,) * 10)], row_n=1)

    assert 0 < factors[0] < 1e-3


def test_a_reward_other_than_0_or_1_is_refused():
    allowance = ThinkingAllowance(scale=1, first_turn=1, later_turns=1)

    with pytest.raises(ValueError, match="0/1 reward"):
        allowance.factors([_thinker("a", [0], 0.5, (10,))], row_n=1)


def _trainer(allowance: ThinkingAllowance | None) -> PearTrainer:
    trainer = PearTrainer.__new__(PearTrainer)
    trainer._allowance = allowance
    trainer._think_end_id = THINK_END
    return trainer


SMALL_ALLOWANCE = ThinkingAllowance(scale=4, first_turn=2, later_turns=1)


# a group of three successes and a failure: g_0's two turns think 4 and 3 tokens (excess 2 + 2 over allowances of 2 and 1),
# g_1's and g_2's 1 and 2, within their allowances; with scale 4 g_0's reward becomes 0.5, below the group's mean
TURN_ROWS = {
    "g_0_0": ([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.0], [1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0], 4),
    "g_1_0": ([0, 0, 0, 1.0], [1, 1, 1, 0], 2),
    "g_2_0": ([0, 0, 0, 0, 1.0], [1, 1, 1, 1, 0], 2),
    "g_3_0": ([0, 0, 0, 0, 0, 0.0], [1, 1, 1, 1, 1, 1], 2),
}
TURN_RESPONSES = {
    "g_0_0": [5, 5, 5, 5, THINK_END, 7, 0, 0, 5, 5, 5, THINK_END, 7, 0],
    "g_1_0": [5, THINK_END, 7, 0],
    "g_2_0": [5, 5, THINK_END, 7, 0],
    "g_3_0": [5, 5, 5, 5, 5, 5],
}


@pytest.fixture
def turn_queue(monkeypatch):
    queue = FakeQueue(TURN_ROWS, TURN_RESPONSES)
    monkeypatch.setattr(trainer_module, "tq", queue)
    return queue


@pytest.fixture
def grpo_advantage(monkeypatch, turn_queue):
    """verl's advantage in the place of its own: GRPO over the queue's rewards, written back as verl writes it."""

    def compute_advantage(self, batch, metrics):
        rewards = torch.tensor([float(turn_queue.rows[key][0].sum()) for key in batch.keys])
        width = max(len(turn_queue.rows[key][1]) for key in batch.keys)
        token_level_rewards = torch.zeros(len(batch.keys), width)
        token_level_rewards[:, -1] = rewards
        advantages, _ = compute_grpo_outcome_advantage(
            token_level_rewards, response_mask=torch.ones(len(batch.keys), width), index=np.array(["g"] * 4)
        )
        for key, advantage in zip(batch.keys, advantages[:, 0], strict=True):
            turn_queue.advantages[key] = torch.full((len(turn_queue.rows[key][1]),), float(advantage))
        return batch

    monkeypatch.setattr(trainer_base.PPOTrainer, "_compute_advantage", compute_advantage)


def _turn_batch() -> KVBatchMeta:
    return KVBatchMeta(partition_id="train", keys=list(TURN_ROWS), tags=[{} for _ in TURN_ROWS])


def test_the_trainer_shrinks_a_long_thinking_success_s_reward_and_clips_its_advantage_at_0(turn_queue, grpo_advantage):
    batch, metrics = _turn_batch(), {}

    _trainer(SMALL_ALLOWANCE)._compute_advantage(batch, metrics)

    assert turn_queue.puts == [["g_0_0"]]  # the one success with an excess
    assert float(turn_queue.rows["g_0_0"][0].sum()) == pytest.approx(0.5)
    # rewards 0.5, 1, 1, 0: g_0's advantage was negative and is clipped to 0, the others' are GRPO's
    assert turn_queue.advantage_puts == [["g_0_0"]]
    assert (turn_queue.advantages["g_0_0"] == 0).all()
    assert (turn_queue.advantages["g_1_0"] > 0).all() and (turn_queue.advantages["g_3_0"] < 0).all()
    assert metrics[f"{METRICS_PREFIX}/clipped_successes"] == pytest.approx(1 / 3)
    assert metrics[f"{METRICS_PREFIX}/success_excess/mean"] == pytest.approx(4 / 3)
    assert metrics[f"{METRICS_PREFIX}/success_first_turn_thinking/mean"] == pytest.approx((4 + 1 + 2) / 3)
    assert metrics[f"{METRICS_PREFIX}/failure_first_turn_thinking/mean"] == 6


def test_with_every_success_within_its_allowances_no_reward_or_advantage_is_rewritten(turn_queue, grpo_advantage):
    metrics = {}

    _trainer(ThinkingAllowance(4, first_turn=10, later_turns=10))._compute_advantage(_turn_batch(), metrics)

    assert turn_queue.puts == [] and turn_queue.advantage_puts == []
    assert metrics[f"{METRICS_PREFIX}/clipped_successes"] == 0.0


def test_without_the_allowance_the_trainer_leaves_the_rewards_to_verl(turn_queue, advantage):
    batch, metrics = _turn_batch(), {}

    assert _trainer(None)._compute_advantage(batch, metrics) is batch

    assert advantage == [batch] and turn_queue.puts == [] and turn_queue.advantage_puts == [] and metrics == {}


ALLOWANCE = {"scale": 8000, "first_turn": 3500, "later_turns": 1000, "think_end": "</think>"}


def test_a_run_takes_its_thinking_allowance_from_its_config_and_none_at_scale_0(monkeypatch):
    # what is checked before verl's constructor, which is not this test's
    monkeypatch.setattr(trainer_module.PPOTrainerSeparateAsync, "__init__", lambda self, config: None)

    assert PearTrainer(_config(ALLOWANCE))._allowance == ThinkingAllowance(8000.0, 3500, 1000, "</think>")
    assert PearTrainer(_config({**ALLOWANCE, "scale": 0}))._allowance is None
    assert PearTrainer(_config(None))._allowance is None


@pytest.mark.parametrize("change", [{"scale": -1}, {"first_turn": 0}, {"later_turns": 0}])
def test_a_scale_or_an_allowance_that_is_not_positive_is_refused(change):
    with pytest.raises(ValueError, match="must be positive"):
        PearTrainer(_config({**ALLOWANCE, **change}))


class FakeTokenizer:
    def __init__(self, ids: list[int]) -> None:
        self.ids = ids

    def encode(self, text, add_special_tokens):
        assert text == "</think>" and add_special_tokens is False
        return self.ids


@pytest.mark.parametrize("ids", [[248069], [27, 14, 34]])
def test_the_token_that_ends_a_turn_s_thinking_is_one_of_the_vocabulary(ids, monkeypatch):
    monkeypatch.setattr(
        trainer_base.PPOTrainer, "_init_tokenizer", lambda self: setattr(self, "tokenizer", FakeTokenizer(ids))
    )
    trainer = _trainer(SMALL_ALLOWANCE)

    if len(ids) == 1:
        trainer._init_tokenizer()
        assert trainer._think_end_id == 248069
    else:
        with pytest.raises(ValueError, match="must be one token of the model's vocabulary"):
            trainer._init_tokenizer()


def test_through_the_transfer_queue_a_success_s_reward_and_advantage_are_rewritten_where_verl_reads_them(
    tq_init, partition_id, monkeypatch
):
    import transfer_queue as tq

    from verl.utils.tensordict_utils import list_of_dict_to_tensordict

    # stored as the agent loop stores its outputs (agent_loop_tq), with the token ids of the responses
    fields = [
        {
            "rm_scores": torch.tensor(scores),
            "response_mask": torch.tensor(mask),
            "num_turns": turns,
            "responses": torch.tensor(TURN_RESPONSES[key]),
        }
        for key, (scores, mask, turns) in TURN_ROWS.items()
    ]
    keys = list(TURN_ROWS)
    tq.kv_batch_put(
        keys=keys,
        partition_id=partition_id,
        fields=list_of_dict_to_tensordict(fields),
        tags=[{"status": "success"} for _ in keys],
    )

    def compute_advantage(self, batch, metrics):  # verl's: GRPO's advantage of each row, nested by its mask
        stored = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=["rm_scores"])
        rewards = [float(scores.sum()) for scores in stored["rm_scores"].unbind()]
        mean, std = np.mean(rewards), np.std(rewards, ddof=1)
        advantages = [
            torch.full((len(TURN_ROWS[key][1]),), (reward - mean) / std, dtype=torch.float32)
            for key, reward in zip(batch.keys, rewards, strict=True)
        ]
        nested = torch.nested.as_nested_tensor(advantages, layout=torch.jagged)
        return tq.kv_batch_put(
            keys=batch.keys,
            partition_id=batch.partition_id,
            fields=TensorDict({"advantages": nested}, batch_size=len(advantages)),
        )

    monkeypatch.setattr(trainer_base.PPOTrainer, "_compute_advantage", compute_advantage)
    batch, metrics = KVBatchMeta(partition_id=partition_id, keys=keys, tags=[{} for _ in keys]), {}

    _trainer(SMALL_ALLOWANCE)._compute_advantage(batch, metrics)

    stored = tq.kv_batch_get(keys=keys, partition_id=partition_id, select_fields=["rm_scores", "advantages"])
    assert [float(scores.sum()) for scores in stored["rm_scores"].unbind()] == pytest.approx([0.5, 1, 1, 0])
    advantages = [row.tolist() for row in stored["advantages"].unbind()]
    assert [len(row) for row in advantages] == [len(TURN_ROWS[key][1]) for key in keys]
    assert advantages[0] == [0.0] * len(advantages[0])  # clipped from (0.5 - 0.625) / std
    assert advantages[1][0] > 0 and advantages[3][0] < 0
    assert metrics[f"{METRICS_PREFIX}/clipped_successes"] == pytest.approx(1 / 3)
