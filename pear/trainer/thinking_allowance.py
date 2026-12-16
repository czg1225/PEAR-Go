"""The Thinking Allowance Reward (TAR; thinking_allowance of pear/configs/training.yaml): a success that thinks beyond
its turns' allowances is worth less, so a group's successes are ranked by how much they thought while every failure keeps
its reward of 0.

Each turn of an episode has an allowance of thinking tokens, the first turn (which plans the task) a larger one than
every later turn. What an episode's turns think beyond their allowances, summed, is its excess E, and a success's reward
of 1 becomes 1 / (1 + E / scale). A turn within its allowance costs nothing, so neither the action's text nor the number
of turns is penalized. The trainer (pear/trainer/trainer.py) rewrites the rewards before the advantages are computed and
then clips a success's advantage at 0: a long success is never pushed down, only pushed up less."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

METRICS_PREFIX = "training/thinking_allowance"


@dataclass(frozen=True)
class Session:
    """An episode of a training batch: its group (the prompt's uid), the rows of its outputs (in their order), its 0/1
    reward (its final output's), its generated tokens, its turns and the thinking tokens of each turn it generated."""

    uid: str
    rows: list[int]
    score: float
    tokens: int
    num_turns: int
    thinking: tuple[int, ...] = ()


def sessions_of(
    keys: list[str],
    scores: list[float],
    tokens: list[int],
    num_turns: list[int],
    padding: list[bool],
    thinking: list[list[int]],
) -> list[Session]:
    """The sessions of a batch's rows, by their keys ({uid}_{session_id}_{output index}): a session's reward is its
    final output's (the one GRPO's advantage reads), its tokens and its turns' ``thinking`` (a list per row, of
    turn_thinking) those of all its outputs in their order. Padding rows are left out."""
    rows_by_session: dict[tuple[str, str], list[int]] = defaultdict(list)
    for row, key in enumerate(keys):
        if not padding[row]:
            uid, session_id, _ = key.rsplit("_", 2)
            rows_by_session[uid, session_id].append(row)

    sessions = []
    for (uid, _), rows in rows_by_session.items():
        rows = sorted(rows, key=lambda row: int(keys[row].rsplit("_", 1)[1]))
        final_row = rows[-1]
        sessions.append(
            Session(
                uid=uid,
                rows=rows,
                score=float(scores[final_row]),
                tokens=sum(int(tokens[row]) for row in rows),
                num_turns=int(num_turns[final_row]),
                thinking=tuple(turn for row in rows for turn in thinking[row]),
            )
        )

    return sessions


def turn_thinking(response_ids: Sequence[int], response_mask: Sequence[int], think_end_id: int) -> list[int]:
    """The thinking tokens of each turn of a response: a turn is a run of generated tokens (response_mask 1), its
    thinking the tokens before its first think_end_id, all of them when it has none."""
    ids = np.asarray(response_ids)
    generated = np.asarray(response_mask).astype(np.int8)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], generated, [0]))))

    thinking = []
    for start, end in zip(edges[::2], edges[1::2], strict=True):
        closes = np.flatnonzero(ids[start:end] == think_end_id)
        thinking.append(int(closes[0]) if len(closes) else int(end - start))

    return thinking


@dataclass(frozen=True)
class ThinkingAllowance:
    """A run's thinking_allowance: the excess at which a success is worth a half, the allowances of an episode's first
    turn and of each later one, and the token that ends a turn's thinking."""

    scale: float
    first_turn: int
    later_turns: int
    think_end: str = "</think>"

    def __post_init__(self) -> None:
        if min(self.scale, self.first_turn, self.later_turns) <= 0:
            raise ValueError(f"thinking_allowance's scale and allowances must be positive: {self}")

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "ThinkingAllowance | None":
        """The settings of a run's thinking_allowance; None when its scale is 0: the 0/1 reward as it is."""
        if not config.get("scale"):
            return None

        return cls(
            scale=float(config["scale"]),
            first_turn=int(config["first_turn"]),
            later_turns=int(config["later_turns"]),
            think_end=str(config["think_end"]),
        )

    def excess(self, thinking: Sequence[int]) -> int:
        """What an episode's turns (their ``thinking`` tokens) think beyond their allowances, summed."""
        return sum(
            max(0, tokens - (self.later_turns if turn else self.first_turn)) for turn, tokens in enumerate(thinking)
        )

    def factors(self, sessions: list[Session], row_n: int) -> tuple[np.ndarray, list[list[int]], dict[str, float]]:
        """What the rewards of each of a batch's ``row_n`` rows are multiplied by (1 / (1 + E / scale) for a success's
        rows, 1 for any other), the rows of each success (whose advantage the trainer clips at 0), and the batch's
        metrics."""
        scores = {session.score for session in sessions}
        if not scores <= {0.0, 1.0}:
            raise ValueError(f"thinking_allowance is for a 0/1 reward, and the batch holds {sorted(scores)}")

        factors = np.ones(row_n)
        success_rows, excesses = [], []
        for session in sessions:
            if session.score == 1.0:
                excess = self.excess(session.thinking)
                factors[session.rows] = 1.0 / (1.0 + excess / self.scale)
                success_rows.append(session.rows)
                excesses.append(excess)

        metrics = _metrics(sessions)
        if excesses:
            excesses = np.array(excesses, dtype=float)
            metrics[f"{METRICS_PREFIX}/success_excess/mean"] = float(excesses.mean())
            metrics[f"{METRICS_PREFIX}/success_reward/mean"] = float(np.mean(1.0 / (1.0 + excesses / self.scale)))
            metrics[f"{METRICS_PREFIX}/successes_over_allowance"] = float(np.mean(excesses > 0))

        return factors, success_rows, metrics


def _metrics(sessions: list[Session]) -> dict[str, float]:
    """The tokens, the turns and the turns' thinking of a batch's successes and of its failures."""
    metrics = {}
    for name, score in (("success", 1.0), ("failure", 0.0)):
        group = [session for session in sessions if session.score == score]
        first_turns = [session.thinking[0] for session in group if session.thinking]
        later_turns = [tokens for session in group for tokens in session.thinking[1:]]
        for key, values in (
            ("tokens", [session.tokens for session in group]),
            ("num_turns", [session.num_turns for session in group]),
            ("first_turn_thinking", first_turns),
            ("later_turn_thinking", later_turns),
        ):
            if values:
                metrics[f"{METRICS_PREFIX}/{name}_{key}/mean"] = float(np.mean(values))

    return metrics
