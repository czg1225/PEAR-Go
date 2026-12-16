"""Action-aware Context Dropping (ACD) and the fixed policies it is compared with: what the prompt of an episode's next
turn keeps of its earlier turns, at inference. Off unless PEAR_CONTEXT_POLICY names a policy in the environment of the
agent loop's workers (examples/pear_go/eval.sh --acd).

Every policy keeps the system prompt, the state of every observation and the action of every turn. They differ in which
turns also keep the rest, the model's thinking and the camera frames it saw:
  acd           the first turn (the plan) and the turns since the last gripper action, the gripper action's included
  first_turn    the first turn
  last_<n>      the first turn and the last n turns (last_1, last_2, last_4, last_8)
  current_turn  none
The observation the turn answers is always whole. The trajectory itself stays whole too: its record, its token counts and
its token budget are those of the full context; only the prompt a turn is generated from is cut.

A kept part is the run's own tokens, so the prompts only grow between two gripper actions and the replica's prefix cache
holds. A dropped turn's reply renders as the chat template renders a past turn without preserve_thinking, its answer
alone; a dropped observation keeps its first text block (the state), without the cameras' names and frames.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from typing import Any

POLICY_VARIABLE = "PEAR_CONTEXT_POLICY"
LAST_TURNS = "last_"  # the name of a policy that keeps the last n turns starts with it
POLICIES = ("acd", "first_turn", "last_1", "last_2", "last_4", "last_8", "current_turn")
# A turn is a gripper action when it changes a gripper's width by at least this much, in cm; an env class may set its
# own (GRIPPER_ACTION_MIN_WIDTH), 0 where any change opens or closes the gripper all the way
GRIPPER_ACTION_MIN_WIDTH = 1.0
IM_START, IM_END, VISION_START, THINK_END = "<|im_start|>", "<|im_end|>", "<|vision_start|>", "</think>"


def from_environment(env_class: type, tokenizer: Callable[[], Any]) -> ContextPolicy | None:
    """The policy PEAR_CONTEXT_POLICY names for an episode of ``env_class``, None when it is unset (the full context);
    ``tokenizer`` gives the tokenizer, asked for only when a policy is set."""
    name = os.environ.get(POLICY_VARIABLE) or None
    if name is None:
        return None
    if name not in POLICIES:
        raise ValueError(f"{POLICY_VARIABLE}={name!r}: not one of {POLICIES}")

    return ContextPolicy(name, tokenizer(), getattr(env_class, "GRIPPER_ACTION_MIN_WIDTH", GRIPPER_ACTION_MIN_WIDTH))


def is_gripper_action(action: dict[str, Any], min_width: float) -> bool:
    """Whether ``action`` changes a gripper's width (a part named ``*gripper``) by at least ``min_width``."""
    widths = [
        float(part.get("width", 0))
        for name, part in action.items()
        if name.endswith("gripper") and isinstance(part, dict)
    ]

    return any(width != 0.0 and abs(width) >= min_width for width in widths)


class ContextPolicy:
    """One episode's policy: the actions and the generated token ranges of its turns so far, and the prompt of its next
    turn cut from the full context."""

    def __init__(self, name: str, tokenizer: Any, gripper_action_min_width: float) -> None:
        self.name = name
        self.tokenizer = tokenizer
        self.gripper_action_min_width = gripper_action_min_width
        self.im_start = tokenizer.convert_tokens_to_ids(IM_START)
        self.vision_start = tokenizer.convert_tokens_to_ids(VISION_START)

        self.actions: list[dict[str, Any]] = []  # each turn's action, in order
        self.generated: list[tuple[int, int]] = []  # each turn's generated tokens: their range in the full context
        self.prompt_lengths: list[int] = []  # the tokens of each turn's prompt as given
        self.replacements: dict[tuple[str, int], list[int]] = {}  # the dropped parts' tokens, by role and turn

    def acted(self, action: dict[str, Any]) -> None:
        """Records the action of the turn just generated."""
        self.actions.append(action)

    def generated_tokens(self, start: int, end: int) -> None:
        """Records the full context's range of the tokens the turn just generated."""
        self.generated.append((start, end))

    def keeps(self, j: int, k: int) -> bool:
        """Whether the prompt of turn ``k`` keeps turn ``j``'s thinking and the frames turn ``j`` saw."""
        if j == k:
            return True
        if self.name == "current_turn":
            return False
        if j == 0:
            return True
        if self.name == "first_turn":
            return False
        if self.name.startswith(LAST_TURNS):
            return j >= k - int(self.name.removeprefix(LAST_TURNS))

        # acd: no gripper action after turn j and before turn k
        return not any(is_gripper_action(action, self.gripper_action_min_width) for action in self.actions[j + 1 : k])

    def prompt(
        self, prompt_ids: Sequence[int], image_data: Sequence[Any], messages: Sequence[dict[str, Any]]
    ) -> tuple[list[int], list[Any]]:
        """The prompt of the next turn (its token ids and its images in their order) cut from the full context:
        ``prompt_ids`` (the system and user messages, each generated turn, the generation prompt), its images and its
        messages (the user messages' first text block is what a dropped observation keeps)."""
        k = len(self.generated)
        if len(self.actions) != k:
            raise RuntimeError(f"context policy: {len(self.actions)} actions recorded for {k} generated turns")

        segments = self._segments(prompt_ids)
        observations = [message for message in messages if message["role"] == "user"]
        if len(observations) != k + 1:
            raise RuntimeError(f"context policy: {len(observations)} user messages for {k} generated turns")

        tokens: list[int] = []
        images: list[Any] = []
        image_index = 0
        for role, j, start, end in segments:
            image_n = sum(1 for token in prompt_ids[start:end] if token == self.vision_start)
            if role == "system" or self.keeps(j, k):
                tokens.extend(prompt_ids[start:end])
                images.extend(image_data[image_index : image_index + image_n])
            elif role == "user":
                tokens.extend(self._replacement(role, j, lambda j=j: self._observation_text(observations[j])))
            else:
                tokens.extend(self._replacement(role, j, lambda j=j: self._answer(prompt_ids, j)))
            image_index += image_n
        if image_index != len(image_data):
            raise RuntimeError(f"context policy: {image_index} frames in the prompt, {len(image_data)} images")

        self.prompt_lengths.append(len(tokens))
        return tokens, images

    def _segments(self, prompt_ids: Sequence[int]) -> list[tuple[str, int, int, int]]:
        """The full context's messages as (role, turn, start, end): the system prompt, then per turn j its observation
        (user, j) and its reply (assistant, j: the generation prompt, the generated tokens and the newline after them),
        the last reply the generation prompt alone. A message starts at a <|im_start|> outside the generated tokens."""
        starts: list[int] = []
        position = 0
        for start, end in [*self.generated, (len(prompt_ids), len(prompt_ids))]:
            starts.extend(i for i in range(position, start) if prompt_ids[i] == self.im_start)
            position = end
        # a message's role: the text after its <|im_start|> up to the newline (a role may be more than one token)
        roles = [
            self.tokenizer.decode(list(prompt_ids[start + 1 : start + 12])).split("\n")[0].strip() for start in starts
        ]
        k = len(self.generated)
        if roles != ["system"] + ["user", "assistant"] * (k + 1):
            raise RuntimeError(f"context policy: messages {roles} for {k} generated turns")

        bounds = [*starts, len(prompt_ids)]
        segments = [(role, (n - 1) // 2, bounds[n], bounds[n + 1]) for n, role in enumerate(roles)]
        for role, j, start, end in segments:
            if role == "assistant" and j < k and not start < self.generated[j][0] <= self.generated[j][1] <= end:
                raise RuntimeError(f"context policy: turn {j}'s tokens {self.generated[j]} outside its reply")

        return segments

    def _replacement(self, role: str, j: int, text: Callable[[], str]) -> list[int]:
        """The tokens of a dropped message: ``role``'s turn ``j`` rendered from the text ``text()`` gives."""
        if (role, j) not in self.replacements:
            rendered = f"{IM_START}{role}\n{text()}{IM_END}\n"
            self.replacements[role, j] = self.tokenizer.encode(rendered, add_special_tokens=False)

        return self.replacements[role, j]

    @staticmethod
    def _observation_text(message: dict[str, Any]) -> str:
        """A dropped observation's text: its first text block, trimmed as the chat template trims a message."""
        content = message["content"]
        if isinstance(content, str):
            return content.strip()

        return next(block["text"] for block in content if block.get("type") == "text").strip()

    def _answer(self, prompt_ids: Sequence[int], j: int) -> str:
        """Turn ``j``'s answer: what follows its thinking, trimmed as the chat template trims a past reply."""
        start, end = self.generated[j]
        text = self.tokenizer.decode(list(prompt_ids[start:end]), skip_special_tokens=False)
        answer = text.rpartition(THINK_END)[2] if THINK_END in text else text

        return answer.strip().removesuffix(IM_END).strip()
