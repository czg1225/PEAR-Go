import asyncio
import re
import types

import pytest

from pear.agent_loop import context_policy
from pear.agent_loop.agent_loop import PearAgentLoop
from pear.agent_loop.context_policy import ContextPolicy, is_gripper_action
from verl.experimental.agent_loop.tool_agent_loop import AgentState, ToolAgentLoop

SPECIAL = ["<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "<think>", "</think>"]
IMAGE = "<|vision_start|><|image_pad|><|image_pad|><|vision_end|>"  # a frame as the prompt holds it, expanded
CAMERAS = ("head", "left_wrist", "right_wrist")
STILL = {"left_gripper": {"width": 0}, "right_gripper": {"width": 0}}
GRIP = {"left_gripper": {"width": 0}, "right_gripper": {"width": -1}}


class CharTokenizer:
    """A tokenizer of one token per special token and per character, as far as a context policy uses one."""

    def __init__(self) -> None:
        self.ids = {token: n for n, token in enumerate(SPECIAL)}
        self.tokens = {n: token for token, n in self.ids.items()}
        self.pattern = re.compile("|".join(re.escape(token) for token in SPECIAL) + "|.", re.S)

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.ids[token]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self.ids.get(piece, 1000 + ord(piece[0])) for piece in self.pattern.findall(text)]

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return "".join(self.tokens.get(n, "") if n < 1000 else chr(n - 1000) for n in ids)


def observation(j: int) -> str:
    return f'{{"z": {j}.0}}\n\nThe current camera frames follow.'


def reply(j: int) -> str:
    return f"plan of turn {j}\n</think>\n\nanswer {j}\n```json\n{{}}\n```<|im_end|>"


def user_message(j: int) -> dict:
    blocks = [{"type": "text", "text": observation(j)}]
    for name in CAMERAS:
        blocks += [{"type": "text", "text": f"[{name}]"}, {"type": "image", "image": f"frame {j} {name}"}]
    return {"role": "user", "content": blocks}


class Conversation:
    """The full context of an episode after ``len(actions)`` turns, built as the agent loop builds it: the rendered
    system prompt and observations, each turn's generated tokens appended as generated."""

    def __init__(self, tokenizer: CharTokenizer, actions: list[dict], policy: str = "acd") -> None:
        self.tokenizer = tokenizer
        self.policy = ContextPolicy(policy, tokenizer, gripper_action_min_width=0.0)
        self.ids = self.encode("<|im_start|>system\nthe rules<|im_end|>\n")
        self.images: list[str] = []
        self.messages = [{"role": "system", "content": "the rules"}]
        self.observe(0)
        for j, action in enumerate(actions):
            start = len(self.ids)
            self.ids += self.encode(reply(j))
            self.policy.generated_tokens(start, len(self.ids))
            self.policy.acted(action)
            self.messages.append({"role": "assistant", "content": f"answer {j}"})
            self.ids += self.encode("\n")  # the newline the boundary handling inserts after <|im_end|>
            self.observe(j + 1)

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)

    def observe(self, j: int) -> None:
        frames = "".join(f"[{name}]{IMAGE}" for name in CAMERAS)
        self.ids += self.encode(
            f"<|im_start|>user\n{observation(j)}{frames}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        )
        self.images += [f"frame {j} {name}" for name in CAMERAS]
        self.messages.append(user_message(j))

    def prompt(self) -> tuple[str, list[str]]:
        ids, images = self.policy.prompt(self.ids, self.images, self.messages)
        return self.tokenizer.decode(ids), images


def expected(turns: int, dropped: set[int]) -> tuple[str, list[str]]:
    """The prompt of turn ``turns`` with the turns ``dropped`` cut to their observation's text and their answer."""
    text = "<|im_start|>system\nthe rules<|im_end|>\n"
    images: list[str] = []
    for j in range(turns + 1):
        if j in dropped:
            text += f"<|im_start|>user\n{observation(j)}<|im_end|>\n"
        else:
            text += f"<|im_start|>user\n{observation(j)}" + "".join(f"[{name}]{IMAGE}" for name in CAMERAS)
            text += "<|im_end|>\n"
            images += [f"frame {j} {name}" for name in CAMERAS]
        if j == turns:
            text += "<|im_start|>assistant\n<think>\n"
        elif j in dropped:
            text += f"<|im_start|>assistant\nanswer {j}\n```json\n{{}}\n```<|im_end|>\n"
        else:
            text += f"<|im_start|>assistant\n<think>\n{reply(j)}\n"
    return text, images


def test_without_a_gripper_action_the_prompt_is_the_full_context():
    conversation = Conversation(CharTokenizer(), [STILL] * 4)

    text, images = conversation.prompt()

    assert text == conversation.tokenizer.decode(conversation.ids)
    assert images == conversation.images
    assert conversation.policy.prompt_lengths == [len(conversation.ids)]


def test_turns_before_the_last_gripper_action_keep_their_text_and_answer_only():
    # turn 2 closes a gripper: the prompt of turn 4 keeps turn 0 (the plan) and turns 2 and 3, the gripper turn included
    conversation = Conversation(CharTokenizer(), [STILL, STILL, GRIP, STILL])

    assert conversation.prompt() == expected(4, dropped={1})


def test_only_what_follows_the_last_gripper_action_is_kept():
    # gripper actions in turns 1 and 3: the prompt of turn 5 keeps turn 0 and turns 3 and 4
    conversation = Conversation(CharTokenizer(), [STILL, GRIP, STILL, GRIP, STILL])

    assert conversation.prompt() == expected(5, dropped={1, 2})


def test_a_gripper_action_in_the_last_turn_keeps_it_and_drops_what_came_before():
    conversation = Conversation(CharTokenizer(), [STILL, STILL, GRIP])

    assert conversation.prompt() == expected(3, dropped={1})


def test_first_turn_keeps_the_plan_and_the_first_frames_only():
    conversation = Conversation(CharTokenizer(), [STILL, GRIP, STILL], "first_turn")

    assert conversation.prompt() == expected(3, dropped={1, 2})


def test_current_turn_keeps_the_current_observation_only():
    conversation = Conversation(CharTokenizer(), [STILL, STILL, STILL], "current_turn")

    assert conversation.prompt() == expected(3, dropped={0, 1, 2})


@pytest.mark.parametrize(
    ("policy", "dropped"), [("last_1", {1, 2, 3}), ("last_2", {1, 2}), ("last_4", set()), ("last_8", set())]
)
def test_a_window_keeps_turn_0_and_the_last_turns_whatever_the_gripper_does(policy, dropped):
    conversation = Conversation(CharTokenizer(), [STILL, GRIP, STILL, STILL, GRIP], policy)

    assert conversation.prompt() == expected(5, dropped=dropped)


class PlainEnv:
    """An env class that leaves the width of a gripper action to the policy."""


class FullWidthEnv:
    """An env class whose gripper opens or closes all the way at any change."""

    GRIPPER_ACTION_MIN_WIDTH = 0.0


def test_a_gripper_action_changes_a_width_by_a_centimeter_or_by_what_the_env_class_says():
    half = {"left_gripper": {"width": 0.5}, "right_gripper": {"width": 0}}

    assert not is_gripper_action(half, context_policy.GRIPPER_ACTION_MIN_WIDTH)
    assert is_gripper_action(half, FullWidthEnv.GRIPPER_ACTION_MIN_WIDTH)
    assert is_gripper_action({"gripper": {"width": -1.0}}, context_policy.GRIPPER_ACTION_MIN_WIDTH)
    assert not is_gripper_action(STILL, FullWidthEnv.GRIPPER_ACTION_MIN_WIDTH)


def test_the_policy_is_off_unless_the_environment_names_one(monkeypatch):
    monkeypatch.delenv(context_policy.POLICY_VARIABLE, raising=False)
    assert context_policy.from_environment(PlainEnv, CharTokenizer) is None

    monkeypatch.setenv(context_policy.POLICY_VARIABLE, "acd")
    policy = context_policy.from_environment(PlainEnv, CharTokenizer)
    assert (policy.name, policy.gripper_action_min_width) == ("acd", 1.0)
    assert context_policy.from_environment(FullWidthEnv, CharTokenizer).gripper_action_min_width == 0.0

    monkeypatch.setenv(context_policy.POLICY_VARIABLE, "window9")
    with pytest.raises(ValueError):
        context_policy.from_environment(PlainEnv, CharTokenizer)


def test_a_misaligned_context_fails_instead_of_cutting_the_wrong_parts():
    conversation = Conversation(CharTokenizer(), [STILL, GRIP])
    conversation.policy.actions.pop()  # a turn without its action

    with pytest.raises(RuntimeError):
        conversation.prompt()


class FakeServer:
    """A server manager that records the prompt it is asked to continue."""

    def __init__(self) -> None:
        self.prompt_ids = None
        self.image_data = None

    async def generate(self, **kwargs):
        self.prompt_ids, self.image_data = kwargs["prompt_ids"], kwargs["image_data"]
        return kwargs


def test_the_replica_gets_the_policy_prompt_and_the_trajectory_keeps_the_full_context(monkeypatch):
    tokenizer = CharTokenizer()
    conversation = Conversation(tokenizer, [STILL, STILL, GRIP, STILL])
    generated = tokenizer.encode(reply(4))

    async def base_generation(loop, agent_data, sampling_params, ignore_termination=False):
        # the base class's step: generates from what the server manager is given, appends to the full context
        await loop.server_manager.generate(prompt_ids=agent_data.prompt_ids, image_data=agent_data.image_data)
        agent_data.response_ids = generated
        agent_data.prompt_ids = agent_data.prompt_ids + generated
        agent_data.response_mask = agent_data.response_mask + [1] * len(generated)
        return AgentState.TERMINATED

    monkeypatch.setenv("PEAR_LOG_TURNS", "0")
    monkeypatch.setattr(ToolAgentLoop, "_handle_generating_state", base_generation)
    loop = object.__new__(PearAgentLoop)
    loop.response_budget, loop.end_reason, loop.context = 10**6, None, conversation.policy
    loop.loop = asyncio.new_event_loop()
    loop.server_manager = server = FakeServer()
    full = list(conversation.ids)
    agent_data = types.SimpleNamespace(
        prompt_ids=full,
        image_data=conversation.images,
        messages=conversation.messages,
        response_mask=[],
        response_ids=[],
        tool_calls=["the action"],
    )

    state = loop.loop.run_until_complete(loop._handle_generating_state(agent_data, {"temperature": 1.0}))
    loop.loop.close()

    assert state == AgentState.PROCESSING_TOOLS
    assert (tokenizer.decode(server.prompt_ids), server.image_data) == expected(4, dropped={1})
    assert agent_data.prompt_ids == full + generated
    assert loop.server_manager is server
    assert conversation.policy.generated[-1] == (len(full), len(full) + len(generated))
