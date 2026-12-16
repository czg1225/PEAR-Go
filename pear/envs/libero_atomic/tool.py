from __future__ import annotations

import time
from typing import Any

from pear.agent_loop.episode import Episode
from pear.agent_loop.protocol import JsonBlockProtocol
from pear.envs.tool import EnvironmentTool
from pear.sim.schemas import EnvResult


class AtomicTool(EnvironmentTool):
    """The environment tool of the atomic-task family: EnvironmentTool that numbers the model's actions. The env is
    stateless and sees only the native actions so far, so each action goes to it with its turn,
    {"action": action, "turn": n}, by which it ends an attempt at its turn cap."""

    async def step(self, episode: Episode, action: Any) -> tuple[list[dict[str, Any]] | None, EnvResult]:
        steps_before, start_time = len(episode.actions), time.monotonic()
        JsonBlockProtocol.check_action(action, self.env_class.SCHEMA)
        result = await self.client.step(episode.uid, {"action": action, "turn": episode.num_chunks + 1})
        self._log_call(episode, steps_before, action, result, time.monotonic() - start_time)

        return self._observation(result), result
