from collections import Counter, defaultdict
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from transfer_queue import KVBatchMeta

from verl.trainer.ppo.v1.replay_buffer import ReplayBufferAsync, _accumulate_eviction_metrics


class JudgedGroup(NamedTuple):
    """A judged group's pass rate, the tools its row selects and its metric groups."""

    rate: float
    tool_selection: list[str] | None
    metric_groups: list[str]


class PearReplayBuffer(ReplayBufferAsync):
    """verl's asynchronous replay buffer under caps on the sessions in flight, overall and by tool, which also reports
    the pass rates of the groups it judges, passes the rewards of each group with a task path to observe_group and
    can keep the rollout fed while the trainer does something else (keep_fed)."""

    # the status of a restored prompt group that waits for room under the session cap, next to verl's own statuses
    QUEUED_STATUS = "queued"

    def __init__(
        self,
        *,
        rollout_n: int,
        max_inflight_sessions: int | None,
        max_inflight_sessions_by_tool: dict[str, int] | None,
        observe_group: Callable[[tuple[str, ...], list[float]], None] | None = None,
        **replay_buffer_kwargs,
    ) -> None:
        # set before the parent's constructor, which validates them (_validate_mode_config)
        self.rollout_n = rollout_n
        self.max_inflight_sessions = max_inflight_sessions
        self.max_inflight_sessions_by_tool = dict(max_inflight_sessions_by_tool or {})
        self.observe_group = observe_group  # (a judged group's task path, its sessions' rewards)
        super().__init__(**replay_buffer_kwargs)

        # partition_id => {prompt_key: the tools its row selects}, which the session cap per tool counts it under
        self.prompt_tool_selections: dict[str, dict[str, list[str] | None]] = defaultdict(dict)
        # partition_id => {prompt_key: the metric groups of its row's env}, under which its pass rate is also reported
        self.prompt_metric_groups: dict[str, dict[str, list[str]]] = defaultdict(dict)
        # partition_id => {prompt_key: the task path of its row's env}, for a prompt tagged with one
        self.prompt_task_paths: dict[str, dict[str, tuple[str, ...]]] = defaultdict(dict)
        # the groups judged since the last sample()
        self._group_pass_rates: dict[str, list[JudgedGroup]] = defaultdict(list)
        # partition_id => the eviction metrics of keep_fed's passes, which the next wait reports with its own
        self._kept_fed_eviction_metrics: dict[str, dict] = defaultdict(dict)

    def _validate_mode_config(self) -> None:
        if self.max_inflight_sessions_by_tool and self.max_inflight_sessions is None:
            raise ValueError("max_inflight_sessions_by_tool caps tools within max_inflight_sessions, which it requires")

    def sample(self, global_steps: int, partition_id: str, batch_size: int) -> tuple[KVBatchMeta, dict]:
        batch, metrics = super().sample(global_steps, partition_id, batch_size)
        metrics.update(self._pass_rate_metrics(partition_id))

        return batch, metrics

    def _sync_metadata_from_transfer_queue(self) -> None:
        self.prompt_tool_selections.clear()
        self.prompt_metric_groups.clear()
        self.prompt_task_paths.clear()
        super()._sync_metadata_from_transfer_queue()

    def _track_prompt(self, partition_id: str, key: str, tag: dict) -> None:
        self.prompt_tool_selections[partition_id][key] = tag.get("tool_selection")
        self.prompt_metric_groups[partition_id][key] = list(tag.get("metric_groups") or ())
        if "task_path" in tag:
            self.prompt_task_paths[partition_id][key] = tuple(tag["task_path"])
        # not generating, so outside the in-flight count: the refill sends it under the cap
        if tag["status"] != self.QUEUED_STATUS:
            super()._track_prompt(partition_id, key, tag)

    def _on_group_judged(self, partition_id: str, uid: str, values: list[float]) -> None:
        tool_selection = self.prompt_tool_selections[partition_id].get(uid)
        metric_groups = self.prompt_metric_groups[partition_id].get(uid, [])
        self._group_pass_rates[partition_id].append(JudgedGroup(float(np.mean(values)), tool_selection, metric_groups))
        task_path = self.prompt_task_paths[partition_id].get(uid)
        if task_path is not None and self.observe_group is not None:
            self.observe_group(task_path, values)

    def _refill_evicted(self, evicted_uids: set[str]) -> None:
        # with a session cap, finished and evicted groups alike free room that _refill_free_room refills up to the cap
        if self.max_inflight_sessions is None:
            super()._refill_evicted(evicted_uids)

    def _refill_free_room(self, partition_id: str) -> bool:
        # a refill with no prompts left (a one-pass dataloader) submits nothing: sample and wait as uncapped
        return self._fill_free_room(partition_id) > 0

    def _fill_free_room(self, partition_id: str) -> int:
        """Send prompts into the room the session cap leaves; returns how many (none without a cap or room, for
        validation, or with no prompts left)."""
        if self.max_inflight_sessions is None or partition_id == "val":
            return 0

        free_groups = (self.max_inflight_sessions - self._inflight_sessions(partition_id)) // self.rollout_n
        if free_groups <= 0:
            return 0
        refill_kwargs = {}
        if self.max_inflight_sessions_by_tool:  # each capped tool's room, which the refill fits its groups in
            refill_kwargs["free_sessions_by_tool"] = {
                tool: cap - self._inflight_sessions(partition_id, tool)
                for tool, cap in self.max_inflight_sessions_by_tool.items()
            }

        return self.refill_fn(free_groups, **refill_kwargs)

    def keep_fed(self, global_steps: int, partition_id: str, target_count: int) -> tuple[int, int]:
        """The upkeep a wait for target_count sampleable groups does, without the wait, for a trainer busy with
        something else (the actor's update): it evicts the groups the wait would evict, and refills the room under the
        session cap while fewer than target_count groups are sampleable. Past that, groups would only pile up in the
        transfer queue: the rollout drains, as without this upkeep, until the next wait refills it. Returns the prompts
        it sent and the groups sampleable; the next wait reports its eviction metrics with its own."""
        sent_n = 0
        while True:
            self._sync_metadata_from_transfer_queue()

            eviction_reasons = self._terminal_eviction_reasons(global_steps, partition_id)
            evicted_uids, stale_count, _dapo_count, metrics = self._evict_terminal_groups(
                global_steps, partition_id, eviction_reasons
            )
            if evicted_uids:
                _accumulate_eviction_metrics(self._kept_fed_eviction_metrics[partition_id], metrics, stale_count)
                self._refill_evicted(evicted_uids)
                continue

            sampleable_n = len(self._sampleable_terminal_keys(partition_id, eviction_reasons))
            refill_n = self._fill_free_room(partition_id) if sampleable_n < target_count else 0
            if refill_n == 0:
                return sent_n, sampleable_n
            sent_n += refill_n

    def wait_for_sampleable(self, global_steps: int, partition_id: str, target_count: int) -> tuple[set[str], dict]:
        sampleable_keys, eviction_metrics = super().wait_for_sampleable(global_steps, partition_id, target_count)

        # what keep_fed evicted since the last wait, before what this one did
        kept_fed_metrics = self._kept_fed_eviction_metrics.pop(partition_id, None)
        if kept_fed_metrics:
            stale_key = f"{self._metrics_prefix(partition_id)}/off_policy/evicted_samples"
            _accumulate_eviction_metrics(kept_fed_metrics, eviction_metrics, eviction_metrics.get(stale_key, 0))
            eviction_metrics = kept_fed_metrics

        return sampleable_keys, eviction_metrics

    def _inflight_sessions(self, partition_id: str, tool: str | None = None) -> int:
        """Sessions still generating: those of a pending or running group without a stored trajectory (with ``tool``,
        of the groups whose rows select it)."""
        stored_session_n = Counter(
            uid for uid, _ in {tuple(key.split("_")[:2]) for key in self.partitions[partition_id]}
        )
        # a restored group is pending with the sessions it stored before the checkpoint
        inflight_uids = self.pending_keys[partition_id] | self.running_keys[partition_id]
        if tool is not None:
            tool_selections = self.prompt_tool_selections[partition_id]
            inflight_uids = {uid for uid in inflight_uids if tool in (tool_selections.get(uid) or ())}

        return sum(self.rollout_n - stored_session_n[uid] for uid in inflight_uids)

    def _pass_rate_metrics(self, partition_id: str) -> dict:
        """The DAPO metric's per-group mean over the groups judged since the last sample, for a 0/1 reward: the
        policy's pass rate on this step's prompts (avg@n), also over each tool's groups (avg@n/<tool>) and each metric
        group's (avg@n/<group>, BaseEnv.metric_groups), and the share of groups it never or always solved (what the
        filter evicts)."""
        judged = self._group_pass_rates.pop(partition_id, [])
        if not judged:
            return {}

        rates = np.array([group.rate for group in judged])
        prefix = f"{self._metrics_prefix(partition_id)}/filter_groups"
        metrics = {
            f"{prefix}/passrate/zero": float((rates <= 0.0).mean()),
            f"{prefix}/passrate/one": float((rates >= 1.0).mean()),
        }

        # avg@n over all the groups, then over each tool's and each metric group's
        subsets = {"": np.ones(len(judged), dtype=bool)}
        for tool in sorted({tool for group in judged for tool in group.tool_selection or ()}):
            subsets[f"/{tool}"] = np.array([tool in (group.tool_selection or ()) for group in judged])
        for name in sorted({name for group in judged for name in group.metric_groups}):
            subsets[f"/{name}"] = np.array([name in group.metric_groups for group in judged])

        for name, subset in subsets.items():
            metrics[f"{prefix}/avg@n{name}"] = float(rates[subset].mean())

        return metrics
