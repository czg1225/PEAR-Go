import json
import pkgutil
import threading
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import transfer_queue as tq
from omegaconf import DictConfig
from tensordict import TensorDict
from transfer_queue import KVBatchMeta

from pear.envs.tool import EnvironmentTool
from pear.trainer.best_weights import BestWeights
from pear.trainer.replay_buffer import PearReplayBuffer
from pear.trainer.thinking_allowance import METRICS_PREFIX, ThinkingAllowance, sessions_of, turn_thinking
from pear.utils.logging_utils import get_logger
from verl.trainer.distillation import is_distillation_enabled
from verl.trainer.ppo.v1 import get_trainer_cls
from verl.trainer.ppo.v1.trainer_separate_async import PPOTrainerSeparateAsync
from verl.utils import tensordict_utils as tu
from verl.utils.metric import reduce_metrics
from verl.utils.py_functional import rename_dict
from verl.workers.rollout.llm_server import LLMServerManager

logger = get_logger(__name__, default_level="INFO")  # what a resume restored belongs to a run's log

# the actor's metrics that a chunk of an accumulated update reports as its share of the update's (its loss over the whole
# update's tokens): the update's is their sum over the chunks
SUMMED_UPDATE_METRICS = ("actor/pg_loss", "actor/loss", "actor/entropy_loss", "actor/kl_loss")


def merge_chunk_metrics(chunks: list[dict]) -> dict:
    """The metrics of an update from those of its chunks (each reduced): the losses summed (each chunk's is its share
    of the update's, SUMMED_UPDATE_METRICS), the memory peaks at their maximum, the gradient norm and the learning rate
    as the last chunk, the optimizer's step, reports them, every other metric the chunks' mean."""
    merged = {}
    for key in dict.fromkeys(key for chunk in chunks for key in chunk):
        values = [chunk[key] for chunk in chunks if key in chunk]
        if key in SUMMED_UPDATE_METRICS:
            merged[key] = float(sum(values))
        elif "memory" in key:
            merged[key] = float(max(values))
        elif key.endswith(("grad_norm", "/lr")):
            merged[key] = float(values[-1])
        else:
            merged[key] = float(np.mean(values))

    return merged


@contextmanager
def without_queue_snapshot() -> Iterator[None]:
    """verl's checkpoint save without its snapshot of the transfer queue (tq.save_checkpoint, which the save calls
    through the module): the step folder then has no transfer_queue, which a resume from it takes as nothing in
    flight."""
    save = tq.save_checkpoint

    def skip(checkpoint_dir, **kwargs) -> None:
        logger.info("No transfer queue snapshot at %s (trainer.save_transfer_queue is off)", checkpoint_dir)

    tq.save_checkpoint = skip
    try:
        yield
    finally:
        tq.save_checkpoint = save


@dataclass
class RestoredGroup:
    """A prompt group in flight at the checkpoint: its uid, its dispatch step and the sessions it had not finished."""

    uid: str
    dispatch_step: int
    unfinished_session_ids: list[int]
    tool_selection: list[str] | None  # the tools its row selects, under whose session caps it runs


class SessionCapMixin:
    """What a verl trainer does differently under PEAR's replay buffer: it builds the buffer and tags each prompt with
    the tools its row selects."""

    def _replay_buffer_class(self, sampler_cls: type) -> type[PearReplayBuffer]:
        # a class PearReplayBuffer does not extend is a custom sampler, which verl's trainer would build instead of
        # its own replay buffer and this one would silently ignore
        if not issubclass(PearReplayBuffer, sampler_cls):
            raise ValueError(
                "trainer.v1.sampler.custom_sampler is not supported: PEAR's trainers build PearReplayBuffer"
            )

        return PearReplayBuffer

    def _replay_buffer_kwargs(self, replay_buffer_kwargs: dict[str, Any]) -> dict[str, Any]:
        max_inflight_sessions = self.config.trainer.v1.sampler.max_inflight_sessions

        return dict(
            replay_buffer_kwargs,
            rollout_n=self.config.actor_rollout_ref.rollout.n,
            max_inflight_sessions=max_inflight_sessions,
            # within the run's cap, what each family's servers take at once
            max_inflight_sessions_by_tool=None if max_inflight_sessions is None else self._session_caps_by_tool(),
        )

    def _session_caps_by_tool(self) -> dict[str, int]:
        """The session cap of every tool of the run whose family sets one (BaseEnv.session_cap), by the tool's name:
        its env class."""
        tool_configs = EnvironmentTool.load_configs(self.config.actor_rollout_ref.rollout.multi_turn.tool_config_path)
        session_caps = {
            config["env_class"]: pkgutil.resolve_name(config["env_class"]).session_cap(config)
            for config in tool_configs
        }
        session_caps = {tool: session_cap for tool, session_cap in session_caps.items() if session_cap is not None}
        logger.info("Session caps by tool: %s", session_caps)

        return session_caps

    def _submit_batch_to_rollout(self, batch: TensorDict) -> int:
        if self.replay_buffer.max_inflight_sessions is not None and "__rollout_n__" in batch:
            raise ValueError(
                "max_inflight_sessions counts every group as rollout.n sessions: no per-prompt __rollout_n__"
            )

        return super()._submit_batch_to_rollout(batch)

    def _prompt_tags(self, batch: TensorDict) -> list[dict]:
        tags = super()._prompt_tags(batch)
        # a session cap per tool counts the group under the tools its row selects
        for tag, tool_selection in zip(tags, self._tool_selections(batch), strict=True):
            tag["tool_selection"] = tool_selection
        # the replay buffer reports the pass rate of each metric group of the row's env (none for most envs)
        for tag, metric_groups in zip(tags, self._metric_groups(batch), strict=True):
            if metric_groups:
                tag["metric_groups"] = metric_groups

        return tags

    def _stamped_batch(self, rows: list[TensorDict]) -> TensorDict:
        """The rows as one batch that carries the trainer's step."""
        batch = rows[0] if len(rows) == 1 else tu.concat_tensordict(rows)
        tu.assign_non_tensor_data(batch, "global_steps", self.global_steps)

        return batch

    @staticmethod
    def _extra_infos(batch: TensorDict) -> list[dict]:
        """Each row's ``extra_info`` ({} without one)."""
        extra_infos = tu.get(batch, "extra_info", default=[None] * len(batch))
        if not isinstance(extra_infos, list):  # one value stored for every row of the batch
            extra_infos = [extra_infos] * len(batch)

        return [extra_info or {} for extra_info in extra_infos]

    @classmethod
    def _tool_selections(cls, batch: TensorDict) -> list[list[str] | None]:
        """Each row's ``extra_info.tool_selection`` as a list (None without one): the tools whose session caps count
        its group."""
        tool_selections = [extra_info.get("tool_selection") for extra_info in cls._extra_infos(batch)]

        return [None if tool_selection is None else list(tool_selection) for tool_selection in tool_selections]

    @classmethod
    def _metric_groups(cls, batch: TensorDict) -> list[list[str]]:
        """Each row's metric groups: those its env class (the tool it selects) gives its env args
        (BaseEnv.metric_groups); none for a row without a tool or env args."""
        groups = []
        for extra_info in cls._extra_infos(batch):
            row_env = cls._row_env(extra_info)
            groups.append([] if row_env is None else list(row_env[0].metric_groups(row_env[1])))

        return groups

    @classmethod
    def _task_path(cls, extra_info: dict) -> tuple[str, ...] | None:
        """A row's task path: the one its env class gives its env args (BaseEnv.task_path); None for a row without a
        tool or env args."""
        row_env = cls._row_env(extra_info)
        return None if row_env is None else row_env[0].task_path(row_env[1])

    @staticmethod
    def _row_env(extra_info: dict) -> tuple[type, dict] | None:
        """A row's env class (the tool it selects: its name is its env class) and env args; None for a row without a
        tool or env args."""
        tool_selection, env_args = extra_info.get("tool_selection"), extra_info.get("env")
        if tool_selection is None or len(tool_selection) == 0 or env_args is None:
            return None

        return pkgutil.resolve_name(list(tool_selection)[0]), json.loads(env_args)

    @staticmethod
    def _take_tool_room(
        free_sessions_by_tool: dict[str, int], tool_selection: list[str] | None, session_n: int
    ) -> bool:
        """Whether session_n sessions of a group whose row selects tool_selection fit the room left of every capped
        tool it selects, which they then take."""
        capped_tools = [tool for tool in tool_selection or () if tool in free_sessions_by_tool]
        if any(free_sessions_by_tool[tool] < session_n for tool in capped_tools):
            return False

        for tool in capped_tools:
            free_sessions_by_tool[tool] -= session_n

        return True


class PearTrainer(SessionCapMixin, PPOTrainerSeparateAsync):
    """verl's separate-async trainer under session caps: the replay buffer refills the rollout by the room the caps
    leave, and a resumed run finishes the prompt groups that were in flight at its checkpoint. What a run may switch on:
    - thinking_allowance.scale: the Thinking Allowance Reward (pear/trainer/thinking_allowance.py);
    - keep_best.enable: the run's best weights by its rollouts' pass rate are kept (pear/trainer/best_weights.py);
    - trainer.v1.sampler.refill_during_update: the rollout is also refilled while the actor updates;
    - actor_update_chunks: the actor reads its batch in chunks and accumulates their gradients into one optimizer step
      (PearFSDPEngine.train_batch), which bounds its host memory;
    - trainer.save_transfer_queue false: a checkpoint has no snapshot of the transfer queue."""

    # verl's in-flight statuses and the one of a restored group still waiting for room under the session cap
    INFLIGHT_PROMPT_STATUSES = (*PPOTrainerSeparateAsync.INFLIGHT_PROMPT_STATUSES, PearReplayBuffer.QUEUED_STATUS)
    _allowance: ThinkingAllowance | None = None  # the Thinking Allowance Reward; None: the 0/1 reward as it is
    _think_end_id: int | None = None  # the token that ends a turn's thinking (_init_tokenizer)
    _best: BestWeights | None = None  # the run's best weights (keep_best)
    _update_chunks = 1  # the chunks of the actor's update (actor_update_chunks)
    _save_queue = True  # a checkpoint's snapshot of the transfer queue (trainer.save_transfer_queue)

    def __init__(self, config: DictConfig) -> None:
        # trainer.v1.trainer_mode names the verl trainer whose config a run reads: the one this trainer extends
        mode_trainer = get_trainer_cls(config.trainer.v1.trainer_mode)
        if not isinstance(self, mode_trainer):
            raise ValueError(
                f"trainer.v1.trainer_mode={config.trainer.v1.trainer_mode} selects {mode_trainer.__name__}, "
                f"which {type(self).__name__} does not extend"
            )
        sampler_config = config.trainer.v1.sampler
        # the refill tops the rollout up to the session cap: without one there is no room to fill
        self._refill_during_update = bool(sampler_config.get("refill_during_update", False))
        if self._refill_during_update and sampler_config.get("max_inflight_sessions") is None:
            raise ValueError(
                "trainer.v1.sampler.refill_during_update refills the rollout up to "
                "trainer.v1.sampler.max_inflight_sessions, which it requires"
            )
        self._allowance = ThinkingAllowance.from_config(config.get("thinking_allowance") or {})
        keep_best = config.get("keep_best") or {}
        if keep_best.get("enable", False):
            # the checkpoint before each save holds the policy behind the newest rollouts it scores
            if int(config.trainer.save_freq) != 1:
                raise ValueError(
                    f"keep_best keeps the checkpoint before each save: trainer.save_freq 1, not "
                    f"{config.trainer.save_freq}"
                )
            self._best = BestWeights(int(keep_best.get("window") or 1))
        # the chunks the actor's update reads its batch in, a train_batch call each, one optimizer step over them all
        self._update_chunks = int(config.get("actor_update_chunks") or 1)
        if self._update_chunks < 1:
            raise ValueError(f"actor_update_chunks must be 1 or more: {self._update_chunks}")
        if self._update_chunks > 1:
            actor = config.actor_rollout_ref.actor
            if int(actor.ppo_epochs) != 1 or int(actor.ppo_mini_batch_size) != int(config.data.train_batch_size):
                raise ValueError(
                    "actor_update_chunks splits an update of one mini-batch and one epoch: "
                    "actor.ppo_mini_batch_size = data.train_batch_size and actor.ppo_epochs = 1"
                )
        self._save_queue = bool(config.trainer.get("save_transfer_queue", True))

        super().__init__(config)
        # restored in-flight prompt groups the refill sends first, under the session cap
        self._reissue_queue: list[RestoredGroup] = []

    def _init_tokenizer(self) -> None:
        super()._init_tokenizer()
        if self._allowance is not None:
            ids = self.tokenizer.encode(self._allowance.think_end, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(
                    f"thinking_allowance.think_end must be one token of the model's vocabulary: "
                    f"{self._allowance.think_end!r} is {ids}"
                )
            self._think_end_id = ids[0]

    def _replay_buffer_kwargs(self, replay_buffer_kwargs: dict[str, Any]) -> dict[str, Any]:
        replay_buffer_kwargs = super()._replay_buffer_kwargs(replay_buffer_kwargs)
        if self._best is not None:
            replay_buffer_kwargs["observe_group"] = self._observe_group

        return replay_buffer_kwargs

    def _save_checkpoint(self):
        if self._save_queue:
            saved = super()._save_checkpoint()
        else:
            with without_queue_snapshot():
                saved = super()._save_checkpoint()
        if self._best is not None:
            self._best.keep(self.global_steps, self.config.trainer.default_local_dir)

        return saved

    def _observe_group(self, task_path: tuple[str, ...], rewards: list[float]) -> None:
        self._best.observe(self.global_steps, task_path, rewards)

    def _prompt_tags(self, batch: TensorDict) -> list[dict]:
        tags = super()._prompt_tags(batch)
        if self._best is not None:  # a group's task, under which its rewards are counted once it is judged
            for tag, extra_info in zip(tags, self._extra_infos(batch), strict=True):
                if (task_path := self._task_path(extra_info)) is not None:
                    tag["task_path"] = list(task_path)

        return tags

    def _setup(self) -> None:
        # next to hybrid replicas the standalone ranks follow theirs, which the training worker group sets
        if self._enable_hybrid_replicas:
            super()._setup()
            return

        # without them the standalone servers start while the training engines initialize (on nodes of another role)
        with ThreadPoolExecutor(max_workers=1) as executor:
            self._standalone_server_manager_future = executor.submit(
                LLMServerManager.create, config=self._standalone_config(), start_rank=0
            )
            super()._setup()

    def _create_standalone_server_manager(self) -> LLMServerManager:
        if self._enable_hybrid_replicas:
            return super()._create_standalone_server_manager()

        return self._standalone_server_manager_future.result()

    def _reissue_prompt_groups(self, inflight_uids: list[str], items: dict[str, dict], partition_id: str) -> int:
        """Run the sessions that checkpointed in-flight prompt groups had not stored, under the session cap when one is
        set."""
        # a group keeps the sessions it stored and its dispatch step, so the staleness of the sessions still to run is
        # counted from the policy that generated the stored ones; a group already too stale to be trained starts over
        inflight_uid_set = set(inflight_uids)
        stored_keys_by_uid, unwritten_keys = defaultdict(list), []

        for key, tag in items.items():
            uid = key.split("_", 1)[0]
            if not tag.get("is_prompt", False) and uid in inflight_uid_set:
                # a put registers its keys, writes their fields, then sets their tags: a key without its tag was being
                # written when the checkpoint was taken and holds no data, so its session runs again
                if "status" in tag:
                    stored_keys_by_uid[uid].append(key)
                else:
                    unwritten_keys.append(key)
        if unwritten_keys:
            tq.kv_clear(keys=unwritten_keys, partition_id=partition_id)
            logger.info("Dropped %d trajectories the checkpoint caught before their data landed", len(unwritten_keys))

        stale_uids = {
            uid
            for uid in stored_keys_by_uid
            if self.replay_buffer.is_stale(self.global_steps, items[uid]["global_steps"])
        }
        stale_keys = [key for uid in stale_uids for key in stored_keys_by_uid[uid]]
        if stale_keys:
            tq.kv_clear(keys=stale_keys, partition_id=partition_id)

        rollout_n = self.config.actor_rollout_ref.rollout.n
        restored_groups, complete_uids = [], []
        for uid in inflight_uids:
            stored_session_ids = (
                set() if uid in stale_uids else {int(key.split("_")[1]) for key in stored_keys_by_uid[uid]}
            )
            unfinished_session_ids = [
                session_id for session_id in range(rollout_n) if session_id not in stored_session_ids
            ]
            if not unfinished_session_ids:
                complete_uids.append(uid)
            else:
                dispatch_step = items[uid]["global_steps"] if stored_session_ids else self.global_steps
                restored_groups.append(
                    RestoredGroup(
                        uid=uid,
                        dispatch_step=dispatch_step,
                        unfinished_session_ids=unfinished_session_ids,
                        tool_selection=items[uid].get("tool_selection"),
                    )
                )

        # every session was stored before the group's terminal status was written
        if complete_uids:
            tags = [
                {"is_prompt": True, "status": "finished", "global_steps": items[uid]["global_steps"]}
                for uid in complete_uids
            ]
            tq.kv_batch_put(keys=complete_uids, partition_id=partition_id, tags=tags)

        if self.replay_buffer.max_inflight_sessions is None:
            self._reissue_groups(restored_groups, partition_id)
        elif restored_groups:
            # sent at once, the restored groups' sessions would exceed the cap: the refill sends them first, as room
            # frees up
            tags = [
                {"is_prompt": True, "status": PearReplayBuffer.QUEUED_STATUS, "global_steps": group.dispatch_step}
                for group in restored_groups
            ]
            tq.kv_batch_put(keys=[group.uid for group in restored_groups], partition_id=partition_id, tags=tags)
            self._reissue_queue = restored_groups

        unfinished_session_n = sum(len(group.unfinished_session_ids) for group in restored_groups)
        kept_session_n = len(inflight_uids) * rollout_n - unfinished_session_n
        logger.info(
            "%s %d in-flight prompts with %d sessions to run; kept %d stored sessions, %d groups complete, "
            "%d stale groups restarted",
            "Re-issued" if self.replay_buffer.max_inflight_sessions is None else "Queued",
            len(restored_groups),
            unfinished_session_n,
            kept_session_n,
            len(complete_uids),
            len(stale_uids),
        )

        return len(restored_groups)

    def _add_batch_to_generate(self) -> None:
        # with a session cap the replay buffer keeps the rollout fed while it samples
        if self.replay_buffer.max_inflight_sessions is None:
            super()._add_batch_to_generate()

    def _update_actor(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        update = self._update_actor_in_chunks if self._update_chunks > 1 else super()._update_actor
        if not self._refill_during_update:
            return update(batch, metrics)

        # the actor's workers read the batch from the transfer queue themselves: this thread only waits on them, so the
        # refill has the replay buffer and the dataloader to itself, until it ends with the update (before the
        # checkpoint, which saves both)
        with self._rollout_kept_fed(metrics):
            return update(batch, metrics)

    def _update_actor_in_chunks(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """verl's update of the actor on the batch, in actor_update_chunks calls: each reads its chunk of the batch
        (the actor's host memory holds one chunk's trajectories and frames at a time, once per rank of an SP group)
        and adds its gradients, normalized by the whole batch's loss tokens; the last steps the optimizer once
        (PearFSDPEngine.train_batch). Puts the update's metrics in metrics as verl's update does."""
        update_info = self._actor_update_info()
        tokens = self._loss_tokens(batch)
        chunks = self._update_chunk_bounds(len(batch.keys))
        outputs = []
        for index, (start, end) in enumerate(chunks):
            chunk = KVBatchMeta(
                partition_id=batch.partition_id,
                keys=batch.keys[start:end],
                tags=batch.tags[start:end],
                fields=batch.fields,
                extra_info={
                    **batch.extra_info,
                    **update_info,
                    # one mini-batch, the chunk; the losses' global batch is the whole update's
                    "mini_batch_size": end - start,
                    "grad_accumulation_index": index,
                    "grad_accumulation_count": len(chunks),
                    "grad_accumulation_tokens": tokens,
                },
            )
            output = self.actor_rollout_wg.update_actor(chunk)
            output = rename_dict(output["metrics"], "actor/")
            output["perf/mfu/actor"] = output.pop("actor/mfu")
            outputs.append(reduce_metrics(output))
        metrics.update(merge_chunk_metrics(outputs))
        metrics["training/actor_update_chunks"] = len(chunks)

        return batch

    def _actor_update_info(self) -> dict:
        """What verl's update of the actor tells its workers (PPOTrainer._update_actor's extra_info)."""
        config = self.config.actor_rollout_ref
        ppo_mini_batch_size = config.actor.ppo_mini_batch_size * config.rollout.n
        calculate_entropy = config.actor.calculate_entropy or (config.actor.entropy_coeff != 0.0)
        distillation_use_topk, distillation_only = False, False
        if is_distillation_enabled(self.config.get("distillation")):
            distillation_loss_cfg = self.distillation_config.distillation_loss
            distillation_use_topk = distillation_loss_cfg.loss_settings.use_topk
            distillation_only = (
                distillation_use_topk
                and not distillation_loss_cfg.use_task_rewards
                and not distillation_loss_cfg.use_policy_gradient
            )
        score_centering = bool(config.actor.policy_loss.get("rollout_correction", {}).get("score_centering", False))

        return {
            "calculate_entropy": calculate_entropy,
            "distillation_use_topk": distillation_use_topk,
            "distillation_only": distillation_only,
            "score_centering": score_centering,
            "global_batch_size": ppo_mini_batch_size,
            "mini_batch_size": ppo_mini_batch_size,
            "epochs": config.actor.ppo_epochs,
            "seed": config.actor.data_loader_seed,
            "dataloader_kwargs": {"shuffle": config.actor.shuffle},
            "temperature": config.rollout.temperature,
        }

    def _loss_tokens(self, batch: KVBatchMeta) -> int:
        """The loss tokens of the batch's rows (their loss masks summed), by which a token-mean loss divides."""
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=["loss_mask"])
        return int(sum(int(mask.sum()) for mask in data["loss_mask"].unbind()))

    def _update_chunk_bounds(self, row_n: int) -> list[tuple[int, int]]:
        """actor_update_chunks consecutive (start, end) slices of the batch's rows, as even as the actor's
        data-parallel size allows (each a multiple of it, as a mini-batch must be)."""
        trainer = self.config.trainer
        sp = int(self.config.actor_rollout_ref.actor.fsdp_config.get("ulysses_sequence_parallel_size", 1) or 1)
        dp = max(1, int(trainer.nnodes) * int(trainer.n_gpus_per_node) // sp)
        if row_n % dp:
            raise ValueError(f"the batch's {row_n} rows do not divide among the actor's {dp} data-parallel ranks")
        units = row_n // dp
        count = min(self._update_chunks, units)
        bounds = [round(i * units / count) * dp for i in range(count + 1)]

        return list(zip(bounds, bounds[1:], strict=False))

    @contextmanager
    def _rollout_kept_fed(self, metrics: dict) -> Iterator[None]:
        """Keeps the rollout fed while the block runs (PearReplayBuffer.keep_fed every poll interval, on a thread of
        its own), toward the groups the next sample takes; puts the prompts it sent and the groups sampleable at the
        end in metrics."""
        target_count = self.config.data.train_batch_size // self.parameter_sync_step
        stopping = threading.Event()
        refill = {"sent": 0, "sampleable": 0}

        def keep_fed() -> None:
            try:
                while not stopping.wait(self.replay_buffer.poll_interval):
                    sent_n, refill["sampleable"] = self.replay_buffer.keep_fed(self.global_steps, "train", target_count)
                    refill["sent"] += sent_n
            except Exception:
                # the next sample's wait does the same upkeep on the trainer's thread, and fails the run if it fails
                logger.exception("The refill during the update failed: the rollout waits for the next sample")

        thread = threading.Thread(target=keep_fed, name="refill_during_update", daemon=True)
        thread.start()
        try:
            yield
        finally:
            stopping.set()
            thread.join()

        metrics["training/refill_during_update/sent"] = refill["sent"]
        metrics["training/refill_during_update/sampleable"] = refill["sampleable"]

    def _compute_advantage(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        success_rows = self._apply_allowance(batch, metrics) if self._allowance is not None else []
        advantaged = super()._compute_advantage(batch, metrics)
        if success_rows:
            self._clip_success_advantages(batch, success_rows, metrics)

        return advantaged

    def _apply_allowance(self, batch: KVBatchMeta, metrics: dict) -> list[list[int]]:
        """Rewrites the token-level rewards of the batch's successes by the Thinking Allowance Reward before the
        advantages read them (after the sample: the DAPO filter and the pass rates saw the 0/1 reward) and puts the
        batch's lengths in metrics. Returns the rows of each success, whose advantage is then clipped at 0."""
        data = tq.kv_batch_get(
            keys=batch.keys,
            partition_id=batch.partition_id,
            select_fields=["rm_scores", "response_mask", "num_turns", "responses"],
        )
        rm_scores = list(data["rm_scores"].unbind())
        response_masks = list(data["response_mask"].unbind())
        # a non-tensor field comes back as a list of the rows' values (tensordict's LinkedList), a tensor one as a
        # tensor
        num_turns = data["num_turns"]
        sessions = sessions_of(
            batch.keys,
            scores=[float(row_scores.sum()) for row_scores in rm_scores],
            tokens=[int(mask.sum()) for mask in response_masks],
            num_turns=[int(turns) for turns in (num_turns.tolist() if torch.is_tensor(num_turns) else num_turns)],
            padding=[tag.get("is_padding", False) for tag in batch.tags],
            thinking=[
                turn_thinking(ids.numpy(), mask.numpy(), self._think_end_id)
                for ids, mask in zip(data["responses"].unbind(), response_masks, strict=True)
            ],
        )
        factors, success_rows, allowance_metrics = self._allowance.factors(sessions, len(batch.keys))
        metrics.update(allowance_metrics)

        rows = [row for row, factor in enumerate(factors) if factor != 1.0]
        if rows:
            rewards = [rm_scores[row] * float(factors[row]) for row in rows]
            tq.kv_batch_put(
                keys=[batch.keys[row] for row in rows],
                partition_id=batch.partition_id,
                fields=TensorDict(
                    {"rm_scores": torch.nested.as_nested_tensor(rewards, layout=torch.jagged)}, batch_size=len(rows)
                ),
            )

        return success_rows

    def _clip_success_advantages(self, batch: KVBatchMeta, success_rows: list[list[int]], metrics: dict) -> None:
        """Clips at 0 the advantages verl wrote for the rows of each success (success_rows, by the batch's rows); puts
        the share of successes it clipped in metrics."""
        keys = [batch.keys[row] for rows in success_rows for row in rows]
        data = tq.kv_batch_get(keys=keys, partition_id=batch.partition_id, select_fields=["advantages"])
        advantages = dict(zip(keys, data["advantages"].unbind(), strict=True))

        clipped_keys, clipped_successes = [], 0
        for rows in success_rows:
            negative = [batch.keys[row] for row in rows if bool((advantages[batch.keys[row]] < 0).any())]
            clipped_keys += negative
            clipped_successes += bool(negative)
        metrics[f"{METRICS_PREFIX}/clipped_successes"] = clipped_successes / len(success_rows)
        if not clipped_keys:
            return

        clipped = [advantages[key].clamp(min=0) for key in clipped_keys]
        tq.kv_batch_put(
            keys=clipped_keys,
            partition_id=batch.partition_id,
            fields=TensorDict(
                {"advantages": torch.nested.as_nested_tensor(clipped, layout=torch.jagged)},
                batch_size=len(clipped_keys),
            ),
        )

    def _add_prompts_to_generate(self, num_prompts: int, free_sessions_by_tool: dict[str, int] | None = None) -> int:
        """Fill the room of num_prompts groups' sessions, the queued restored groups' sessions before fresh prompts; a
        group whose row selects a tool without room for its sessions (free_sessions_by_tool, by tool) stays out."""
        rollout_n = self.config.actor_rollout_ref.rollout.n
        free_session_n = num_prompts * rollout_n
        free_sessions_by_tool = dict(free_sessions_by_tool or {})  # what is left of each capped tool's room

        # the restored groups in their order, up to the first that does not fit the room; one whose tool has no room for
        # it keeps its place in the queue
        reissue_groups, queued_groups = [], []
        for index, group in enumerate(self._reissue_queue):
            session_n = len(group.unfinished_session_ids)
            if session_n > free_session_n:
                queued_groups += self._reissue_queue[index:]
                break
            if self._take_tool_room(free_sessions_by_tool, group.tool_selection, session_n):
                reissue_groups.append(group)
                free_session_n -= session_n
            else:
                queued_groups.append(group)

        self._reissue_queue = queued_groups
        if reissue_groups:
            self._reissue_groups(reissue_groups)
        if free_session_n < rollout_n:
            return len(reissue_groups)

        if not free_sessions_by_tool:
            batch = self._next_train_batch(free_session_n // rollout_n)
            return len(reissue_groups) + self._submit_batch_to_rollout(batch)

        # fresh prompts one at a time (an async dataloader fetches single prompts): one whose tool has no room is
        # skipped, to come again in a later pass of the dataloader; at most num_prompts are skipped, the next refill
        # goes on
        rows, skipped_n = [], 0
        while free_session_n >= rollout_n and skipped_n < num_prompts:
            row = self._fetch_one_gen_batch()
            if self._take_tool_room(free_sessions_by_tool, self._tool_selections(row)[0], rollout_n):
                rows.append(row)
                free_session_n -= rollout_n
            else:
                skipped_n += 1

        if not rows:
            return len(reissue_groups)

        return len(reissue_groups) + self._submit_batch_to_rollout(self._stamped_batch(rows))

    def _reissue_groups(self, restored_groups: list[RestoredGroup], partition_id: str = "train") -> None:
        """Dispatch the sessions restored prompt groups have yet to run, one batch per dispatch step."""
        for dispatch_step in sorted({group.dispatch_step for group in restored_groups}):
            step_groups = [group for group in restored_groups if group.dispatch_step == dispatch_step]
            uids = [group.uid for group in step_groups]
            batch = tq.kv_batch_get(keys=uids, partition_id=partition_id)
            # the batch's step tags the trajectories it produces: the new sessions join the stored ones under it
            tu.assign_non_tensor_data(batch, "global_steps", dispatch_step)
            tu.assign_non_tensor_stack(
                batch, "__unfinished_session_ids__", [group.unfinished_session_ids for group in step_groups]
            )

            tags = [{"is_prompt": True, "status": "pending", "global_steps": dispatch_step} for _ in uids]
            tq.kv_batch_put(keys=uids, partition_id=partition_id, tags=tags)
            self.agent_loop_manager.generate_sequences(batch)
