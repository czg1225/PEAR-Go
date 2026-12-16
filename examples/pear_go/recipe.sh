#!/usr/bin/env bash
# The training recipe of PEAR-Go's three stages, as Hydra overrides of pear/configs/training.yaml: GRPO on
# LIBERO-Atomic's atomic tasks (TASKS=atomic) or on LIBERO's full tasks (TASKS=libero) with the Thinking Allowance
# Reward, BATCH groups of N episodes per step, the actor on 4 GPUs and vLLM replicas on the rest.
# examples/pear_go/train.sh runs it with the settings of a file of examples/pear_go/configs. To run it on a Ray cluster
# of your own (scripts/start_ray_node.sh), set the variables below. Extra arguments are Hydra overrides; an existing RUN
# resumes from RUN/ckpt:
#   WORK_DIR=<work dir> GPU=<b200 | gb300 | h100> TRAINER_NNODES=<trainer nodes> ROLLOUT_NNODES=<rollout nodes> \
#     RUN=<run dir> TASKS=<atomic | libero> bash examples/pear_go/recipe.sh
set -euo pipefail

# resolved: every machine of the run reads the repository at its resolved path
ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
cd "$ROOT"

# ---- user-adjustable ----
WORK_DIR=${WORK_DIR:?the directory scripts/install.sh built}
GPU=${GPU:?b200 | gb300 | h100}
RUN=${RUN:?the run directory}
# in nodes of the model file's GPUS_PER_NODE (examples/models/qwen3_8_27b_pear/qwen3_8_27b.sh; 4 on B200)
TRAINER_NNODES=${TRAINER_NNODES:?the nodes that train}
ROLLOUT_NNODES=${ROLLOUT_NNODES:?the nodes that generate}
VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
# the head's own disk: the LOCAL_DIR scripts/start_ray_node.sh got there, with the caches of what is compiled
LOCAL_DIR=${LOCAL_DIR:-/var/tmp/${USER:-$(id -un)}/pear}

# the tasks: atomic (LIBERO-Atomic's starts) or libero (full episodes), the weights the run starts from and its episode
# files, comma-separated (empty: the tasks' own)
TASKS=${TASKS:?atomic | libero}
MODEL=${MODEL:-$WORK_DIR/models/Qwen3.8-27B}
EPISODES=${EPISODES:-}

# upper bounds: a run ends at STEPS, or when you stop it
STEPS=${STEPS:-1000}
EPOCHS=${EPOCHS:-100}
# a step: 128 usable groups x 8 = 1024 episodes
BATCH=${BATCH:-128}
N=${N:-8}
# token budgets; vLLM's max_model_len is their sum, at most the model's context. An episode that uses up MAX_RESPONSE,
# the truncation length (its answers and the observations after them), fails
MAX_PROMPT=${MAX_PROMPT:-4096}
MAX_RESPONSE=${MAX_RESPONSE:-64000}
# the Thinking Allowance Reward (thinking_allowance of pear/configs/training.yaml): the excess at which a success is
# worth a half, in tokens (0: the plain 0/1 reward), and the allowances of an episode's first turn and of each later one
TAR_SCALE=${TAR_SCALE:-0}
TAR_FIRST_TURN=${TAR_FIRST_TURN:-3500}
TAR_LATER_TURNS=${TAR_LATER_TURNS:-1000}
# whether the run keeps its best weights by its rollouts' pass rate in RUN/ckpt/best, next to the latest checkpoints
KEEP_BEST=${KEEP_BEST:-false}

# the episodes a replica keeps generating
SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-64}
# whether generation goes on while the actor updates (trainer.v1.sampler.refill_during_update)
REFILL_DURING_UPDATE=${REFILL_DURING_UPDATE:-false}
# the chunks the actor reads the step's batch in, their gradients accumulated into one optimizer step
# (actor_update_chunks): the same update with less host memory
UPDATE_CHUNKS=${UPDATE_CHUNKS:-1}
# the processes that hold the run's episodes in host memory: decoding slots per agent-loop process, and TransferQueue's
# storage units (a checkpoint's snapshot loads only into as many)
SEQS_PER_AGENT_WORKER=${SEQS_PER_AGENT_WORKER:-32}
STORAGE_UNITS=${STORAGE_UNITS:-8}
# the Ray resource of the machines those processes go to (EXTRA_RESOURCES of scripts/start_ray_node.sh); empty: the
# storage units on the rollout machines, the agent-loop processes on all
BULK_MEMORY_RESOURCE=${BULK_MEMORY_RESOURCE:-}
# a LIBERO simulator process is started again after this many calls, as its memory grows with them; 0: never. The atomic
# tasks' processes do so by themselves
SIM_PROCESS_MAX_CALLS=${SIM_PROCESS_MAX_CALLS:-200}

# a checkpoint every SAVE_FREQ steps, in RUN/ckpt: a run resumes from the latest. With SAVE_QUEUE it holds the episodes
# in flight too, which takes host memory while it is written; without, a resumed run starts new ones
SAVE_FREQ=${SAVE_FREQ:-1}
SAVE_QUEUE=${SAVE_QUEUE:-false}
# add "wandb" for Weights & Biases (WANDB_API_KEY in the machines' environment): a resumed run goes on in its first
# launch's, whose id RUN/wandb_id keeps
LOGGER=${LOGGER:-'["console","file","tensorboard"]'}
PROJECT=${PROJECT:-pear_go}
# ---- end user-adjustable ----

# the run's longest sequence
MAX_MODEL_LEN=$((MAX_PROMPT + MAX_RESPONSE))
# the model on this GPU: its arguments, its sizes, its answer parser and its image tokens
# shellcheck source=../models/qwen3_8_27b_pear/qwen3_8_27b.sh
source "$ROOT/examples/models/qwen3_8_27b_pear/qwen3_8_27b.sh"

# ---- environment family ----
# its tool config (the env class and its servers, one per slot the rollout machines offer as libero), its episodes,
# those of a validation (which runs only with trainer.val_before_train=true or a trainer.test_freq) and its simulator's
# environment. The atomic tasks are set in LIBERO-PRO's copy of LIBERO's scenes
case "$TASKS" in
  atomic)
    TOOL_CONFIG=$ROOT/pear/envs/libero_atomic/configs/tool_config.yaml
    EPISODES=${EPISODES:-$WORK_DIR/datasets/libero_atomic/episodes.json}
    VAL_EPISODES=$ROOT/pear/envs/libero_atomic/configs/trial_starts.json
    LIBERO_ENV=$WORK_DIR/envs/libero_pro
    ;;
  libero)
    TOOL_CONFIG=$ROOT/pear/envs/libero/configs/tool_config.yaml
    EPISODES=${EPISODES:-$ROOT/pear/envs/libero/configs/libero_all.json}
    VAL_EPISODES=$ROOT/pear/envs/libero/configs/libero_goal_val.json
    LIBERO_ENV=$WORK_DIR/envs/libero
    ;;
  *)
    echo "unknown TASKS $TASKS (atomic | libero)"
    exit 1
    ;;
esac

# ---- derived ----
# one 512 x 512 LIBERO frame in the model's tokens
IMAGE_TOKENS=$(model_image_tokens 512 512)
# images in one prompt: only the token budget bounds the observations
LIMIT_IMAGES=$((MAX_MODEL_LEN / IMAGE_TOKENS))
VERL_SRC=$ROOT/3rdparty/verl/src
# the run directory, resolved: every machine's workers write there
RUN_DIR=$(readlink -m "$RUN")
PEAR_LOG_DIR=$RUN_DIR/sim
START_TIME=$(date -u +%Y%m%dT%H%M%SZ)
# the run's Weights & Biases id, made by its first launch
WANDB_ID_FILE=$RUN/wandb_id
if [ ! -s "$WANDB_ID_FILE" ]; then
  mkdir -p "$RUN"
  printf '%04x%04x\n' "$RANDOM" "$RANDOM" > "$WANDB_ID_FILE"
fi
WANDB_RUN_ID=$(< "$WANDB_ID_FILE")

# ---- parameter arrays ----
DATA_ARGS=(
  # the episode files, turned into rows by pear/agent_loop/dataset.py
  "data.train_files=[$EPISODES]"
  "data.val_files=[$VAL_EPISODES]"
  data.max_prompt_length="$MAX_PROMPT"
  data.max_response_length="$MAX_RESPONSE"
  data.train_batch_size="$BATCH"
)

ROLLOUT_ARGS=(
  actor_rollout_ref.rollout.nnodes="$ROLLOUT_NNODES"
  actor_rollout_ref.rollout.n_gpus_per_node="$GPUS_PER_NODE"
  actor_rollout_ref.rollout.n="$N"
  actor_rollout_ref.rollout.max_model_len="$MAX_MODEL_LEN"
  +actor_rollout_ref.rollout.limit_images="$LIMIT_IMAGES"
  actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG"
)

ACTOR_ARGS=(
  # the actor's update: the step's batch as one mini-batch
  actor_rollout_ref.actor.ppo_mini_batch_size="$BATCH"
  actor_update_chunks="$UPDATE_CHUNKS"
)

REWARD_ARGS=(
  thinking_allowance.scale="$TAR_SCALE"
  thinking_allowance.first_turn="$TAR_FIRST_TURN"
  thinking_allowance.later_turns="$TAR_LATER_TURNS"
)

TRAINER_ARGS=(
  # the run directory: the config takes the workers' paths from it
  run_dir="$RUN_DIR"
  trainer.n_gpus_per_node="$GPUS_PER_NODE"
  trainer.nnodes="$TRAINER_NNODES"
  trainer.validation_data_dir="$RUN/val_dumps"
  trainer.total_training_steps="$STEPS"
  trainer.total_epochs="$EPOCHS"
  trainer.save_freq="$SAVE_FREQ"
  trainer.save_transfer_queue="$SAVE_QUEUE"
  trainer.logger="$LOGGER"
  trainer.project_name="$PROJECT"
  trainer.experiment_name="$(basename "$RUN")"
  trainer.default_local_dir="$RUN/ckpt"
  keep_best.enable="$KEEP_BEST"
  # Hydra's record of a launch (composed config, overrides) goes to the run, not to the working directory
  hydra.run.dir="$RUN/hydra/$START_TIME"
  # sessions a replica keeps generating, refilled as groups finish; the router pins each to a replica. The replicas'
  # decoding slots, the agent loop's processes and the run's session cap follow from it (run_sizes of base.yaml)
  run_sizes.sessions_per_replica="$SESSIONS_PER_REPLICA"
  run_sizes.seqs_per_agent_worker="$SEQS_PER_AGENT_WORKER"
  transfer_queue.backend.SimpleStorage.num_data_storage_units="$STORAGE_UNITS"
  trainer.v1.sampler.refill_during_update="$REFILL_DURING_UPDATE"
  agent_loop_node_resource="${BULK_MEMORY_RESOURCE:-null}"
)

# what the Ray workers read, next to the variables of pear/configs/base.yaml
ENV_VAR=+ray_kwargs.ray_init.runtime_env.env_vars
# the modules verl imports in every process, the driver's included: they register PEAR's vLLM replica under
# rollout.name=vllm and the model's answer parser under rollout.multi_turn.format
EXTERNAL_MODULES=pear.rollout.server,$MODEL_MODULES
RAY_ARGS=(
  "$ENV_VAR.VERL_USE_EXTERNAL_MODULES='$EXTERNAL_MODULES'"
  # this tree's pear and verl; pear/utils/sitecustomize presizes each process's descriptor table
  "$ENV_VAR.PYTHONPATH='$ROOT/pear/utils/sitecustomize:$ROOT:$VERL_SRC'"
  "$ENV_VAR.VERL_FILE_LOGGER_PATH=$RUN/metrics_$START_TIME.jsonl"
  # wandb.init reads them. The id quoted: Hydra would read one of digits only as a number, which a worker's environment
  # cannot hold
  "$ENV_VAR.WANDB_RUN_ID='$WANDB_RUN_ID'"
  "$ENV_VAR.WANDB_RESUME=allow"
  # the simulators, each a process in its environment, rendering on the CPU
  "$ENV_VAR.LIBERO_CONFIG_PATH=$LIBERO_ENV/etc/libero"
  "$ENV_VAR.LIBERO_PYTHON=$LIBERO_ENV/bin/python"
  "$ENV_VAR.LIBERO_MESA_DIR=$WORK_DIR/envs/mesa"
  "$ENV_VAR.SIM_PROCESS_MAX_CALLS='$SIM_PROCESS_MAX_CALLS'"
)

# ---- launch ----
mkdir -p "$RUN"
# the environment of a GPU machine's processes for the one this recipe starts on the head, which imports vLLM and
# Triton: they compile into the machine's caches, as in a Ray worker
# shellcheck source=../../scripts/gpu_process_variables.sh
source "$ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
export RAY_ADDRESS=${RAY_ADDRESS:-auto}
export PEAR_LOG_DIR SIM_PROCESS_MAX_CALLS
export WANDB_DIR=$RUN
export VERL_USE_EXTERNAL_MODULES=$EXTERNAL_MODULES
export PYTHONPATH=$ROOT/pear/utils/sitecustomize:$ROOT:$VERL_SRC${PYTHONPATH:+:$PYTHONPATH}
# verl: the launch goes on only with the checkout scripts/install.sh verl built, the upstream commit of
# 3rdparty/verl/UPSTREAM with 3rdparty/verl/patches
bash "$ROOT/3rdparty/verl/scripts/checkout_verl.sh" --check | tee -a "$RUN/train.log"
# next to the driver, the progress panel's non-interactive mode: a line per refresh into RUN/progress.log, the numbers
# in RUN/progress.json
python -m pear.monitor.progress_panel \
  --target $((BATCH * N)) \
  --group "$N" \
  --run "$RUN" \
  --json \
  >> "$RUN/progress.log" 2>&1 &
PROGRESS_PID=$!
# it may have ended already
trap 'kill "$PROGRESS_PID" 2> /dev/null || true' EXIT
# appended: a resumed run keeps one log
python -m pear.trainer.main \
  "${DATA_ARGS[@]}" \
  "${MODEL_ARGS[@]}" \
  "${MODEL_ROLLOUT_ARGS[@]}" \
  "${MODEL_TRAINING_ARGS[@]}" \
  "${ROLLOUT_ARGS[@]}" \
  "${ACTOR_ARGS[@]}" \
  "${REWARD_ARGS[@]}" \
  "${TRAINER_ARGS[@]}" \
  "${RAY_ARGS[@]}" \
  "$@" 2>&1 | tee -a "$RUN/train.log"
