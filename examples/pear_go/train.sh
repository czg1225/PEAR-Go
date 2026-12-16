#!/usr/bin/env bash
# Trains one stage of PEAR-Go on one or two machines of 8 x B200: it checks the machine, starts Ray, runs
# examples/pear_go/recipe.sh with the settings of a file of examples/pear_go/configs, and stops Ray when the training
# ends. Run it again with the same arguments to resume. From the repository, with WORK_DIR set:
#   bash examples/pear_go/train.sh stage1_atomic_8gpu               # one machine
#
#   bash examples/pear_go/train.sh stage1_atomic_16gpu              # two machines: on the first one
#   bash examples/pear_go/train.sh stage1_atomic_16gpu --join <ip>  # on the second one, with the first one's address
# Options, after the config:
#   --check           only check the machine and print the settings
#   --smoke           two small steps in a run of their own: whether a whole step works on this machine
#   --join <ip>       join the run whose first machine has this address (<ip>:<port> when its PORT is not 6379)
#   <key>=<value>     Hydra overrides of pear/configs/training.yaml
# Every setting of the config file can be given as a variable: STEPS=50 RUN=<dir> bash examples/pear_go/train.sh ...
set -euo pipefail

# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"
cd "$ROOT"
HOST_MEMORY_GB=900 # less is worth a warning
CONFIG=${1:-}
JOIN=
MODE=train
OVERRIDES=()

CONFIG_FILE=$(find_config "$CONFIG")
shift
while [ $# -gt 0 ]; do
  case "$1" in
    --check) MODE=check ;;
    --smoke) MODE=smoke ;;
    --join)
      JOIN=${2:?--join takes the first machine\'s address}
      shift
      ;;
    --*) fail "unknown option $1 (--check | --smoke | --join <ip>)" ;;
    *) OVERRIDES+=("$1") ;;
  esac
  shift
done

# ---- the settings ----
export GPU=${GPU:-b200}
check_installation verl mesa
# the config's values and the caller's own, for the recipe and the workers
set -a
if [ "$MODE" = smoke ]; then
  RUN=${RUN:-$WORK_DIR/runs/smoke_$(basename "$CONFIG_FILE" .sh)}
  STEPS=${STEPS:-2}
  BATCH=${BATCH:-4}
  SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-16}
  UPDATE_CHUNKS=${UPDATE_CHUNKS:-2}
  KEEP_BEST=${KEEP_BEST:-false}
fi
# shellcheck source=configs/stage1_atomic_8gpu.sh
source "$CONFIG_FILE"
set +a
MACHINE_GPUS=8
# the recipe counts in nodes of 4 GPUs: the first machine's first half trains, every other one generates
export TRAINER_NNODES=1 ROLLOUT_NNODES=$((2 * MACHINES - 1))
if [ -n "$JOIN" ] && [ "$MACHINES" -lt 2 ]; then
  fail "$CONFIG runs on one machine: --join is for a 16gpu config"
fi

# ---- the checks ----
check_machine "$MACHINE_GPUS" "$HOST_MEMORY_GB"
if [ "$TASKS" = atomic ]; then
  check_installation libero_pro
else
  check_installation libero
fi
require_path "$MODEL/config.json" "the weights this stage starts from. $MODEL_HINT"
for path in ${EPISODES//,/ }; do
  require_path "$path" "the episodes of this stage. $EPISODES_HINT"
done
bash "$ROOT/3rdparty/verl/scripts/checkout_verl.sh" --check > /dev/null ||
  fail "3rdparty/verl/src is not the verl of this repository: WORK_DIR=$WORK_DIR bash scripts/install.sh verl"
mkdir -p "$RUN"

RESUMES=
if [ -e "$RUN/ckpt/latest_checkpointed_iteration.txt" ]; then
  RESUMES=" (resumes from step $(< "$RUN/ckpt/latest_checkpointed_iteration.txt"))"
fi
cat << INFO
$(basename "$CONFIG_FILE" .sh): $((MACHINES * MACHINE_GPUS)) GPUs, 4 train and $((MACHINES * MACHINE_GPUS - 4)) generate
  run         $RUN$RESUMES
  weights     $MODEL
  episodes    $EPISODES
  a step      $BATCH groups of $N episodes, $STEPS steps
  TAR         allowance $TAR_FIRST_TURN tokens (first turn) / $TAR_LATER_TURNS (later turns), scale $TAR_SCALE
  truncation  $MAX_RESPONSE tokens an episode
INFO
if [ "$MODE" = check ]; then
  echo "$(hostname) is ready"
  exit 0
fi

# ---- what Ray's processes get on every machine ----
# a run fills most of a machine's memory: Ray ends a process only above this share of it, and glibc keeps fewer arenas
# of freed memory
export RAY_memory_usage_threshold=${RAY_memory_usage_threshold:-0.98}
export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-4}
# the health checks a machine under load may miss in a row, one every 3 s
export RAY_health_check_failure_threshold=${RAY_health_check_failure_threshold:-60}

# ---- the second machine ----
if [ -n "$JOIN" ]; then
  # the agent loop and TransferQueue's storage units, which hold the run's episodes, go to this machine: the actor's
  # update takes the first one's memory
  export LIBERO_SERVERS_PER_NODE=$SECOND_SIMULATORS EXTRA_RESOURCES='"bulk_memory": 1'
  join_cluster "$JOIN" rollout "$RUN"
  exit 0
fi

# ---- the first machine, or the only one ----
export LIBERO_SERVERS_PER_NODE=$FIRST_SIMULATORS
if [ "$MACHINES" = 1 ]; then
  PORT=$(free_port)
  RAY_ADDRESS=127.0.0.1:$PORT
else
  export BULK_MEMORY_RESOURCE=bulk_memory
  HEAD_IP=$(node_ip)
  export NODE_IP=$HEAD_IP
  RAY_ADDRESS=$HEAD_IP:$PORT
fi
export RAY_ADDRESS
start_ray single "$RUN"
wait_for_ray
if [ "$MACHINES" -gt 1 ]; then
  echo "waiting for the second machine. Run on it, from the same repository and WORK_DIR:"
  echo "  bash examples/pear_go/train.sh $CONFIG$([ "$MODE" != smoke ] || echo " --smoke") --join $RAY_ADDRESS"
  wait_for_machines $((MACHINES * MACHINE_GPUS)) GPU
fi
echo "Ray is up at $RAY_ADDRESS, the training starts. Its log: $RUN/train.log, its progress: $RUN/progress.log"
run_driver bash "$ROOT/examples/pear_go/recipe.sh" "${OVERRIDES[@]}" ||
  fail "the training ended before its last step: $RUN/train.log. The same command resumes it from its latest checkpoint"

if [ "$MODE" = smoke ]; then
  echo "the smoke run is done: a whole step works here. Remove $RUN"
else
  echo "the training is done. Its weights as a model directory: bash examples/pear_go/export.sh $CONFIG"
fi
