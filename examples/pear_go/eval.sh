#!/usr/bin/env bash
# Evaluates a model on one machine of B200s: it starts Ray, serves the model on all GPUs of the machine, plays the
# benchmark's episodes and prints the success rate, the generated tokens an episode and the context a turn. From the
# repository, with WORK_DIR set:
#   bash examples/pear_go/eval.sh libero <model dir>                # LIBERO, 2,000 episodes
#   bash examples/pear_go/eval.sh libero <model dir> --acd          # with Action-aware Context Dropping
#   bash examples/pear_go/eval.sh libero_pro <model dir>            # LIBERO-PRO's 4 perturbations, 8,000 episodes
#   bash examples/pear_go/eval.sh libero_plus <model dir>           # LIBERO-Plus, 10,030 episodes
#   bash examples/pear_go/eval.sh robolab <model dir>               # RoboLab-120, 10 rollouts a task: the GPUs' machine
#   bash examples/pear_go/eval.sh robolab <model dir> --join <ip>   # and the simulators', with the first one's address
# The same command goes on with an evaluation that was cut short. Options:
#   --acd             drop the context as ACD does (pear/agent_loop/context_policy.py)
#   --context <name>  another context policy of that module: last_1, last_4, ...
#   --episodes <k>    only k of the benchmark's episodes, evenly spaced; with robolab k of its tasks, 10 rollouts each
#                     or N of them with the variable N
#   --run <dir>       the run directory, by default WORK_DIR/runs/eval_<benchmark>_<model>[_<context>]
#   --hours <h>       start no episode after h hours: a job with a time limit then ends with whole episodes
#   --shard <i>/<n>   only part i of n of the episodes, to share an evaluation between n machines
#   <key>=<value>     Hydra overrides of pear/configs/embodied.yaml
set -euo pipefail

# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"
cd "$ROOT"
USAGE="bash examples/pear_go/eval.sh <libero | libero_pro | libero_plus | robolab> <model dir> [options]"
BENCHMARK=${1:-}
MODEL=${2:-}
if [ -z "$BENCHMARK" ] || [ -z "$MODEL" ]; then
  fail "usage: $USAGE"
fi
shift 2
CONTEXT=full
EPISODE_N=
SHARD=1/1
HOURS=
JOIN=
OVERRIDES=()
while [ $# -gt 0 ]; do
  case "$1" in
    --acd) CONTEXT=acd ;;
    --context | --episodes | --run | --hours | --shard | --join)
      if [ $# -lt 2 ]; then
        fail "$1 takes a value"
      fi
      case "$1" in
        --context) CONTEXT=$2 ;;
        --episodes) EPISODE_N=$2 ;;
        --run) RUN=$2 ;;
        --hours) HOURS=$2 ;;
        --shard) SHARD=$2 ;;
        --join) JOIN=$2 ;;
      esac
      shift
      ;;
    --*) fail "unknown option $1. $USAGE" ;;
    *) OVERRIDES+=("$1") ;;
  esac
  shift
done

# ---- user-adjustable, as variables ----
export GPU=${GPU:-b200}
# the episodes a replica (two GPUs) works on at once
SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-}
# a replica's share of its GPUs' memory: more than in training, as no weights are synced
REPLICA_GPU_MEMORY=${REPLICA_GPU_MEMORY:-0.92}
# the LIBERO simulators, a process and a CPU core each
SIMULATORS=${SIMULATORS:-}
# the rollouts of each episode
N=${N:-}
# ---- end user-adjustable ----

# ---- the benchmark ----
case "$BENCHMARK" in
  libero | libero_pro | libero_plus)
    SIMULATOR_ENV=$BENCHMARK
    SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-22}
    N=${N:-1}
    ;;
  robolab)
    SIMULATOR_ENV=robolab
    # 4 replicas x 16 sessions: the Apps of 8 GPUs
    SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-16}
    export ROBOLAB_APPS_PER_GPU=${ROBOLAB_APPS_PER_GPU:-8}
    N=${N:-10}
    ;;
  *) fail "unknown benchmark $BENCHMARK. $USAGE" ;;
esac
case "$BENCHMARK" in
  libero) ALL_EPISODES=$ROOT/pear/envs/libero/configs/libero_all.json ;;
  # without its unperturbed episodes, which are LIBERO's
  libero_pro) ALL_EPISODES=$ROOT/pear/envs/libero_pro/configs/perturbed.json ;;
  libero_plus) ALL_EPISODES=$ROOT/pear/envs/libero_plus/configs/all.json ;;
  robolab) ALL_EPISODES=$ROOT/pear/envs/robolab/configs/benchmark.json ;;
esac
ALL_EPISODES=${EPISODES:-$ALL_EPISODES}

# ---- the checks ----
check_installation verl "$SIMULATOR_ENV"
if [ -n "$JOIN" ] && [ "$BENCHMARK" != robolab ]; then
  fail "--join is for RoboLab, whose simulators run on a machine of their own"
fi
require_path "$MODEL/config.json" "give the model's directory, e.g. what scripts/install.sh pear_go_model downloads"
require_path "$ALL_EPISODES" "the episodes"
MODEL=$(realpath "$MODEL")
RUN_NAME=eval_${BENCHMARK}_$(basename "$MODEL")
if [ "$CONTEXT" != full ]; then
  RUN_NAME+=_$CONTEXT
fi
RUN=$(readlink -m "${RUN:-$WORK_DIR/runs/$RUN_NAME}")
mkdir -p "$RUN"

# ---- the simulators' machine of RoboLab, with GPUs of its own choice ----
if [ -n "$JOIN" ]; then
  GPU=simulator check_machine 1 0
  join_cluster "$JOIN" robolab "$RUN"
  exit 0
fi
check_machine 2 0
GPU_N=$(nvidia-smi -L | grep -c '^GPU ')
if [ $((GPU_N % 2)) -ne 0 ]; then
  fail "$(hostname) has $GPU_N GPUs: a replica takes two"
fi

# ---- the episodes that are left ----
# a run directory holds one evaluation: its parts are counted together
SETTING="benchmark $BENCHMARK, model $MODEL, context $CONTEXT, $N rollouts an episode"
if [ -f "$RUN/setting.txt" ] && [ "$(< "$RUN/setting.txt")" != "$SETTING" ]; then
  fail "$RUN holds another evaluation ($(< "$RUN/setting.txt")): give another --run"
fi
echo "$SETTING" > "$RUN/setting.txt"
parts() {
  PYTHONPATH=$ROOT "$VERL_ENV/bin/python" -m pear.eval.parts "$@" --rollouts "$N"
}
PART=$RUN/part_$(date -u +%Y%m%dT%H%M%SZ)_$(hostname -s)
mkdir -p "$PART"
LEFT=$(parts remaining "$RUN" "$ALL_EPISODES" "$PART/episodes.json" --shard "$SHARD" \
  ${EPISODE_N:+--episodes "$EPISODE_N"})
if [ "$LEFT" = 0 ]; then
  rmdir "$PART" 2> /dev/null || true
  parts summary "$RUN"
  exit 0
fi

# ---- this part ----
export GPUS_PER_NODE=$GPU_N SESSIONS_PER_REPLICA REPLICA_GPU_MEMORY
ENV_VAR=+ray_kwargs.ray_init.runtime_env.env_vars
if [ "$CONTEXT" != full ]; then
  OVERRIDES+=("$ENV_VAR.PEAR_CONTEXT_POLICY=$CONTEXT")
fi
if [ -n "$HOURS" ]; then
  SECONDS_TO_RUN=$(awk -v hours="$HOURS" 'BEGIN {printf "%d", 3600 * hours}')
  OVERRIDES+=("trainer.eval_submit_until=$(($(date +%s) + SECONDS_TO_RUN))")
fi
if [ "$BENCHMARK" = robolab ]; then
  HEAD_IP=$(node_ip)
  export NODE_IP=$HEAD_IP SIM_NNODES=1
  RAY_ADDRESS=$HEAD_IP:$PORT
else
  # 6 a GPU, as long as the machine has the cores
  CORES=$(($(nproc) * 3 / 4))
  SIMULATORS=${SIMULATORS:-$((6 * GPU_N < CORES ? 6 * GPU_N : CORES))}
  export LIBERO_SERVERS_PER_NODE=$SIMULATORS
  # a simulator's process is started again after this many calls, as its memory grows with them
  OVERRIDES+=("$ENV_VAR.SIM_PROCESS_MAX_CALLS='${SIM_PROCESS_MAX_CALLS:-200}'")
  PORT=$(free_port)
  RAY_ADDRESS=127.0.0.1:$PORT
fi
export RAY_ADDRESS
echo "$SETTING: $LEFT episodes to run on $GPU_N GPUs"
start_ray rollout "$PART"
wait_for_ray
if [ "$BENCHMARK" = robolab ]; then
  echo "waiting for the simulators' machine, of $GPU_N GPUs. Run on it, from the same repository and WORK_DIR:"
  echo "  bash examples/pear_go/eval.sh robolab $MODEL --run $RUN --join $RAY_ADDRESS"
  wait_for_machines "$GPU_N" robolab
fi
echo "Ray is up at $RAY_ADDRESS, the evaluation starts. Its log: $PART/train.log, its progress: $PART/progress.log"
STATUS=0
ROLLOUT_NNODES=1 MODEL=$MODEL EVAL_STEP=0 RUN=$PART EPISODES=$PART/episodes.json N=$N \
  run_driver bash "$ROOT/examples/eval/eval_$BENCHMARK.sh" "${OVERRIDES[@]}" || STATUS=$?

parts summary "$RUN"
if [ "$STATUS" -ne 0 ]; then
  fail "the evaluation ended early: $PART/train.log. The same command goes on with the episodes that are left"
fi
