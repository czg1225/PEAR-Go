# shellcheck shell=bash disable=SC2034
# Stage 1 of PEAR-Go: LIBERO-Atomic's short tasks, from Qwen3.8-27B.
# One machine of 8 x B200:
#   bash examples/pear_go/train.sh stage1_atomic_8gpu
# Sourced by examples/pear_go/train.sh, which the variables of the caller's shell reach first.

# ---- the run: its directory, the weights it starts from, its episodes, and where export.sh puts its weights ----
RUN=${RUN:-$WORK_DIR/runs/stage1_atomic}
TASKS=${TASKS:-atomic}
MODEL=${MODEL:-$WORK_DIR/models/Qwen3.8-27B}
# LIBERO-Atomic's 12,492 starts
EPISODES=${EPISODES:-$WORK_DIR/datasets/libero_atomic/episodes.json}
EXPORT=${EXPORT:-$WORK_DIR/models/pear_go_stage1}
MODEL_HINT="Download them: bash scripts/download_model.sh"
EPISODES_HINT="Download them: bash scripts/install.sh libero_atomic"

# ---- the training: GRPO on BATCH groups of N episodes a step ----
# our run for the paper took 195
STEPS=${STEPS:-200}
BATCH=${BATCH:-128}
N=${N:-8}
KEEP_BEST=${KEEP_BEST:-false}

# ---- the Thinking Allowance Reward, in tokens ----
# a turn thinks freely up to its allowance; the episode's thinking beyond it, summed, is its excess E, and a success is
# worth 1 / (1 + E / TAR_SCALE)
TAR_FIRST_TURN=${TAR_FIRST_TURN:-3500}
TAR_LATER_TURNS=${TAR_LATER_TURNS:-1000}
TAR_SCALE=${TAR_SCALE:-8000}
# the truncation length: an episode that uses it up fails
MAX_RESPONSE=${MAX_RESPONSE:-32000}

# ---- hardware: one machine, 4 GPUs train, 4 generate (two replicas) ----
MACHINES=1
# episodes a replica works on at once
SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-128}
# simulator processes, a CPU core each
FIRST_SIMULATORS=${FIRST_SIMULATORS:-32}
# no episodes while the actor updates: the machine's memory holds one step's
REFILL_DURING_UPDATE=${REFILL_DURING_UPDATE:-false}
# the step's batch goes through the actor in this many parts of one update: more parts, less host memory
UPDATE_CHUNKS=${UPDATE_CHUNKS:-4}
