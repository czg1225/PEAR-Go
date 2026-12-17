# shellcheck shell=bash disable=SC2034
# Stage 2 of PEAR-Go: the full tasks of LIBERO-Spatial, -Object and -Goal, from stage 1's weights.
# Two machines of 8 x B200, the paper's setting:
#   bash examples/pear_go/train.sh stage2_short_tasks_16gpu              # on the first
#   bash examples/pear_go/train.sh stage2_short_tasks_16gpu --join <ip>  # on the second
# Sourced by examples/pear_go/train.sh, which the variables of the caller's shell reach first.

# ---- the run: its directory, the weights it starts from, its episodes, and where export.sh puts its weights ----
RUN=${RUN:-$WORK_DIR/runs/stage2_short_tasks}
TASKS=${TASKS:-libero}
MODEL=${MODEL:-$WORK_DIR/models/pear_go_stage1}
# 1,500 episodes: 3 suites x 10 tasks x 50 initial states
EPISODES=${EPISODES:-$ROOT/pear/envs/libero/configs/libero_gso_all.json}
EXPORT=${EXPORT:-$WORK_DIR/models/pear_go_stage2}
MODEL_HINT="Stage 1 makes them: bash examples/pear_go/export.sh stage1_atomic_16gpu"
EPISODES_HINT="It comes with the repository"

# ---- the training: GRPO on BATCH groups of N episodes a step ----
# our run for the paper took 93
STEPS=${STEPS:-200}
BATCH=${BATCH:-128}
N=${N:-8}
# true: keeps the weights with the best pass rate of the training's own episodes in RUN/ckpt/best
KEEP_BEST=${KEEP_BEST:-false}

# ---- the Thinking Allowance Reward, in tokens ----
# a turn thinks freely up to its allowance; the episode's thinking beyond it, summed, is its excess E, and a success is
# worth 1 / (1 + E / TAR_SCALE)
TAR_FIRST_TURN=${TAR_FIRST_TURN:-3500}
TAR_LATER_TURNS=${TAR_LATER_TURNS:-1000}
TAR_SCALE=${TAR_SCALE:-16000}
# the truncation length: an episode that uses it up fails
MAX_RESPONSE=${MAX_RESPONSE:-48000}

# ---- hardware: two machines, 4 GPUs of the first train, its other 4 and the second's 8 generate (six replicas) ----
MACHINES=2
# episodes a replica works on at once
SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-64}
# simulator processes, a CPU core each, on each machine
FIRST_SIMULATORS=${FIRST_SIMULATORS:-52}
SECOND_SIMULATORS=${SECOND_SIMULATORS:-52}
# episodes go on while the actor updates
REFILL_DURING_UPDATE=${REFILL_DURING_UPDATE:-true}
# the step's batch goes through the actor in this many parts of one update: more parts, less host memory
UPDATE_CHUNKS=${UPDATE_CHUNKS:-8}
