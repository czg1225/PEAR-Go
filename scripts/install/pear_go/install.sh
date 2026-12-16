#!/usr/bin/env bash
# Everything PEAR-Go's training and its evaluations on LIBERO and LIBERO-PRO need under $WORK_DIR, from nothing: the
# training environment (the target verl), the simulators (libero, libero_pro), the dataset (libero_atomic) and the base
# model (scripts/download_model.sh), then a check of what they made. A machine without a GPU builds all of it for a
# B200 and leaves the check out; run it again on a GPU machine, where it finds the rest made and only checks.
#   WORK_DIR=<work dir> bash scripts/install.sh pear_go
#   BASE_MODEL=0: without the base model (56 GB), which only stage 1 starts from
set -euo pipefail

# shellcheck source=../common.sh
source "$(dirname "$0")/../common.sh"

# prints the env args of the episode file's first episode that starts in a demonstration
FIRST_DEMO_EPISODE='
import json, sys
from pear.utils.episode_files import read_episodes
print(next(json.dumps(episode.env_args) for episode in read_episodes(sys.argv[1]) if "demo" in episode.env_args))
'

# The first observation of an episode of stage 1, which starts in the middle of a demonstration, from a simulator
# process as a server runs it. (The targets libero and libero_pro check their simulators themselves.)
check_episodes() {
  local python=$ENVS/verl/bin/python
  local env_args

  env_args=$(PYTHONPATH=$ROOT "$python" -c "$FIRST_DEMO_EPISODE" "$WORK_DIR/datasets/libero_atomic/episodes.json")
  LIBERO_MESA_DIR=$ENVS/mesa LIBERO_PYTHON=$ENVS/libero_pro/bin/python \
    LIBERO_CONFIG_PATH=$ENVS/libero_pro/etc/libero PYTHONPATH=$ROOT \
    "$ENVS/libero_pro/bin/python" -m pear.sim.checker \
    --tool-config "$ROOT/pear/envs/libero_atomic/configs/tool_config.yaml" \
    --env-args "$env_args" --log-dir "$WORK_DIR/runs/install/libero_atomic"
}

# The training environment's tests on this machine's GPU, under the variables its processes run with.
check_training_environment() {
  (
    export VERL_ENV=$ENVS/verl LOCAL_DIR=$WORK_DIR/cache/environment_test
    # shellcheck source=../../gpu_process_variables.sh
    source "$ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
    "$VERL_ENV/bin/python" -m pytest "$ROOT/tests/test_training_environment_on_gpu.py"
  )
}

require_tools curl getent tar sha256sum git patch perl gcc g++
HAS_GPU=false
if nvidia-smi -L > /dev/null 2>&1; then
  HAS_GPU=true
else
  export CUDA_ARCH=${CUDA_ARCH:-$B200_CUDA_ARCH}
fi

echo "== 1. the training environment ($WORK_DIR/envs/verl)"
bash "$INSTALL_DIR/verl/install.sh"
echo "== 2. the LIBERO simulator"
bash "$INSTALL_DIR/sim/libero/install.sh"
echo "== 3. the LIBERO-PRO simulator, whose scenes the atomic tasks are set in"
bash "$INSTALL_DIR/sim/libero_pro/install.sh"
echo "== 4. LIBERO-Atomic ($WORK_DIR/datasets/libero_atomic)"
bash "$INSTALL_DIR/libero_atomic/install.sh"
if [ "${BASE_MODEL:-1}" != 0 ]; then
  echo "== 5. the base model ($WORK_DIR/models/Qwen3.8-27B)"
  bash "$ROOT/scripts/download_model.sh"
fi
echo "== 6. the checks"
check_episodes
if [ "$HAS_GPU" = true ]; then
  check_training_environment
  echo "PEAR-Go is installed and checked"
else
  echo "PEAR-Go is installed. $(hostname) has no GPU: run this again on a GPU machine to check the kernels there"
fi
