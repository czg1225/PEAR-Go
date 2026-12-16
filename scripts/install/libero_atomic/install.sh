#!/usr/bin/env bash
# The dataset LIBERO-Atomic (https://huggingface.co/datasets/Zigeng/LIBERO-Atomic) as the episodes of PEAR-Go's stage 1:
# $WORK_DIR/datasets/libero_atomic/episodes.json and the simulator states beside it, written by
# pear/envs/libero_atomic/episodes.py in the training environment, which it makes when it is missing (the target verl).
#   WORK_DIR=<work dir> bash scripts/install.sh libero_atomic
#   LIBERO_ATOMIC_DATA=<dir>: the dataset's folder on this machine, instead of the download
set -euo pipefail

# shellcheck source=../common.sh
source "$(dirname "$0")/../common.sh"

PYTHON=$ENVS/verl/bin/python
if [ ! -x "$PYTHON" ]; then
  bash "$INSTALL_DIR/verl/install.sh"
fi
HF_HOME=$WORK_DIR/cache/hf HF_HUB_OFFLINE=0 HF_HUB_DISABLE_TELEMETRY=1 PYTHONPATH=$ROOT \
  "$PYTHON" -m pear.envs.libero_atomic.episodes "$WORK_DIR/datasets/libero_atomic" \
  ${LIBERO_ATOMIC_DATA:+--data "$LIBERO_ATOMIC_DATA"}
