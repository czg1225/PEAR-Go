#!/usr/bin/env bash
# PEAR-Go's released model (https://huggingface.co/Zigeng/PEAR-Go-27B-LIBERO), to $WORK_DIR/models/PEAR-Go-27B-LIBERO.
#   WORK_DIR=<work dir> bash scripts/install.sh pear_go_model
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
MODEL_FILE=$ROOT/examples/pear_go/released_model.sh bash "$ROOT/scripts/download_model.sh"
echo "the model: $WORK_DIR/models/PEAR-Go-27B-LIBERO"
