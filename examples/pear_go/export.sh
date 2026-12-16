#!/usr/bin/env bash
# Writes the weights of a stage's run as a model directory, which the next stage starts from and eval.sh takes: the best
# ones the run kept (KEEP_BEST, on in stage 3), or its latest checkpoint's. It needs no GPU, but host memory for the
# model:
#   bash examples/pear_go/export.sh stage1_atomic_16gpu            # to the EXPORT of the config file
#   bash examples/pear_go/export.sh stage2_short_tasks_16gpu 93    # a step whose checkpoint is in RUN/ckpt, or latest
# Variables: RUN and EXPORT, instead of the config file's.
set -euo pipefail

# shellcheck source=common.sh
source "$(dirname "$0")/common.sh"
CONFIG=${1:?the config of the run, as given to examples/pear_go/train.sh}
STEP=${2:-}
CONFIG_FILE=$(find_config "$CONFIG")
check_installation verl
# shellcheck source=configs/stage1_atomic_8gpu.sh
source "$CONFIG_FILE"

LATEST_FILE=$RUN/ckpt/latest_checkpointed_iteration.txt
if [ -z "$STEP" ]; then
  STEP=latest
  if [ -d "$RUN/ckpt/best/actor" ]; then
    STEP=best
  fi
fi
case "$STEP" in
  best)
    CHECKPOINT=$RUN/ckpt/best
    require_path "$CHECKPOINT/best.json" "the run kept no best weights yet (KEEP_BEST)"
    echo "the run's best weights: $(tr -d '\n' < "$CHECKPOINT/best.json")"
    ;;
  latest)
    require_path "$LATEST_FILE" "the run has no checkpoint"
    CHECKPOINT=$RUN/ckpt/global_step_$(< "$LATEST_FILE")
    ;;
  *) CHECKPOINT=$RUN/ckpt/global_step_$STEP ;;
esac
require_path "$CHECKPOINT/actor" "the checkpoints of this run: $(cd "$RUN/ckpt" 2> /dev/null && echo *)"
if [ -e "$EXPORT" ]; then
  fail "$EXPORT exists: remove it, or give another directory as EXPORT"
fi

# written next to its place and then renamed: a directory there is a whole model
rm -rf "$EXPORT.partial"
bash "$ROOT/scripts/export_checkpoint.sh" "$CHECKPOINT" "$EXPORT.partial"
mv "$EXPORT.partial" "$EXPORT"
echo "$CHECKPOINT" > "$EXPORT/source.txt"
echo "the model: $EXPORT"
