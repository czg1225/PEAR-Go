# Recipes

A recipe is one shell script. Its settings are the variables at the top of the script. A training or evaluation
recipe runs on the head of a Ray cluster, and its extra arguments are Hydra overrides.

- **[pear_go](pear_go/README.md)**: PEAR-Go's training and evaluation on one or two machines of 8 x B200. Its scripts
  start Ray themselves
- **[models/qwen3_8_27b_pear](models/qwen3_8_27b_pear)**: PEAR's recipes for Qwen3.8-27B
  - **[train](models/qwen3_8_27b_pear/train/README.md)**: Robot-use RL in three stages, on LIBERO and RoboDojo
  - **[deploy](models/qwen3_8_27b_pear/deploy/README.md)**: Served by vLLM on one GB300 or RTX 5090, and the robot
    station that runs with it
- **[eval](eval/README.md)**: One evaluation per benchmark: LIBERO, LIBERO-Plus, LIBERO-Pro, RoboDojo, RoboLab-120
  and nine general benchmarks
