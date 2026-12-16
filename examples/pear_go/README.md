# PEAR-Go

[The main README](../../README.md#training) shows how to use these scripts. All of them need `WORK_DIR`, the directory
that `scripts/install.sh` filled.

| File | What it does |
| --- | --- |
| `train.sh` | Trains a stage on one or two machines: checks, Ray, training. Resumes a run that was stopped |
| `export.sh` | Writes the weights of a run as a model directory |
| `eval.sh` | Evaluates a model on LIBERO, LIBERO-PRO, LIBERO-Plus or RoboLab-120 |
| `configs/` | The settings of the three stages, for 8 and for 16 GPUs |
| `recipe.sh` | The options of the trainer, for a Ray cluster of your own |
| `common.sh` | What the scripts share |
| `released_model.sh` | The version of the released model that `scripts/install.sh pear_go_model` downloads |

Each script explains its arguments at its top. Longer guides: [Training](../../docs/training.md) and
[Evaluation](../../docs/evaluation.md).
