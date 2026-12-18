<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pear_go_logo_dark.svg">
  <img alt="PEAR-Go" src="docs/assets/pear_go_logo_light.svg" width="420">
</picture>

## Learning to Use Robots Efficiently

<p>
  <a href="LICENSE">
    <img alt="License" src="https://img.shields.io/badge/License-Apache--2.0-4E94CE.svg">
  </a>
  <a href="https://arxiv.org/abs/2612.29072">
    <img alt="Paper" src="https://img.shields.io/badge/Paper-arXiv-B31B1B.svg?logo=arxiv&logoColor=white">
  </a>
  <a href="https://czg1225.github.io/PEAR-Go-Project-Page/">
    <img alt="Project Page" src="https://img.shields.io/badge/Project-Page-1F7883.svg?logo=githubpages&logoColor=white">
  </a>
  <a href="https://huggingface.co/Zigeng/PEAR-Go-27B-LIBERO">
    <img alt="Model" src="https://img.shields.io/badge/HuggingFace-Model-FFB000.svg">
  </a>
  <a href="https://huggingface.co/datasets/Zigeng/LIBERO-Atomic">
    <img alt="Dataset" src="https://img.shields.io/badge/HuggingFace-Dataset-FFB000.svg">
  </a>
</p>

</div>

https://github.com/user-attachments/assets/8c0f9200-e471-4f98-b29d-33727621a890

> **PEAR-Go: Learning to Use Robots Efficiently**  
> [Zigeng Chen](https://czg1225.github.io/chenzigeng99/)\*, [Zhenxiong Tan](https://github.com/Yuanshi9815)\*, [Ruonan Yu](https://scholar.google.com/citations?user=UHP95egAAAAJ&hl=en)\*, [Xinchao Wang](https://sites.google.com/site/sitexinchaowang/)†  
> National University of Singapore  
> \* Equal contribution, † Corresponding author

---

<a id="updates"></a>

## ⭐ Updates

- **[December 17, 2026]**: The paper is on [arXiv](https://arxiv.org/abs/2612.29072).
- **[December 17, 2026]**: Code, model and dataset are available.

---

<a id="highlights"></a>

## 💪 Highlights

- **Efficient training**: over 80% lower training cost than PEAR. Going from the base model to the final one takes about
  3,000 B200 GPU-hours, against about 33,000 H100 GPU-hours for PEAR.
- **Concise reasoning**: 78% fewer generated tokens per episode than PEAR on LIBERO, with higher success (76.5% against
  73.4%).
- **Short context**: an option at inference cuts the context per turn by another 42 to 69%, without retraining.
- **Generalization**: trained on LIBERO only, it also beats PEAR on LIBERO-PRO, LIBERO-Plus and RoboLab-120.
- **Easy to reproduce**: one command installs everything, one command trains a stage, one command runs a benchmark.

<div align="center">
  <img src="docs/assets/atomic_tasks.png" width="95%" />
  <br>
  <em>Atomic-Task Training cuts a demonstration into atomic tasks and starts them from several states along its trajectory (1–5).</em>
</div>

---

## 📚 Table of Contents

- [💡 Introduction](#introduction)
- [💻 Model and Dataset](#model-and-dataset)
- [🚀 Quick Start](#quick-start)
- [🔧 Installation](#installation)
- [🔥 Training](#training)
- [⚡ Evaluation](#evaluation)
- [🧩 Use Our Methods in Your Project](#methods)
- [☀️ Acknowledgement](#acknowledgement)
- [📖 Citation](#citation)

---

<a id="introduction"></a>

## 💡 Introduction

A robot-use agent is a general reasoning model that controls a robot directly. In each turn it gets the state of the arm
and two camera frames, thinks, and answers with the next motion. Reinforcement learning with a 0/1 success reward trains
such agents well, but at a high cost. PEAR-Go lowers this cost with three methods.

**1. Atomic-Task Training.** At first the base model almost never solves a full task, so it almost never sees a reward.
We therefore train it on atomic tasks first. Each training demonstration is cut at its gripper actions into short tasks,
such as *pick up the soup* and *place it in the basket*, each with its own instruction and success check. Every one of
them then gets **several start states along the demonstrated trajectory**: grasping starts at the beginning or halfway
through the reach, and placing starts when the object has just been grasped, has been lifted, or is halfway through the
carry. The simulator restores each state directly, so the model can practice placing before it has learned to grasp. The
demonstrations only provide these start states. The model never imitates their actions.

**2. Thinking Allowance Reward (TAR).** Every turn may think freely up to an allowance. Only the thinking beyond it makes
a success worth less. The model learns to think briefly without losing success.

**3. Action-aware Context Dropping (ACD).** At inference, when the gripper closes or opens, a subtask is over. ACD then
drops the thinking and the frames of that subtask and keeps every state and every action.

---

<a id="model-and-dataset"></a>

## 💻 Model and Dataset

### 🤖 [PEAR-Go-27B-LIBERO](https://huggingface.co/Zigeng/PEAR-Go-27B-LIBERO)

A 27B vision-language model that controls a Franka arm directly. It is the final model of the three training stages below.

- **Base model**: [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), trained with reinforcement learning alone
- **Result**: 76.5% success on LIBERO with 13.0k generated tokens per episode
- **License**: Apache-2.0

### 📊 [LIBERO-Atomic](https://huggingface.co/datasets/Zigeng/LIBERO-Atomic)

12,492 short tasks from all 40 LIBERO tasks. Each one has a start state, an instruction and an automatic success check.

- **Tasks**: 5,872 grasp, 5,733 place and 887 others (turn on, open, close, push)
- **Use**: the first training stage, or any reinforcement learning on short robot tasks
- **License**: CC BY 4.0

---

<a id="quick-start"></a>

## 🚀 Quick Start

Evaluate the released model on 40 LIBERO episodes, one for each task, on a machine with B200 GPUs (two are enough):

```bash
git clone https://github.com/czg1225/PEAR-Go.git && cd PEAR-Go
export WORK_DIR=/path/to/work_dir                 # environments, models, data and runs go here

BASE_MODEL=0 bash scripts/install.sh pear_go      # everything but the base model, which only training needs
bash scripts/install.sh pear_go_model             # the released model

bash examples/pear_go/eval.sh libero $WORK_DIR/models/PEAR-Go-27B-LIBERO --episodes 40
```

It ends with the success rate, the generated tokens per episode and the context per turn. Add `--acd` to see the
context shrink.

> **Only want to try the model?** Serve it with plain vLLM, without this repository: the
> [model card](https://huggingface.co/Zigeng/PEAR-Go-27B-LIBERO) has a short Python example.

---

<a id="installation"></a>

## 🔧 Installation

**You need**

- Linux on x86_64, with an NVIDIA driver for CUDA 13
- `git`, `curl`, `tar`, `patch`, `perl`, `gcc` and `g++`
- For training, one or two machines of 8 x B200 (180 GB each) with about 1 TB of host memory each
- A work directory with 150 GB of space for evaluations, or 1.5 TB for training. With two machines, both must see this
  directory and the repository at the same paths

**Install everything** for training and for the evaluations on LIBERO and LIBERO-PRO. No root, conda or Docker needed:

```bash
export WORK_DIR=/path/to/work_dir
bash scripts/install.sh pear_go
```

This builds the Python environments, downloads Qwen3.8-27B and LIBERO-Atomic, and checks the result. All versions are
pinned. Run it again at any time: it only redoes what is missing. On a machine without a GPU it does everything except
the GPU check.

The other benchmarks have their own command:

```bash
bash scripts/install.sh libero_plus    # LIBERO-Plus
bash scripts/install.sh robolab        # RoboLab-120
```

[Installation](docs/getting_started/installation.md) has the details and all options.

---

<a id="training"></a>

## 🔥 Training

Training has three stages. Each one starts from the weights of the stage before.

| Stage | Trains on | 8 GPUs (one machine) | 16 GPUs (two machines) | Steps we ran | B200 GPU-hours |
| --- | --- | --- | --- | ---: | ---: |
| 1 | Atomic tasks of all four suites | `stage1_atomic_8gpu` | `stage1_atomic_16gpu` | 195 | 768 |
| 2 | Full tasks of Spatial, Object and Goal | `stage2_short_tasks_8gpu` | `stage2_short_tasks_16gpu` | 93 | 768 |
| 3 | Full tasks of all four suites | `stage3_all_tasks_8gpu` | `stage3_all_tasks_16gpu` | 105 | 1,536 |

The last two columns are our runs for the paper, on 16 GPUs. They are not limits: every config trains for 200 steps by
default. Set `STEPS` to train shorter or longer, such as `STEPS=93` for stage 2 as we ran it.

The 8-GPU configs train with the same batch and rewards as the 16-GPU ones. They take longer, because only a third as
many GPUs generate the episodes. [Training](docs/training.md#hardware) says what we tested on 8 GPUs.

### 1. Check the Machine

```bash
bash examples/pear_go/train.sh stage1_atomic_8gpu --check    # a few seconds: GPUs, memory, installation, settings
bash examples/pear_go/train.sh stage1_atomic_8gpu --smoke    # two small steps: generation, update, checkpoint
```

### 2. Train

**One machine of 8 GPUs.** Run the three stages one after the other:

```bash
bash examples/pear_go/train.sh stage1_atomic_8gpu
bash examples/pear_go/export.sh stage1_atomic_8gpu         # the weights, for the next stage

bash examples/pear_go/train.sh stage2_short_tasks_8gpu
bash examples/pear_go/export.sh stage2_short_tasks_8gpu

bash examples/pear_go/train.sh stage3_all_tasks_8gpu
bash examples/pear_go/export.sh stage3_all_tasks_8gpu      # the best weights of the run: $WORK_DIR/models/pear_go_stage3
```

**Two machines of 8 GPUs.** Use the `16gpu` configs, and start each stage on both machines:

```bash
bash examples/pear_go/train.sh stage1_atomic_16gpu                             # on the first machine
bash examples/pear_go/train.sh stage1_atomic_16gpu --join <first machine ip>   # on the second machine
```

The scripts start and stop Ray themselves. A run saves a checkpoint after every step and keeps the last two: after a
stop or a crash, the same command resumes it. Stage 3 also keeps its best weights, those with the highest success rate
on the training episodes of the step that follows, and `export.sh` takes them. With a job scheduler, put the same
commands in the job.

### 3. Watch It

Everything is in the run directory, such as `$WORK_DIR/runs/stage1_atomic`:

```bash
tail -f $WORK_DIR/runs/stage1_atomic/progress.log    # the step, the episodes done, the success rate, the speed
```

For Weights & Biases, set `WANDB_API_KEY` and add `LOGGER='["console","file","wandb"]'` before the command.

<div align="center">
  <img src="docs/assets/training_curve.png" width="95%" />
  <br>
  <em>What to expect: the success rate of the training episodes, with equal weight for every task.</em>
</div>

### 4. Change the Settings

The settings of a stage are the variables of its file in [examples/pear_go/configs](examples/pear_go/configs). Edit a
copy, or set a variable for one run:

```bash
RUN=$WORK_DIR/runs/my_run TAR_SCALE=4000 bash examples/pear_go/train.sh stage1_atomic_8gpu
```

| Variable | Meaning | Stage 1 | Stage 2 | Stage 3 |
| --- | --- | ---: | ---: | ---: |
| `TAR_FIRST_TURN` | TAR: thinking allowance of the first turn, in tokens | 3,500 | 3,500 | 3,500 |
| `TAR_LATER_TURNS` | TAR: thinking allowance of each later turn | 1,000 | 1,000 | 1,000 |
| `TAR_SCALE` | TAR: excess thinking at which a success is worth a half. `0` turns TAR off | 8,000 | 16,000 | 16,000 |
| `MAX_RESPONSE` | Truncation length: an episode that uses it up fails | 32,000 | 48,000 | 64,000 |
| `BATCH`, `N` | Groups per step and episodes per group | 128, 8 | 128, 8 | 128, 8 |
| `STEPS` | Training steps. Our runs took 195, 93 and 105 | 200 | 200 | 200 |
| `MODEL`, `EPISODES` | The weights to start from and the episodes to train on | | | |

[Training](docs/training.md) covers the rest: memory, other GPUs, your own tasks and troubleshooting.

---

<a id="evaluation"></a>

## ⚡ Evaluation

One command runs a benchmark on all GPUs of one machine:

```bash
MODEL=$WORK_DIR/models/PEAR-Go-27B-LIBERO     # or a model you trained, such as $WORK_DIR/models/pear_go_stage3

bash examples/pear_go/eval.sh libero $MODEL          # LIBERO, 2,000 episodes
bash examples/pear_go/eval.sh libero_pro $MODEL      # LIBERO-PRO, 8,000 episodes
bash examples/pear_go/eval.sh libero_plus $MODEL     # LIBERO-Plus, 10,030 episodes

bash examples/pear_go/eval.sh libero $MODEL --acd    # any of them with Action-aware Context Dropping
```

- For a quick try, add `--episodes 40`. It runs 40 episodes instead of all, spread over the whole benchmark. On LIBERO
  that is one episode of each task.
- An evaluation that was cut short goes on with the same command.
- On 8 x B200, our model takes about 2.5 hours on LIBERO, 6 on LIBERO-PRO and 10 on LIBERO-Plus.

RoboLab-120 runs in Isaac Sim, on a second machine: [Evaluation](docs/evaluation.md) explains it, with all options and
the output files.

### Results

| Benchmark | Model | Success (%) | Generated tokens per episode | Context tokens per turn |
| --- | --- | ---: | ---: | ---: |
| **LIBERO** | Qwen3.8-27B | 1.3 | 42.1k | 37.7k |
| 2,000 episodes | PEAR | 73.4 | 58.8k | 44.9k |
| | **PEAR-Go** | **76.5** | **13.0k** | 18.5k |
| | PEAR-Go + ACD | 76.2 | 13.1k | **10.8k** |
| **LIBERO-PRO** | Qwen3.8-27B | 1.6 | 41.2k | 36.3k |
| 8,000 episodes | PEAR | 61.8 | 72.0k | 51.9k |
| | **PEAR-Go** | **63.3** | **14.4k** | 19.9k |
| | PEAR-Go + ACD | 60.9 | 15.0k | **11.3k** |
| **LIBERO-Plus** | Qwen3.8-27B | 1.4 | 42.1k | 37.5k |
| 10,030 episodes | PEAR | 60.7 | 77.6k | 53.0k |
| | **PEAR-Go** | **64.8** | **14.2k** | 19.7k |
| | PEAR-Go + ACD | 64.1 | 14.6k | **11.2k** |
| **RoboLab-120** | Qwen3.8-27B | 4.8 | 81.7k | 99.7k |
| 1,200 episodes | PEAR | 20.4 | 195.8k | 106.0k |
| | **PEAR-Go** | **26.8** | **38.6k** | 72.1k |
| | PEAR-Go + ACD | 24.9 | 50.7k | **22.3k** |

PEAR is [Qwen3.8-27B-PEAR-LIBERO_only](https://huggingface.co/mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only), which is trained
on LIBERO only, like ours. We ran all models ourselves, on the same episodes and with the same settings.

---

<a id="methods"></a>

## 🧩 Use Our Methods in Your Project

Each method is a small module with a docstring that explains it:

| Method | Code | Switch |
| --- | --- | --- |
| Atomic-Task Training | [pear/envs/libero_atomic](pear/envs/libero_atomic): the tasks, their start states and their success checks | `TASKS=atomic` |
| Thinking Allowance Reward | [pear/trainer/thinking_allowance.py](pear/trainer/thinking_allowance.py) | `thinking_allowance` in [training.yaml](pear/configs/training.yaml) |
| Action-aware Context Dropping | [pear/agent_loop/context_policy.py](pear/agent_loop/context_policy.py) | `PEAR_CONTEXT_POLICY=acd` |

Outside of this repository:

- **ACD** for any agent that talks to an OpenAI-compatible server is one file without dependencies, `acd.py` in the
  [model repository](https://huggingface.co/Zigeng/PEAR-Go-27B-LIBERO).
- **Atomic tasks** come with a small Python package in the
  [dataset repository](https://huggingface.co/datasets/Zigeng/LIBERO-Atomic), which needs only LIBERO.

The rest of the engine is documented in [PEAR's own README](docs/pear.md), with its recipes for H100 and GB300, its
other benchmarks and its deployment on real robots.

---

<a id="acknowledgement"></a>

## ☀️ Acknowledgement

Our code builds on [PEAR](https://github.com/mit-han-lab/pear), which builds on
[veRL](https://github.com/volcengine/verl), [vLLM](https://github.com/vllm-project/vllm) and
[Ray](https://github.com/ray-project/ray). The tasks come from
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO),
[LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO), [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) and
[RoboLab](https://github.com/NVlabs/RoboLab). We thank their authors for their great work. PEAR-Go is not an official
release of PEAR.

---

<a id="citation"></a>

## 📖 Citation

If our work helps yours, please give us a star ⭐ and cite us:

```bibtex
@article{chen2026peargo,
  title={PEAR-Go: Learning to Use Robots Efficiently},
  author={Chen, Zigeng and Tan, Zhenxiong and Yu, Ruonan and Wang, Xinchao},
  journal={arXiv preprint arXiv:2612.29072},
  year={2026},
  url={https://arxiv.org/abs/2612.29072}
}
```
