# Training

[README](../README.md#training) shows how to run the three stages. This page has what you may need beyond that.

- [What a Launch Does](#what-a-launch-does)
- [The Run Directory](#the-run-directory)
- [Is It Learning?](#is-it-learning)
- [Hardware](#hardware)
- [Variables of a Launch](#variables-of-a-launch)
- [Your Own Tasks](#your-own-tasks)
- [Your Own Ray Cluster and Other GPUs](#your-own-ray-cluster-and-other-gpus)
- [Troubleshooting](#troubleshooting)

## What a Launch Does

`examples/pear_go/train.sh <config>`

1. reads the settings from `examples/pear_go/configs/<config>.sh`,
2. checks the machine: its GPUs, its memory, the installation, the weights and the episodes,
3. starts Ray, and with a `16gpu` config waits for the second machine,
4. runs `examples/pear_go/recipe.sh`, which turns the settings into the options of the trainer,
5. stops Ray when the training ends, fails or is stopped.

Training is asynchronous. The vLLM replicas generate episodes all the time, and the actor updates the model as soon as
128 groups of 8 episodes are ready. Groups in which all episodes succeed or all fail teach nothing and are skipped.

`Ctrl-C` stops a launch cleanly. To keep one running after you log out, start it inside `tmux` or with `nohup`.

## The Run Directory

| Path | Content |
| --- | --- |
| `progress.log` | One line every 10 seconds: the step, the episodes done, the success rate, the generation speed |
| `train.log` | The log of the trainer, with the metrics of every step |
| `metrics_*.jsonl`, `tensorboard/` | The same metrics as data |
| `ckpt/` | The last two checkpoints, about 300 GB each, and with `KEEP_BEST=true` the best weights in `ckpt/best`, by the success rate of one step's training episodes (`keep_best.window`) |
| `sim/` | The logs of the simulators and of the episodes |
| `hydra/` | The full configuration of every launch |
| `memory_*.log`, `ray_*.log` | The host memory and the Ray log of each machine |

**Resume.** The command of a run also resumes it, from its latest checkpoint. With two machines, give it again on both.
When the first machine stops or crashes, the command on the second one ends by itself within about three minutes. Wait
for it before you start again. To start from nothing, remove the run directory or give another one as `RUN`.

**Export.** `examples/pear_go/export.sh <config>` writes the weights as a Hugging Face model directory: the best ones if
the run kept them, otherwise the latest. Add a step, such as `93`, to choose a checkpoint that is still in `ckpt/`.
After the export the checkpoints are no longer needed.

## Is It Learning?

Look at these metrics:

| Metric | Meaning |
| --- | --- |
| `training/filter_groups/avg@n` | The success rate of all episodes of the step, before any is skipped |
| `training/thinking_allowance/success_tokens/mean` | The tokens of a successful episode |
| `training/thinking_allowance/success_first_turn_thinking/mean` | The thinking of the first turn, next to its allowance |
| `training/thinking_allowance/success_later_turn_thinking/mean` | The thinking of a later turn, next to its allowance |
| `training/thinking_allowance/success_reward/mean` | What TAR leaves of a success: 1 when all thinking stays within the allowances |

In our runs the success rate, with equal weight for every task, goes from 9% to 70% in stage 1. It starts stage 2 at 33%
and ends it at 80%, and goes from 70% to 76% in stage 3, where the long tasks join. Steps differ by a few points, because
each one draws other tasks.

## Hardware

| | 8 GPUs | 16 GPUs |
| --- | --- | --- |
| Machines | 1 | 2 |
| GPUs that train | 4 | 4 |
| GPUs that generate | 4 (two replicas) | 12 (six replicas) |
| Host memory per machine | About 1 TB | About 1 TB |
| CPU cores per machine | 112 in our runs | 112 in our runs |
| Simulators per machine, one core each | 32 to 48 | 16 to 64 |

**What we ran.** All results of the paper come from the 16-GPU configs. On 8 GPUs we ran an earlier version of stage 1 for
31 steps, at 72 to 82 minutes a step and up to 973 GB of host memory. It allowed episodes four times as long as the
config does now, so expect shorter steps. The current configs of stages 1 and 3 passed `--smoke` on 8 GPUs. We have not
trained stages 2 and 3 on 8 GPUs yet, so watch `memory_*.log` during the first steps.

**Host memory.** An episode of a full task holds dozens of camera frames, and a step trains on 1,024 episodes. When the
memory runs short:

- Raise `UPDATE_CHUNKS`. The update reads the batch in this many parts and adds up their gradients. The result is the
  same, and only one part is in memory at a time.
- Lower `SESSIONS_PER_REPLICA`, the episodes each replica works on at once.
- Set `REFILL_DURING_UPDATE=false`, so that no new episodes start during an update.

**GPU memory.** The GPUs that train hold one episode of the truncation length. Lower `MAX_RESPONSE` when they run out.

## Variables of a Launch

Besides the settings in the config files:

| Variable | Default | Meaning |
| --- | --- | --- |
| `WORK_DIR` | Required | The directory that `scripts/install.sh` filled |
| `RUN` | Set by the config | The run directory |
| `LOCAL_DIR` | `/var/tmp/$USER/pear` | A directory on a disk of the machine itself, for Ray and for compiled kernels. At most 31 characters |
| `PORT` | 6379 | The port of Ray on the first of two machines |
| `NODE_IP` | Found by Ray | The address of this machine, when it has several networks |
| `SAVE_FREQ` | 1 | A checkpoint every so many steps |
| `LOGGER` | `'["console","file","tensorboard"]'` | Where the metrics go. Add `"wandb"` for Weights & Biases |

Any option of [training.yaml](../pear/configs/training.yaml) and of veRL can follow the config as `key=value`:

```bash
bash examples/pear_go/train.sh stage1_atomic_8gpu actor_rollout_ref.actor.optim.lr=5e-7
```

**A job scheduler.** Run the same commands inside the job: one on the node for 8 GPUs, or one on each node for 16 GPUs,
where the second gets `--join` with the address of the first. The order does not matter, as each machine waits for the
other.

## Your Own Tasks

**Other LIBERO episodes.** An episode file lists the suites, tasks and initial states to train on:

```json
{"env_class": "pear.envs.libero.env.LiberoEnv", "data_source": "suite",
 "env": {"suite": ["libero_goal"], "task_id": [3, 7], "trial_id": "0-49"}}
```

```bash
EPISODES=my_episodes.json RUN=$WORK_DIR/runs/my_tasks bash examples/pear_go/train.sh stage2_short_tasks_8gpu
```

**Your own atomic tasks.** [pear/envs/libero_atomic](../pear/envs/libero_atomic) has three parts that you can copy or
change: `tasks.py` splits each LIBERO task into steps and judges the end of an attempt, `env.py` starts an episode in the
middle of a demonstration, and `episodes.py` turns the rows of
[LIBERO-Atomic](https://huggingface.co/datasets/Zigeng/LIBERO-Atomic) into an episode file. To train on a part of the
dataset, filter the list `env` of `$WORK_DIR/datasets/libero_atomic/episodes.json`.

**Another simulator.** A family of environments is a class like those in [pear/envs](../pear/envs) with a tool
configuration beside it. TAR works for every environment with a 0/1 reward.

## Your Own Ray Cluster and Other GPUs

`examples/pear_go/recipe.sh` runs on any Ray cluster whose machines started with `scripts/start_ray_node.sh`. Use it for
more machines or other GPUs:

```bash
bash scripts/start_ray_node.sh trainer                   # the first machine
bash scripts/start_ray_node.sh rollout <first ip>:6379   # every other machine

# on the first machine
GPU=h100 TRAINER_NNODES=1 ROLLOUT_NNODES=<number> RAY_ADDRESS=<first ip>:6379 \
  TASKS=atomic TAR_SCALE=8000 MAX_RESPONSE=32000 RUN=$WORK_DIR/runs/my_stage1 bash examples/pear_go/recipe.sh
```

`GPU` is `b200`, `gb300` or `h100`. The settings for GB300 and H100 are PEAR's own. We only tested B200.

## Troubleshooting

| What you see | What to do |
| --- | --- |
| `no program runs from ...` | The disk of `LOCAL_DIR` forbids programs. Set `LOCAL_DIR` to a directory on another local disk |
| `... is too long for the paths of Ray's sockets` | Set `LOCAL_DIR` to a shorter path |
| The first machine keeps waiting for the second one | The second machine must reach the address and the port it prints. Set `NODE_IP` when the first one has several networks |
| `Ray did not start` | Another Ray may still run on this machine. The log named in the message says more |
| A process was killed for the host memory | See [Hardware](#hardware). `memory_*.log` shows what took it |
| Many episodes end in an error | The logs in `sim/` name the cause |
| The run stopped | Give the same command again. It resumes |
