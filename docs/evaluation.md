# Evaluation

`examples/pear_go/eval.sh` evaluates a model directory on one machine. It starts Ray, serves the model on all GPUs, plays
the episodes and prints the results:

```bash
bash examples/pear_go/eval.sh <benchmark> <model directory> [options]
```

| Benchmark | Episodes | Install with | Time on 8 x B200 |
| --- | ---: | --- | --- |
| `libero` | 2,000 | `bash scripts/install.sh pear_go` | 2.5 hours |
| `libero_pro` | 8,000 | `bash scripts/install.sh pear_go` | 6 hours |
| `libero_plus` | 10,030 | `bash scripts/install.sh libero_plus` | 10 hours |
| `robolab` | 1,200 | `bash scripts/install.sh robolab` | 9 hours, with a second machine |

The times are those of PEAR-Go-27B-LIBERO. PEAR takes longer, because it thinks more.

- **LIBERO-PRO** has four kinds of changes with 2,000 episodes each. Its fifth part repeats LIBERO without a change, so
  it is left out.
- **RoboLab-120** plays each of its 120 tasks ten times.

## Options

| Option | Meaning |
| --- | --- |
| `--acd` | Keep the context short with Action-aware Context Dropping |
| `--context <name>` | Another context policy to compare with: `last_1`, `last_4`, `first_turn` or `current_turn` |
| `--episodes <k>` | Only `k` of the episodes, evenly spaced over the benchmark |
| `--run <dir>` | The run directory. Default: `$WORK_DIR/runs/eval_<benchmark>_<model>` |
| `--hours <h>` | Start no new episode after `h` hours, for a job with a time limit |
| `--shard <i>/<n>` | Only part `i` of `n`. Give `n` machines the same `--run` to share an evaluation |

Every model samples with temperature 1 and top-p 0.95, and has at most 256k tokens per episode.

## Results

The run directory holds `summary.json` with

- the success rate, in total and by suite,
- the generated tokens per episode,
- the context tokens per turn.

Each launch adds a `part_*` directory with its logs and its records, one line for each episode in
`val_dumps/eval_0.jsonl`. **Give the same command again to go on** with an evaluation that was cut short: it plays only the
missing episodes and counts all parts together.

Success varies a little between runs, because the model samples. Over LIBERO's 2,000 episodes the standard error is
about one point.

## RoboLab

RoboLab runs in Isaac Sim 5.1. Use two machines: one serves the model, the other runs the simulators.

```bash
bash scripts/install.sh robolab                                          # once

bash examples/pear_go/eval.sh robolab $MODEL                             # on the first machine
bash examples/pear_go/eval.sh robolab $MODEL --join <first machine ip>   # on the second machine
```

The second machine needs glibc 2.35 or newer (Ubuntu 22.04 has it) and a working Vulkan driver. With driver 595 on our
B200 machines, Isaac Sim needed the workaround of
[IsaacSim#568](https://github.com/isaac-sim/IsaacSim/issues/568). We ran the simulators in a container with it, which is
not part of this repository.

Here `--episodes` counts tasks, and each task is played ten times. For a first try, play eight tasks once each:

```bash
N=1 bash examples/pear_go/eval.sh robolab $MODEL --episodes 8 --run $WORK_DIR/runs/robolab_test
```

## Other Models

Any Qwen3.8-27B model directory works, such as [PEAR's](https://huggingface.co/mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only)
or the base model:

```bash
bash examples/pear_go/eval.sh libero $WORK_DIR/models/Qwen3.8-27B
```
