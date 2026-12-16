"""The training episodes of the atomic-task family from the LIBERO-Atomic dataset
(https://huggingface.co/datasets/Zigeng/LIBERO-Atomic): one episode per row, with AtomicTaskEnv's env args.

    python -m pear.envs.libero_atomic.episodes <out dir> [--data <the dataset's folder>]

Without --data the dataset's ``starts`` (8 MB, no pictures) is downloaded first. It writes
  <out dir>/episodes.json             the episode file a training reads (EPISODES)
  <out dir>/states/<suite>_<id>.npz   the simulator states of the starts taken from demonstrations, by LIBERO task
The episode file names the state files by their absolute paths: write it where every machine of the run sees it, and run
the command again after moving the folder.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from pear.envs.libero_atomic import tasks
from pear.utils import episode_files
from pear.utils.episode_files import EpisodeSpec

DATASET = "Zigeng/LIBERO-Atomic"
DATASET_REVISION = "6087342a56a23068fdd4e39353da67e8d6d01985"
STARTS = "data/starts"  # the dataset's folder of starts, which hold everything but the pictures
ENV_CLASS = "pear.envs.libero_atomic.env.AtomicTaskEnv"
DATA_SOURCE = "suite"  # the env arg a row's data source is
ACTION_DIM = 7  # LIBERO's native action, the gripper's command last


def download() -> Path:
    """Downloads the dataset's starts into the Hugging Face cache and returns the dataset's folder there."""
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(DATASET, repo_type="dataset", revision=DATASET_REVISION, allow_patterns=f"{STARTS}/*")
    )


def read_starts(dataset: Path) -> list[dict[str, Any]]:
    """The rows of the dataset's starts, in their order."""
    import pyarrow.parquet as pq

    files = sorted((dataset / STARTS).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet file in {dataset / STARTS}: is {dataset} the folder of {DATASET}?")

    return [row for file in files for row in pq.read_table(file).to_pylist()]


def atomic_task(start: dict[str, Any]) -> dict[str, Any]:
    """A start's atomic task, as tasks.assign gives it, checked against the instruction the row states."""
    step = tasks.steps(start["suite"], start["task_id"])[start["step_index"]]
    texts = {"grasp": "pick", "place": "place", "unary": "text"}
    task = {
        "type": start["type"],
        "step": start["step_index"],
        "text": step[texts[start["type"]]],
        "goal": start["goal"] or None,
        "object": step.get("object"),
        "final": start["completes_task"],
    }
    if tasks.instruction(task) != start["instruction"]:
        raise ValueError(f"{start['id']}: its instruction is {start['instruction']!r}, not {tasks.instruction(task)!r}")

    return task


class StateFiles:
    """The simulator states of the starts taken from demonstrations, a file per LIBERO task in the layout AtomicEnv
    reads: the start's state at states[t] and the gripper's command before it at actions[t - 1]."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.starts: dict[Path, list[dict[str, Any]]] = defaultdict(list)

    def add(self, start: dict[str, Any]) -> dict[str, Any]:
        """Takes a start's state in; returns where AtomicEnv finds it (its ``demo`` argument)."""
        path = self.directory / f"{start['suite']}_{start['task_id']}.npz"
        self.starts[path].append(start)

        return {"npz": str(path), "t": 2 * len(self.starts[path]) - 1}

    def write(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        for path, starts in self.starts.items():
            states = np.zeros((2 * len(starts), len(starts[0]["sim_state"])))
            actions = np.zeros((2 * len(starts), ACTION_DIM))
            states[1::2] = [start["sim_state"] for start in starts]
            actions[::2, -1] = [start["gripper_command"] for start in starts]
            np.savez_compressed(path, states=states, actions=actions)


def env_args(start: dict[str, Any], states: StateFiles) -> dict[str, Any]:
    """A start's env args, AtomicTaskEnv's constructor arguments."""
    args = {
        "suite": start["suite"],
        "perturbation": "none",
        "task_id": start["task_id"],
        "trial_id": start["source_trial"] or 0,
        "task": atomic_task(start),
        "start_holds": start["steps_done"],
        "kind": start["start_kind"],
        "start": start["id"],
    }
    if start["source"] == "demo":
        args["demo"] = states.add(start)

    return args


def write_episodes(starts: list[dict[str, Any]], out: Path) -> Path:
    """Writes the episode file of ``starts`` and their state files into ``out``; returns the episode file's path."""
    out = out.resolve()
    states = StateFiles(out / "states")
    episodes = [EpisodeSpec(ENV_CLASS, DATA_SOURCE, env_args(start, states)) for start in starts]
    states.write()

    episode_file = out / "episodes.json"
    episode_files.write_episodes(episode_file, episodes)
    return episode_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="the folder to write the episode file and the state files to")
    parser.add_argument("--data", type=Path, help=f"the folder of {DATASET}, when it is on this machine already")
    args = parser.parse_args()

    starts = read_starts(args.data or download())
    episode_file = write_episodes(starts, args.out)
    print(f"{len(starts)} episodes written to {episode_file}")


if __name__ == "__main__":
    main()
