"""An evaluation in parts (examples/pear_go/eval.sh): every launch is a part, <run>/part_*, and runs the episodes no
part before it has finished, so that an evaluation that was cut short goes on where it stopped.

    python -m pear.eval.parts remaining <run> <episode file> <file to write> [--rollouts N] [--episodes K] [--shard i/n]
    python -m pear.eval.parts summary <run> [--rollouts N]
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from pear.eval.summary import summarize
from pear.utils.episode_files import EpisodeSpec, read_episodes, write_episodes


class EvaluationParts:
    """The parts of the evaluation in ``run``, of ``rollout_n`` rollouts of each episode."""

    RECORDS = "part_*/val_dumps/eval_*.jsonl"  # what pear/eval/embodied.py writes in a part
    MAX_PRINTED_SOURCES = 12  # a benchmark with more of them has them in summary.json only

    def __init__(self, run: Path, rollout_n: int = 1) -> None:
        self.run = run
        self.rollout_n = rollout_n

    def finished(self) -> dict[str, list[dict[str, Any]]]:
        """The records of every finished episode, by its env args (key): its first whole group of rollouts. The texts
        of the prompts and answers are left out."""
        episodes: dict[str, list[dict[str, Any]]] = {}

        for path in sorted(self.run.glob(self.RECORDS)):
            groups = defaultdict(list)
            with path.open() as lines:
                for line in lines:
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:  # a line cut by the end of its launch
                        continue
                    del record["input"], record["output"]
                    groups[self.key(record["extra_fields"]["episode"]["env"]), record["uid"]].append(record)
            for (episode, _), records in groups.items():
                if len(records) == self.rollout_n:
                    episodes.setdefault(episode, records)

        return episodes

    def remaining(self, episodes: list[EpisodeSpec]) -> list[EpisodeSpec]:
        finished = self.finished()
        return [episode for episode in episodes if self.key(episode.env_args) not in finished]

    def summary(self) -> dict[str, Any]:
        """The summary over all parts, as each part's own: the success rate and the token costs."""
        return summarize(0, [record for records in self.finished().values() for record in records])

    def report(self, summary: dict[str, Any]) -> str:
        """The summary as a table."""
        header = f"{'':24}{'episodes':>10}{'success':>10}{'generated / episode':>22}{'context / turn':>17}"
        sources = summary["by_data_source"]
        rows = list(sources.items()) if 1 < len(sources) <= self.MAX_PRINTED_SOURCES else []

        return "\n".join([header, *(self.row(name, measures) for name, measures in [*rows, ("all", summary)])])

    @staticmethod
    def row(name: str, measures: dict[str, Any]) -> str:
        tokens = measures["tokens"]
        generated = f"{tokens['generated_per_episode'] / 1000:.1f}k"
        context = f"{(tokens['context_per_turn'] or 0) / 1000:.1f}k"

        return f"{name:24}{measures['episodes']:>10}{100 * measures['score']:>9.1f}%{generated:>22}{context:>17}"

    @staticmethod
    def key(env_args: dict[str, Any]) -> str:
        return json.dumps(env_args, sort_keys=True)


def spaced(episodes: list[EpisodeSpec], count: int | None) -> list[EpisodeSpec]:
    """``count`` of the episodes, evenly spaced over the file: every suite and task gets its share; None: all."""
    if count is None or count >= len(episodes):
        return episodes
    return [episodes[index * len(episodes) // count] for index in range(count)]


def shard(episodes: list[EpisodeSpec], part: str) -> list[EpisodeSpec]:
    """Part i of n of the episodes, "i/n" with i from 1: every n-th one."""
    index, count = (int(number) for number in part.split("/"))
    if not 1 <= index <= count:
        raise ValueError(f"--shard takes i/n with i from 1 to n: {part}")
    return episodes[index - 1 :: count]


def write_remaining(args: argparse.Namespace) -> None:
    """Writes the episodes left to run, if any, and prints how many."""
    episodes = shard(spaced(list(read_episodes(args.episode_file)), args.episodes), args.shard)
    left = EvaluationParts(args.run, args.rollouts).remaining(episodes)

    if left:
        write_episodes(args.out, left)
    print(len(left))


def write_summary(args: argparse.Namespace) -> None:
    """Prints the summary over the finished episodes and writes it to <run>/summary.json."""
    parts = EvaluationParts(args.run, args.rollouts)
    summary = parts.summary()

    if summary["episodes"] == 0:
        print("no episode has finished")
        return
    path = args.run / "summary.json"
    path.write_text(json.dumps(summary, indent=1) + "\n")
    print(parts.report(summary))
    print(f"details: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)

    remaining = commands.add_parser("remaining", help=write_remaining.__doc__)
    remaining.add_argument("run", type=Path)
    remaining.add_argument("episode_file", type=Path)
    remaining.add_argument("out", type=Path)
    remaining.add_argument("--episodes", type=int, help="only this many of the file's episodes, evenly spaced")
    remaining.add_argument("--shard", default="1/1", help="only part i of n of them, as i/n")
    remaining.set_defaults(command=write_remaining)

    summary = commands.add_parser("summary", help=write_summary.__doc__)
    summary.add_argument("run", type=Path)
    summary.set_defaults(command=write_summary)

    for command in (remaining, summary):
        command.add_argument("--rollouts", type=int, default=1, help="the rollouts of an episode")

    args = parser.parse_args()
    args.command(args)


if __name__ == "__main__":
    main()
