"""Episode files: {"env_class": <a family's env class>, "data_source": <env key>, "env": {<key>: [values] | "a-b", ...}
or a list of such products}. An episode is one combination of a product's values, the constructor kwargs of the env
class."""

import itertools
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EpisodeSpec:
    """One episode of an episode file."""

    env_class: str
    data_source: str  # the env key whose value groups the episodes
    env_args: dict[str, Any]


def read_episodes(path: str | Path) -> Iterator[EpisodeSpec]:
    """The episodes of an episode file, in its order."""
    with open(path) as f:
        episode_file = json.load(f)

    for product in episode_file["env"] if isinstance(episode_file["env"], list) else [episode_file["env"]]:
        values = [parse_range(v) if isinstance(v, str) else list(v) for v in product.values()]

        for combination in itertools.product(*values):
            env_args = dict(zip(product, combination, strict=True))
            yield EpisodeSpec(episode_file["env_class"], episode_file["data_source"], env_args)


def write_episodes(path: str | Path, episodes: list[EpisodeSpec]) -> None:
    """The episodes of one family, at least one, as an episode file."""
    [(env_class, data_source)] = {(episode.env_class, episode.data_source) for episode in episodes}
    products = [{key: [value] for key, value in episode.env_args.items()} for episode in episodes]

    with open(path, "w") as f:
        json.dump({"env_class": env_class, "data_source": data_source, "env": products}, f)


def parse_range(ranges: str) -> list[int]:
    """The integers of comma-separated numbers and inclusive ranges, as "0-3,7" gives 0, 1, 2, 3, 7."""
    numbers: list[int] = []

    for part in ranges.split(","):
        if "-" in part:
            first, last = part.split("-")
            numbers.extend(range(int(first), int(last) + 1))
        elif part.strip():
            numbers.append(int(part))

    return numbers
