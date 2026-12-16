from __future__ import annotations

import json

import datasets

from pear.utils.episode_files import read_episodes
from verl.utils.dataset.rl_dataset import RLHFDataset


# data.train_files/val_files are episode files (pear/utils/episode_files.py): the tool config's entry with a file's
# env_class plays its episodes
class EpisodeDataset(RLHFDataset):
    """verl's dataset over the episodes of its episode files (one family's or several): one row per episode, no prompt,
    no files."""

    def _read_files_and_tokenize(self) -> None:
        if self.max_samples != -1:
            raise ValueError("data.*_max_samples is not supported: size the episode file instead")

        rows = []

        for episode_file_path in self.data_files:
            for episode in read_episodes(episode_file_path):
                rows.append(
                    {
                        "data_source": str(episode.env_args[episode.data_source]),
                        "prompt": [],  # the loop builds the conversation from the simulator's first answer
                        "reward_model": {"style": "rule", "ground_truth": ""},
                        # the row's tool, by verl's per-row tool_selection (EnvironmentTool is named by its env
                        # class), and the env args each run's Episode starts from, as JSON: one struct column would
                        # give a row the other families' keys (None)
                        "extra_info": {
                            "index": len(rows),
                            "tool_selection": [episode.env_class],
                            "env": json.dumps(episode.env_args),
                        },
                    }
                )

        self.dataframe = datasets.Dataset.from_list(rows)
        print(f"dataset len: {len(self.dataframe)} episodes from {self.data_files}")
