"""A run's best weights by its rollouts' pass rate (keep_best of pear/configs/training.yaml)."""

import json
import os
import shutil
from collections import defaultdict

import numpy as np

from pear.utils.logging_utils import get_logger

logger = get_logger(__name__, default_level="INFO")


class BestWeights:
    """The pass rate of the groups judged in the last ``window`` steps, balanced over the tasks of BaseEnv.task_path: a
    task's over its groups, a suite's (the path's first level) over its tasks, the run's over its suites. At each save,
    when that pass rate is the run's best, the weights of the checkpoint before it (the policy behind the newest of
    those groups) are hard-linked to <checkpoint dir>/best, which outlives the checkpoints' rotation: best/actor holds
    what scripts/export_checkpoint.sh reads (no optimizer), best/best.json the step and the pass rates. A resumed run
    reads its best so far from best.json and scores once it has seen a whole window."""

    def __init__(self, window: int) -> None:
        if window < 1:
            raise ValueError(f"keep_best.window must be 1 or more: {window}")
        self.window = window
        self.rates: dict[int, dict[tuple, list[float]]] = defaultdict(lambda: defaultdict(list))
        self.best: float | None = None  # read from best.json at the first save

    def observe(self, step: int, task_path: tuple[str, ...], rewards: list[float]) -> None:
        """Counts a group judged in ``step``: its task's path and its sessions' rewards."""
        self.rates[step][tuple(task_path)].append(float(np.mean(rewards)))

    def score(self, step: int) -> tuple[float, dict[str, float]] | None:
        """The pass rate of the window that ends at step and the suites', None before a whole window."""
        steps = range(step - self.window + 1, step + 1)
        if any(s not in self.rates for s in steps):
            return None
        tasks = defaultdict(list)
        for s in steps:
            for task_path, rates in self.rates[s].items():
                tasks[task_path].extend(rates)
        suites = defaultdict(list)
        for task_path, rates in tasks.items():
            suites[task_path[0]].append(np.mean(rates))
        by_suite = {suite: float(np.mean(rates)) for suite, rates in sorted(suites.items())}
        return float(np.mean(list(by_suite.values()))), by_suite

    def keep(self, step: int, checkpoint_dir: str) -> None:
        """After the save of step: the weights of step - 1's checkpoint as the best when its window's pass rate is."""
        for s in [s for s in self.rates if s <= step - self.window]:
            del self.rates[s]
        best_dir = os.path.join(checkpoint_dir, "best")
        if self.best is None:
            self.best = self._recorded_best(os.path.join(best_dir, "best.json"))
        scored = self.score(step)
        if scored is None or scored[0] <= self.best:
            return

        source = os.path.join(checkpoint_dir, f"global_step_{step - 1}", "actor")
        if not os.path.isdir(source):
            logger.warning("No checkpoint at %s: the best pass rate %.4f is not kept", source, scored[0])
            return
        # hard links: no copy, and the files stay once the rotation removes the checkpoint (a finished checkpoint's
        # files are never written again)
        partial = best_dir + ".partial"
        shutil.rmtree(partial, ignore_errors=True)
        shutil.copytree(
            source,
            os.path.join(partial, "actor"),
            copy_function=self._link,
            ignore=shutil.ignore_patterns("optim_*", "extra_state_*"),
        )
        record = {"step": step - 1, "rollout_steps": [step - self.window + 1, step], "pass_rate": scored[0]}
        with open(os.path.join(partial, "best.json"), "w") as f:
            json.dump({**record, "suites": scored[1]}, f, indent=1)
        shutil.rmtree(best_dir, ignore_errors=True)
        os.rename(partial, best_dir)
        self.best = scored[0]
        logger.info("Best weights: step %d, pass rate %.4f (%s) -> %s", step - 1, scored[0], scored[1], best_dir)

    @staticmethod
    def _recorded_best(path: str) -> float:
        """The pass rate an earlier run of this checkpoint directory recorded as its best, below any without one."""
        if not os.path.exists(path):
            return float("-inf")
        with open(path) as f:
            return float(json.load(f)["pass_rate"])

    @staticmethod
    def _link(source: str, target: str) -> None:
        """Hard-links a file, or copies it on a file system without hard links."""
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)
