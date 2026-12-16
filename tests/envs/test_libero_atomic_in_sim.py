import os
import pickle

import pytest

from pear.envs.libero_atomic import tasks
from pear.envs.libero_atomic.env import AtomicTaskEnv
from pear.sim.schemas import ServerContext
from pear.utils.episode_files import read_episodes
from repository import REPO

# a simulator process as the atomic family's server starts it (AtomicTaskEnv.setup_env), from the variables of a run's
# nodes: LIBERO-PRO's environment
pytestmark = pytest.mark.skipif(
    not {"LIBERO_PYTHON", "LIBERO_MESA_DIR"} <= os.environ.keys(),
    reason="needs the LIBERO-PRO simulator environment (LIBERO_PYTHON, LIBERO_MESA_DIR)",
)
# the first of the family's trial starts, the grasp of a can
START = next(read_episodes(REPO / "pear/envs/libero_atomic/configs/trial_starts.json")).env_args
REQUEST = {"env_args": START, "history": [], "action": None}


class TwoCallsEnv(AtomicTaskEnv):
    CALLS_PER_PROCESS = 2


def started(env_class, tmp_path):
    [process], _ = env_class.setup_env(ServerContext({}, tmp_path, [], print))
    # this module, for the process to import TwoCallsEnv from
    process.variables["PYTHONPATH"] = f"{os.path.dirname(__file__)}{os.pathsep}{process.variables['PYTHONPATH']}"
    process.start()
    assert process.wait_ready(env_class.START_TIMEOUT_S), f"the process ended in its start; see {process.log_path}"
    return process


def test_a_start_s_observation_asks_for_its_task_in_two_frames(tmp_path):
    process = started(AtomicTaskEnv, tmp_path)
    result = pickle.loads(process.call(REQUEST, AtomicTaskEnv.ROLLOUT_TIMEOUT_S))
    process.close()

    assert "error" not in result, result.get("error")
    assert result["instruction"] == tasks.instruction(START["task"])
    assert [image.size for image in result["images"]] == [(AtomicTaskEnv.FRAME_SIZE, AtomicTaskEnv.FRAME_SIZE)] * 2
    assert result["atomic_end"] is None and not result["done"]


def test_a_process_exits_after_its_calls_and_starts_again(tmp_path):
    process = started(TwoCallsEnv, tmp_path)
    for _ in range(TwoCallsEnv.CALLS_PER_PROCESS):
        assert "error" not in pickle.loads(process.call(REQUEST, TwoCallsEnv.ROLLOUT_TIMEOUT_S))

    # it ended on its own, as at the close of a stateful episode: its server's daemon starts it again
    process.wait_or_kill(60)
    assert process.poll() == 0
    process.close()
    process.start()
    assert process.wait_ready(TwoCallsEnv.START_TIMEOUT_S)
    assert "error" not in pickle.loads(process.call(REQUEST, TwoCallsEnv.ROLLOUT_TIMEOUT_S))
    process.close()
