# The launchers of examples/pear_go (train.sh, eval.sh) run to the launch of their recipe, with stand-ins for a machine's
# GPUs and for Ray: what each config and each benchmark launches, on one machine and on two, and what a launch refuses.
import contextlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from recipe_dry_run import RecipeDryRun, RecipeLaunch
from repository import REPO

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="the launchers call GNU readlink and setsid")
TRAIN = "examples/pear_go/train.sh"
EVAL = "examples/pear_go/eval.sh"
EXPORT = "examples/pear_go/export.sh"
CONFIG_DIR = REPO / "examples/pear_go/configs"
CONFIGS = sorted(path.stem for path in CONFIG_DIR.glob("*.sh"))
STAGES = ("stage1_atomic", "stage2_short_tasks", "stage3_all_tasks")
RUNTIME_ENV = "ray_kwargs.ray_init.runtime_env.env_vars"
ROLLOUT = "actor_rollout_ref.rollout"
# what the three stages train with, by the config's keys: the paper's settings, but for the steps
STAGE_SETTINGS = {
    "stage1_atomic": {
        "trainer.total_training_steps": 200,
        "thinking_allowance": {"scale": 8000, "first_turn": 3500, "later_turns": 1000, "think_end": "</think>"},
        "data.max_response_length": 32000,
        "keep_best.enable": False,
    },
    "stage2_short_tasks": {
        "trainer.total_training_steps": 200,
        "thinking_allowance": {"scale": 16000, "first_turn": 3500, "later_turns": 1000, "think_end": "</think>"},
        "data.max_response_length": 48000,
        "keep_best.enable": False,
    },
    "stage3_all_tasks": {
        "trainer.total_training_steps": 200,
        "thinking_allowance": {"scale": 16000, "first_turn": 3500, "later_turns": 1000, "think_end": "</think>"},
        "data.max_response_length": 64000,
        "keep_best.enable": True,
    },
}
# a whole batch per update on every layout: 128 groups of 8 episodes
COMMON_SETTINGS = {
    "data.train_batch_size": 128,
    "actor_rollout_ref.actor.ppo_mini_batch_size": 128,
    f"{ROLLOUT}.n": 8,
    f"{ROLLOUT}.tensor_model_parallel_size": 2,
    "trainer.nnodes": 1,
    "trainer.n_gpus_per_node": 4,
    "actor_rollout_ref.actor.ppo_max_token_len_per_gpu": 33024,
}
# what the layouts of one stage may differ in: the replicas and what follows from their number, where the run's episodes
# are held, and how the machines' memory is shared between generation and training
LAYOUT_KEYS = {
    f"{ROLLOUT}.nnodes",
    f"{ROLLOUT}.agent.num_workers",
    "trainer.v1.sampler.max_inflight_sessions",
    "trainer.v1.sampler.refill_during_update",
    "actor_update_chunks",
    "agent_loop_node_resource",
    "transfer_queue.backend.SimpleStorage.required_node_resource",
}


def value(config: dict, key: str):
    """The value at a dotted key."""
    for part in key.split("."):
        config = config[part]

    return config


def leaves(config, prefix: str = "") -> dict[str, object]:
    """The config's leaves by their dotted keys."""
    if not isinstance(config, dict) or not config:
        return {prefix: config}

    return {
        leaf: item
        for key, child in config.items()
        for leaf, item in leaves(child, f"{prefix}.{key}" if prefix else str(key)).items()
    }


@dataclass
class Machine:
    """A machine with B200s on which the launchers run: a dry run's sandbox with stand-ins for nvidia-smi and for Ray,
    whose cluster is up from its start until it is killed (or, joined, until it ends)."""

    sandbox: Path
    gpu_n: int = 8
    cluster: dict[str, int] = field(default_factory=lambda: {"GPU": 16, "robolab": 8})  # what `ray status` says

    NVIDIA_SMI = """#!/bin/bash
for ((gpu = 0; gpu < GPU_N; gpu++)); do
  case "$*" in
    -L) echo "GPU $gpu: NVIDIA B200 (UUID: GPU-$gpu)" ;;
    *memory.total*) echo "$STAND_IN_MEMORY_MIB" ;;
  esac
done
"""
    # a head stays until it is killed; a machine that joins one sees it end
    RAY = """#!/bin/bash
case "$1" in
  status)
    [ -e "$RAY_STAND_IN_DIR/up" ] || exit 1
    cat "$RAY_STAND_IN_DIR/status"
    ;;
  start)
    printf '%s\\n' "$@" "LIBERO_SERVERS_PER_NODE=$LIBERO_SERVERS_PER_NODE" > "$RAY_STAND_IN_DIR/start"
    echo $$ > "$RAY_STAND_IN_DIR/pid"
    case "$*" in
      *--address=*) rm "$RAY_STAND_IN_DIR/up" ;;
      *) touch "$RAY_STAND_IN_DIR/up" && exec sleep 600 ;;
    esac
    ;;
esac
"""

    def __post_init__(self) -> None:
        self.dry_run = RecipeDryRun(REPO, self.sandbox)
        self.ray_dir = self.dry_run.sandbox / "ray"
        self.ray_dir.mkdir()
        lines = [f" 0.0/{amount}.0 {name}" for name, amount in self.cluster.items()]
        (self.ray_dir / "status").write_text("Resources\n" + "\n".join(lines) + "\n")
        for path, text in (
            (self.dry_run.stand_ins / "nvidia-smi", self.NVIDIA_SMI),
            (self.dry_run.verl_env / "bin" / "ray", self.RAY),
        ):
            path.write_text(text)
            path.chmod(0o755)
        envs = self.dry_run.work_dir / "envs"
        for name in ("verl", "mesa", "libero", "libero_pro", "libero_plus", "robolab"):
            (envs / name).mkdir(parents=True)
        # what the stages start from and what an evaluation reads
        for name in ("Qwen3.8-27B", "pear_go_stage1", "pear_go_stage2", "PEAR-Go"):
            model = self.dry_run.work_dir / "models" / name
            model.mkdir(parents=True)
            (model / "config.json").write_text("{}")
        episodes = self.dry_run.work_dir / "datasets" / "libero_atomic" / "episodes.json"
        episodes.parent.mkdir(parents=True)
        episodes.write_text((REPO / "pear/envs/libero_atomic/configs/trial_starts.json").read_text())

    @property
    def variables(self) -> dict[str, str | None]:
        """The machine's variables, without those a user of the launchers does not give."""
        not_given = ("MODEL", "RUN", "GPU", "EVAL_STEP", "TRAINER_NNODES", "ROLLOUT_NNODES", "SIM_NNODES")
        return {
            **dict.fromkeys(not_given),
            "GPU_N": str(self.gpu_n),
            "STAND_IN_MEMORY_MIB": "183359",
            "RAY_STAND_IN_DIR": str(self.ray_dir),
            "NODE_IP": "192.0.2.1",  # a documentation address
            "USER": "someone",
        }

    @contextlib.contextmanager
    def local_dir(self) -> Iterator[str]:
        """The machine's own disk by a path short enough for Ray's sockets."""
        self.dry_run.local_dir.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="pg", dir="/tmp") as directory:
            link = Path(directory) / "l"
            link.symlink_to(self.dry_run.local_dir)
            yield str(link)

    def launch(self, script: str, *arguments: str, **variables: str) -> RecipeLaunch:
        """What a launcher launched on this machine, once Ray stopped with it."""
        with self.local_dir() as local_dir:
            given = {**self.variables, "LOCAL_DIR": local_dir, **variables}
            launch = self.dry_run.run(script, "b200", given, arguments)
            self.until_ray_stopped()

        return launch

    def call(self, script: str, *arguments: str, **variables: str) -> subprocess.CompletedProcess:
        """A launcher's call that launches nothing."""
        path = f"{self.dry_run.stand_ins}{os.pathsep}{RecipeDryRun.SYSTEM_PATH}"
        with self.local_dir() as local_dir:
            given = {
                **self.variables,
                "WORK_DIR": str(self.dry_run.work_dir),
                "VERL_ENV": str(self.dry_run.verl_env),
                "LOCAL_DIR": local_dir,
                "PEAR_DRY_RUN_PYTHON": sys.executable,
                **variables,
            }
            return subprocess.run(
                ["bash", str(self.dry_run.tree / script), *arguments],
                env={"PATH": path, **{name: text for name, text in given.items() if text is not None}},
                capture_output=True,
                text=True,
                timeout=RecipeDryRun.TIMEOUT_S,
            )

    def ray_start(self) -> tuple[dict[str, float], list[str]]:
        """The resources this machine's Ray was started with, and all its arguments."""
        arguments = (self.ray_dir / "start").read_text().splitlines()
        [resources] = [argument for argument in arguments if argument.startswith("--resources=")]

        return json.loads(resources.removeprefix("--resources=")), arguments

    def until_ray_stopped(self) -> None:
        """Waits for the end of the Ray the launcher started."""
        pid = int((self.ray_dir / "pid").read_text())
        for _ in range(100):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.1)
        os.kill(pid, signal.SIGKILL)
        raise AssertionError("the launcher left its Ray running")


@pytest.fixture(scope="module")
def launches(tmp_path_factory) -> dict[str, tuple[RecipeLaunch, Machine]]:
    """The launch of every config, each on a machine of its own."""
    launches = {}
    for config in CONFIGS:
        machine = Machine(tmp_path_factory.mktemp(config))
        launches[config] = (machine.launch(TRAIN, config), machine)

    return launches


def test_every_stage_has_a_config_for_one_machine_and_for_two():
    assert CONFIGS == sorted(f"{stage}_{gpus}gpu" for stage in STAGES for gpus in (8, 16))


@pytest.mark.parametrize("config", CONFIGS)
def test_a_config_launches_the_settings_of_its_stage(launches, config):
    launch, _ = launches[config]
    stage = config.rpartition("_")[0]

    assert launch.module == "pear.trainer.main"
    for key, expected in {**COMMON_SETTINGS, **STAGE_SETTINGS[stage]}.items():
        assert value(launch.composed_config, key) == expected, key


@pytest.mark.parametrize("stage", STAGES)
def test_the_two_layouts_of_a_stage_train_the_same(launches, stage):
    one, two = (launches[f"{stage}_{gpus}gpu"] for gpus in (8, 16))
    # the same run on both, but for the sandboxes' paths
    one, two = (
        {key: machine.dry_run.sanitized(str(item)) for key, item in leaves(launch.composed_config).items()}
        for launch, machine in (one, two)
    )
    differing = {key for key in one.keys() | two.keys() if one.get(key) != two.get(key)}

    assert differing <= LAYOUT_KEYS | {f"{RUNTIME_ENV}.WANDB_RUN_ID"}


@pytest.mark.parametrize(("stage", "replica_sessions"), [("stage1_atomic", 128), ("stage3_all_tasks", 64)])
def test_one_machine_has_two_replicas_beside_the_actor_and_two_machines_six(launches, stage, replica_sessions):
    one, two = (launches[f"{stage}_{gpus}gpu"][0].composed_config for gpus in (8, 16))

    for config, replica_n in ((one, 2), (two, 6)):
        gpu_n = value(config, f"{ROLLOUT}.nnodes") * value(config, f"{ROLLOUT}.n_gpus_per_node")
        assert gpu_n == 2 * replica_n
        assert value(config, "trainer.v1.sampler.max_inflight_sessions") == replica_n * replica_sessions


def test_each_stage_starts_from_the_weights_the_one_before_it_exports():
    values = {}
    for stage in STAGES:
        text = (CONFIG_DIR / f"{stage}_16gpu.sh").read_text()
        values[stage] = {
            name: re.search(rf"(?m)^{name}=\$\{{{name}:-(.+)\}}$", text)[1] for name in ("MODEL", "EXPORT")
        }

    assert values["stage2_short_tasks"]["MODEL"] == values["stage1_atomic"]["EXPORT"]
    assert values["stage3_all_tasks"]["MODEL"] == values["stage2_short_tasks"]["EXPORT"]


def test_on_one_machine_ray_has_both_roles_and_the_simulators_and_listens_to_itself(launches):
    launch, machine = launches["stage2_short_tasks_8gpu"]
    resources, arguments = machine.ray_start()

    assert resources == {"trainer": 8, "rollout": 8, "libero": 48}
    assert "--head" in arguments
    assert launch.environment["RAY_ADDRESS"].startswith("127.0.0.1:")


def test_the_first_of_two_machines_waits_for_the_second_at_its_address(launches):
    launch, machine = launches["stage2_short_tasks_16gpu"]
    resources, arguments = machine.ray_start()

    assert resources == {"trainer": 8, "rollout": 8, "libero": 52}
    assert "--head" in arguments and "--node-ip-address=192.0.2.1" in arguments
    assert launch.environment["RAY_ADDRESS"] == "192.0.2.1:6379"
    # the run's episodes are held by the second machine
    config = launch.composed_config
    assert value(config, "agent_loop_node_resource") == "bulk_memory"
    assert value(config, "transfer_queue.backend.SimpleStorage.required_node_resource") == "bulk_memory"


def test_the_second_machine_joins_the_first_and_ends_with_its_run(tmp_path):
    machine = Machine(tmp_path)
    (machine.ray_dir / "up").touch()  # the first machine's Ray

    process = machine.call(TRAIN, "stage2_short_tasks_16gpu", "--join", "192.0.2.9")

    resources, arguments = machine.ray_start()
    assert process.returncode == 0, process.stderr
    assert "--address=192.0.2.9:6379" in arguments
    assert resources == {"rollout": 8, "libero": 52, "bulk_memory": 1}
    assert "has ended" in process.stdout


def test_a_setting_given_as_a_variable_and_a_hydra_override_win_over_the_config(tmp_path):
    launch = Machine(tmp_path).launch(
        TRAIN, "stage1_atomic_8gpu", "actor_rollout_ref.actor.optim.lr=5e-7", STEPS="7", TAR_SCALE="4000"
    )

    assert value(launch.composed_config, "trainer.total_training_steps") == 7
    assert value(launch.composed_config, "thinking_allowance.scale") == 4000
    assert value(launch.composed_config, "actor_rollout_ref.actor.optim.lr") == 5e-7


def test_a_smoke_run_is_two_small_steps_of_the_stage_in_a_run_of_its_own(tmp_path):
    machine = Machine(tmp_path)

    launch = machine.launch(TRAIN, "stage1_atomic_8gpu", "--smoke")

    config = launch.composed_config
    assert value(config, "trainer.total_training_steps") == 2
    assert value(config, "data.train_batch_size") == 4
    assert value(config, "thinking_allowance.scale") == 8000
    assert value(config, "run_dir") == str(machine.dry_run.work_dir / "runs" / "smoke_stage1_atomic_8gpu")


def test_a_check_launches_nothing(tmp_path):
    machine = Machine(tmp_path)

    process = machine.call(TRAIN, "stage1_atomic_8gpu", "--check")

    assert process.returncode == 0, process.stderr
    assert "is ready" in process.stdout
    assert not (machine.ray_dir / "start").exists()


@pytest.mark.parametrize(
    ("arguments", "variables", "message"),
    [
        ((), {}, "stage1_atomic_8gpu"),
        (("stage9",), {}, "no config stage9"),
        (("stage1_atomic_8gpu", "--fast"), {}, "unknown option --fast"),
        (("stage1_atomic_8gpu", "--join", "192.0.2.9"), {}, "--join is for a 16gpu config"),
        (("stage1_atomic_8gpu",), {"GPU_N": "4"}, "has 4 GPUs, the launch needs 8"),
        (("stage1_atomic_8gpu",), {"STAND_IN_MEMORY_MIB": "81559"}, "for B200s of 180 GB"),
        (("stage1_atomic_8gpu",), {"MODEL": "/nowhere"}, "/nowhere/config.json is missing: the weights this stage"),
        (("stage1_atomic_8gpu",), {"EPISODES": "/nowhere.json"}, "scripts/install.sh libero_atomic"),
        (("stage1_atomic_8gpu",), {"WORK_DIR": ""}, "set WORK_DIR"),
        (("stage1_atomic_8gpu",), {"LOCAL_DIR": f"/tmp/{'long' * 8}"}, "too long for the paths of Ray's sockets"),
    ],
)
def test_a_launch_that_cannot_work_ends_before_ray_starts_and_says_why(tmp_path, arguments, variables, message):
    machine = Machine(tmp_path)

    process = machine.call(TRAIN, *arguments, **variables)

    assert process.returncode == 1
    assert message in process.stderr
    assert not (machine.ray_dir / "start").exists()


# ---- the evaluations ----


@pytest.mark.parametrize(
    ("benchmark", "episode_n", "rollout_n", "session_n"),
    [("libero", 2000, 1, 88), ("libero_pro", 8000, 1, 88), ("libero_plus", 10030, 1, 88), ("robolab", 120, 10, 64)],
)
def test_an_evaluation_serves_the_model_on_every_gpu_and_plays_every_episode(
    tmp_path, benchmark, episode_n, rollout_n, session_n
):
    machine = Machine(tmp_path)
    model = machine.dry_run.work_dir / "models" / "PEAR-Go"

    launch = machine.launch(EVAL, benchmark, str(model))

    config = launch.composed_config
    assert launch.module == "pear.eval.embodied"
    assert value(config, "actor_rollout_ref.model.path") == str(model)
    assert value(config, f"{ROLLOUT}.nnodes") * value(config, f"{ROLLOUT}.n_gpus_per_node") == 8
    assert value(config, "trainer.v1.sampler.max_inflight_sessions") == session_n
    assert value(config, f"{ROLLOUT}.n") == rollout_n
    assert "PEAR_CONTEXT_POLICY" not in value(config, RUNTIME_ENV)
    [episodes] = value(config, "data.train_files")
    assert len(json.loads(Path(episodes).read_text())["env"]) == episode_n


def test_acd_reaches_the_agent_loop_s_workers_and_has_a_run_of_its_own(tmp_path):
    machine = Machine(tmp_path)

    launch = machine.launch(EVAL, "libero", str(machine.dry_run.work_dir / "models" / "PEAR-Go"), "--acd")

    assert value(launch.composed_config, RUNTIME_ENV)["PEAR_CONTEXT_POLICY"] == "acd"
    assert "/runs/eval_libero_PEAR-Go_acd/part_" in value(launch.composed_config, "run_dir")


def finished_episode(env_args: dict, score: float = 1.0) -> str:
    """A finished episode's record, as pear/eval/embodied.py writes it."""
    record = {
        "uid": "u",
        "data_source": env_args["suite"],
        "score": score,
        "extra_fields": {"episode": {"env": env_args}},
        "tokens": {"prompt": 10, "generated": [20, 30], "context": [10, 40]},
        "input": "",
        "output": "",
    }
    return json.dumps(record) + "\n"


def test_an_evaluation_goes_on_with_the_episodes_that_are_left_and_ends_with_the_summary(tmp_path):
    machine = Machine(tmp_path)
    model = str(machine.dry_run.work_dir / "models" / "PEAR-Go")
    run = tmp_path / "evaluation"
    episodes = [{"suite": "libero_goal", "task_id": 3, "trial_id": trial} for trial in range(3)]
    episode_file = tmp_path / "episodes.json"
    product = {"suite": ["libero_goal"], "task_id": [3], "trial_id": "0-2"}
    episode_file.write_text(
        json.dumps({"env_class": "pear.envs.libero.env.LiberoEnv", "data_source": "suite", "env": product})
    )
    records = run / "part_1" / "val_dumps" / "eval_0.jsonl"
    records.parent.mkdir(parents=True)
    # the launch before was killed as it wrote its second record
    records.write_text(finished_episode(episodes[0]) + finished_episode(episodes[1])[:40])

    launch = machine.launch(EVAL, "libero", model, "--run", str(run), EPISODES=str(episode_file))

    [left] = value(launch.composed_config, "data.train_files")
    assert json.loads(Path(left).read_text())["env"] == [{k: [v] for k, v in e.items()} for e in episodes[1:]]

    records.write_text("".join(finished_episode(e, score) for e, score in zip(episodes, (1.0, 1.0, 0.0), strict=True)))
    process = machine.call(EVAL, "libero", model, "--run", str(run), EPISODES=str(episode_file))

    assert process.returncode == 0, process.stderr
    summary = json.loads((run / "summary.json").read_text())
    assert (summary["episodes"], summary["score"]) == (3, pytest.approx(2 / 3))
    assert summary["tokens"]["generated_per_episode"] == 50 and summary["tokens"]["context_per_turn"] == 25
    assert "66.7%" in process.stdout


def test_a_run_directory_holds_one_evaluation(tmp_path):
    machine = Machine(tmp_path)
    models = machine.dry_run.work_dir / "models"
    run = tmp_path / "evaluation"
    machine.launch(EVAL, "libero", str(models / "PEAR-Go"), "--run", str(run), "--episodes", "40")

    process = machine.call(EVAL, "libero", str(models / "PEAR-Go"), "--run", str(run), "--acd")

    assert process.returncode == 1
    assert "holds another evaluation" in process.stderr


# ---- the export ----


def test_an_export_takes_the_best_weights_a_run_kept_else_its_latest_checkpoint(tmp_path):
    machine = Machine(tmp_path)
    work_dir = machine.dry_run.work_dir
    checkpoints = work_dir / "runs" / "stage2_short_tasks" / "ckpt"
    (checkpoints / "global_step_12" / "actor").mkdir(parents=True)
    (checkpoints / "latest_checkpointed_iteration.txt").write_text("12")
    hydra = checkpoints.parent / "hydra" / "20260101T000000Z" / ".hydra"
    hydra.mkdir(parents=True)
    (hydra / "config.yaml").write_text("{}")
    # the merger's stand-in writes the directory it is given
    python = machine.dry_run.verl_env / "bin" / "python"
    python.write_text('#!/bin/bash\nmkdir -p "${*: -1}"\necho "$*" > "${*: -1}/arguments"\n')

    latest = work_dir / "models" / "pear_go_stage2_latest"
    assert machine.call(EXPORT, "stage2_short_tasks_16gpu", EXPORT=str(latest)).returncode == 0
    model = work_dir / "models" / "pear_go_stage2_best"
    (checkpoints / "best" / "actor").mkdir(parents=True)
    (checkpoints / "best" / "best.json").write_text('{"step": 9}')
    process = machine.call(EXPORT, "stage2_short_tasks_16gpu", EXPORT=str(model))

    assert process.returncode == 0, process.stderr
    assert f"--local_dir {checkpoints}/best/actor" in (model / "arguments").read_text()
    assert f"--local_dir {checkpoints}/global_step_12/actor" in (latest / "arguments").read_text()
