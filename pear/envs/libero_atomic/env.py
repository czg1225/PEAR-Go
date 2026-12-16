"""The atomic-task family: LIBERO-PRO's scenes, each episode one attempt at an atomic task (tasks.py) from a start.

AtomicEnv is LiberoProEnv with three additions:
  goal   the predicates whose holding ends the episode with success: they replace the scene's goal after its reset, so
         that LIBERO's own check, reward and done follow them. None keeps the task's goal; [] has nothing end the
         episode with success.
  demo   {"npz": file, "t": step}: the episode starts from that step of a LIBERO demonstration (its flattened MuJoCo
         states) instead of the trial's initial state. ``"hold": False`` skips the hold steps after the state is set.
  probe  an action {"probe": [predicates], "lift": [names]?, "settle": n?}: the history replayed in a fresh scene, the
         scene settled, the predicates read, the hand lifted with the gripper held and the objects that rose with it.

AtomicTaskEnv, the family's env class for training, plays one attempt: from a start's state and task, it ends the
episode at the task's gripper action (judged by the end probe) or at the turn cap (a failure), and gives the reward of
the attempt as LIBERO gives the reward of an episode.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pear.envs.libero_atomic import tasks
from pear.envs.libero_pro.controller import MotionController
from pear.envs.libero_pro.env import LiberoProEnv
from pear.sim.schemas import EnvResult

SETTLE_STEPS = 10  # native steps that hold everything before the end probe reads the scene
LIFT_CM = 5.0  # the probe's lift of the hand, with the gripper held
RISE_CM = 2.0  # an object that rises this much with the lift was held
NEAR_CM = 10.0  # a goal object this close to the grip site and above where it started is carried


def restore_grip(scene, actions: np.ndarray, t: int) -> None:
    """Sets the Panda gripper's command, which the MuJoCo state does not hold, to where the demo's commands had brought
    it: the end of the sign of the last command before step ``t``."""
    sign = float(np.sign(actions[t - 1, -1])) if t > 0 else -1.0
    scene.env.robots[0].gripper.current_action = np.array([-1.0, 1.0]) * sign


def restore_arm(scene) -> None:
    """Brings the arm's OSC controller to the state that was set. It caches the tool pose and its goal, both still the
    reset pose's after set_init_state: the first native action would aim at the reset pose and pull the arm there for
    a control step, enough to shake a held object loose. The pose is re-read and the goal reset to it."""
    controller = scene.env.robots[0].controller
    controller.update(force=True)
    controller.reset_goal()


def goal_counter(dom, goals: list[list[str]], start_z: dict[str, float]):
    """Returns count(): (the goal predicates holding + 0.5 if an unsatisfied goal's object is carried, the predicates).
    Carried: at least 2 cm above where it started and within NEAR_CM of the grip site (robosuite's contact check misses
    bowls and mugs held by the rim). count.z(name) is an object's height in cm, count.objects(preds) the objects of the
    goals ``preds`` leaves unsatisfied."""
    site = dom.robots[0].gripper.important_sites["grip_site"]

    def z(name: str) -> float:
        return float(dom.sim.data.body_xpos[dom.obj_body_id[name]][2]) * 100.0

    def objects(preds: list[bool]) -> list[str]:
        return [g[1] for g, p in zip(goals, preds) if not p and len(g) == 3 and g[1] in dom.objects_dict]

    def count() -> tuple[float, list[bool]]:
        preds = [bool(dom._eval_predicate(g)) for g in goals]
        grip = np.asarray(dom.sim.data.get_site_xpos(site)) * 100.0
        carry = any(
            z(n) - start_z[n] >= 2.0
            and np.linalg.norm(np.asarray(dom.sim.data.body_xpos[dom.obj_body_id[n]]) * 100.0 - grip) <= NEAR_CM
            for n in objects(preds)
        )
        return sum(preds) + 0.5 * carry, preds

    count.z, count.objects = z, objects
    return count


class AtomicEnv(LiberoProEnv):
    """LiberoProEnv with a replaced goal, a demo's state as the start and the end probe (the module's docstring)."""

    def __init__(
        self,
        suite: str,
        perturbation: str,
        task_id: int,
        trial_id: int,
        goal: list | None = None,
        demo: dict | None = None,
    ) -> None:
        super().__init__(suite, perturbation, task_id, trial_id)
        self.goal, self.demo = goal, demo
        self.task_goals: list[list[str]] = []  # the task's own goal predicates, read at each scene's open
        self.start_z: dict[str, float] = {}  # every object's height at the start, cm

    def rollout(self, history, action):
        if isinstance(action, dict) and "probe" in action:
            return self._probe(history, action["probe"], action.get("lift", ()), action.get("settle"))
        return super().rollout(history, action)

    def _open_scene(self):
        observation = self._open_demo_scene() if self.demo else super()._open_scene()
        dom = self.scene.env
        self.task_goals = [list(g) for g in dom.parsed_problem["goal_state"]]
        self.start_z = {n: float(dom.sim.data.body_xpos[dom.obj_body_id[n]][2]) * 100.0 for n in dom.objects_dict}
        if self.goal is not None:
            dom.parsed_problem["goal_state"] = [list(g) for g in self.goal]
        if self.goal == []:  # LIBERO's step and reward ask _check_success, and all of an empty goal would hold
            dom._check_success = lambda: False
        return observation

    def _open_demo_scene(self):
        """A fresh scene in the demo's state: the state set, the gripper's command and the arm's controller restored,
        then the hold steps (the gripper's command 0 keeps its grip); the last one's observation, rendered."""
        self._close_scene()
        bddl_file = self._benchmark().get_task_bddl_file_path(self.task_id)
        self.scene = self._scene_cls(
            bddl_file_name=bddl_file, camera_heights=self.FRAME_SIZE, camera_widths=self.FRAME_SIZE, hard_reset=False
        )
        self.scene.seed(self.SEED)
        self.scene.reset()

        demo = np.load(self.demo["npz"])
        t = int(self.demo["t"])
        self.scene.set_init_state(demo["states"][t])
        restore_grip(self.scene, demo["actions"], t)
        restore_arm(self.scene)
        if not self.demo.get("hold", True):  # the demo's exact state, without the hold steps
            with self._no_render():
                return self.scene.env._get_observations(force_update=True)

        hold = np.zeros(self.ACTION_DIM)
        for _ in range(self.STABILIZATION_STEP_N - 1):
            self._step(hold)
        observation, _, _, _ = self.scene.step(hold)
        return observation

    def _probe(self, history, predicates: list, lift_names=(), settle: int | None = None) -> dict[str, Any]:
        """The scene after ``history``, settled: the task's goal count before and after the settle, the given
        predicates, and the objects that rose RISE_CM with a LIFT_CM lift of the hand: those of the unsatisfied goals
        (rose) and, with ``lift_names``, the named ones whatever their goals' state (lifted)."""
        try:
            observation = self._open_scene()
            dom = self.scene.env
            count = goal_counter(dom, self.task_goals, self.start_z)
            for native_action in np.asarray(history, dtype=np.float64).reshape(-1, self.ACTION_DIM):
                observation = self._step(native_action)
            before_settle, _ = count()
            with self._no_render():
                for _ in range(SETTLE_STEPS if settle is None else settle):
                    observation, _, _, _ = self.scene.step(np.zeros(self.ACTION_DIM))
            settled, preds = count()
            holds = [bool(dom._eval_predicate(list(p))) for p in predicates]

            heights = {n: count.z(n) for n in count.objects(preds)}
            named_heights = {n: count.z(n) for n in lift_names}
            lift = {
                "arm": {"x": 0.0, "y": 0.0, "z": LIFT_CM, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                "gripper": {"width": 0.0},
            }
            with self._no_render():
                MotionController(self.scene, observation, lift).move(100)
            rose = [n for n, z in heights.items() if count.z(n) - z >= RISE_CM]

            out = {"probe": sum(preds) + 0.5 * bool(rose), "count": before_settle, "settled": settled, "preds": preds,
                   "holds": holds, "rose": rose}  # fmt: skip
            if lift_names:
                out["lifted"] = [n for n, z in named_heights.items() if count.z(n) - z >= RISE_CM]
            return out
        finally:
            self._close_scene()


class CallLimit:
    """A simulator process's pipe that ends after ``calls`` requests, as the server closing it would: the process then
    exits and its server starts it again. A request sent to it meanwhile fails, and its stateless call is made again
    in another process."""

    def __init__(self, conn, calls: int) -> None:
        self.conn, self.calls_left = conn, calls

    def recv(self) -> Any:
        if self.calls_left == 0:
            raise EOFError
        self.calls_left -= 1
        return self.conn.recv()

    def send(self, message: Any) -> None:
        self.conn.send(message)


class AtomicTaskEnv(AtomicEnv):
    """The env class of the atomic-task family: one attempt at a start's atomic task.

    Its env args are a row of the LIBERO-Atomic dataset (pear/envs/libero_atomic/episodes.py): LIBERO's task and trial,
    the demo state it starts from (if any), its atomic task, which steps held at the start, and its kind and id (for the
    metrics and the logs). An attempt ends at the first of:
      - the env's done: its goal (tasks.attempt_goal) held, reward 1, or its step budget ran out, reward 0;
      - the task's gripper action (tasks.ends_attempt): the end probe, judged by tasks.judge, gives the reward;
      - the turn cap (tasks.CAP): reward 0.
    The agent loop ends it with reward 0 at a parse failure or at the response budget. The atomic tool
    (pear/envs/libero_atomic/tool.py) sends each action with its turn: {"action": action, "turn": n}.
    """

    # what the call log records of every result: how the attempt ended (None while it goes on) and its end probe
    LOG_KEYS = ("atomic_end", "atomic_probe")
    # the calls a simulator process serves before it is started anew (about an hour of a run): what its scenes leave
    # behind in its memory grows over a long run
    CALLS_PER_PROCESS = 500

    def __init__(
        self,
        suite: str,
        perturbation: str,
        task_id: int,
        trial_id: int,
        task: dict,
        start_holds: list[bool],
        kind: str,
        start: str,
        demo: dict | None = None,
    ) -> None:
        super().__init__(suite, perturbation, task_id, trial_id, goal=tasks.attempt_goal(task), demo=demo)
        self.task = task
        self.start_holds = list(start_holds)
        self.task_steps = tasks.steps(suite, int(task_id))

    @classmethod
    def run(cls, conn) -> None:
        super().run(CallLimit(conn, cls.CALLS_PER_PROCESS))

    @classmethod
    def task_name(cls, env_args: dict[str, Any]) -> str:
        return f"{env_args['task']['type']}/{env_args['suite']}/task_{env_args['task_id']}"

    @classmethod
    def metric_groups(cls, env_args: dict[str, Any]) -> tuple[str, ...]:
        return f"type/{env_args['task']['type']}", f"kind/{env_args['kind']}"

    @classmethod
    def task_path(cls, env_args: dict[str, Any]) -> tuple[str, ...]:
        # the LIBERO task it is a step of
        return env_args["suite"], f"{env_args['suite']}/task_{env_args['task_id']}"

    def _instruction(self) -> str:
        # LiberoProEnv.rollout mirrors it for the rotated frames: the result's instruction is tasks.instruction's
        return tasks.task_text(self.task)

    def rollout(self, history: list[list[float]], action: dict[str, Any] | None) -> EnvResult:
        """The start's observation (``action`` None), or the model's action of turn ``action["turn"]`` carried out
        after the replay of ``history``."""
        if action is None:
            return self._attempt_result(super().rollout(history, None), end=None)

        move, turn = action["action"], action["turn"]
        result = super().rollout(history, move)
        if result["done"]:  # the env's goal held (its reward), or its step budget ran out (none)
            return self._attempt_result(result, end="env")

        if tasks.ends_attempt(self.task, move):
            request = tasks.end_probe(self.task_steps, self.start_holds, self.task)
            probe = self._probe([*history, *result["actions"]], request["probe"], request.get("lift", ()))
            success = tasks.judge(self.task_steps, self.start_holds, self.task, probe, move)
            return self._attempt_result(result, end="gripper", success=success, probe=probe)

        if turn >= tasks.CAP:
            return self._attempt_result(result, end="cap", success=False)

        return self._attempt_result(result, end=None)

    @staticmethod
    def _attempt_result(
        result: EnvResult, end: str | None, success: bool | None = None, probe: dict | None = None
    ) -> EnvResult:
        """The result with how the attempt ended. An end the env did not make (the gripper's, the cap's) ends the
        episode here: no frames, and the reward of the attempt on its last native action."""
        result = {**result, "atomic_end": end, "atomic_probe": probe}
        if end in (None, "env"):
            return result

        rewards = [0.0] * len(result["actions"]) or [0.0]
        rewards[-1] = float(success)
        return {**result, "images": None, "rewards": rewards, "done": True}
