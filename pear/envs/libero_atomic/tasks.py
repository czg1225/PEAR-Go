"""The atomic tasks of LIBERO's 40 tasks, and how an attempt at one ends and is judged.

A LIBERO task is an ordered list of steps (``steps``):
  pick-place  an object to put somewhere, with its predicate. Two atomic tasks: a grasp (pick the object up) and a place
              (put the held object where the predicate wants it).
  unary       a predicate reached without a pick-place: open or close a drawer or door, turn on the stove, push the
              plate. One atomic task.

An attempt is one atomic task from one start: the model sees the start's frames, the arm's state and the task's
instruction (``instruction``), nothing before. It ends at the first that applies:
  - the env's goal holds (``attempt_goal``): success;
  - the type's gripper action (``ends_attempt``): a grasp's close, a place's release; the end is probed (settle, read
    the predicates, lift the hand) and judged (``judge``);
  - the turn cap, a parse failure, the response budget or the env's step budget: failure.

A step's ``final``: doing it completes the task's LIBERO goal. A final step is judged by LIBERO's own criterion (the
whole goal holds, gripped or not), as the episode would end there.

The texts read as the benchmark's instructions do (the scene's own left and right); ``mirror`` turns them as the env
turns its instruction for the frames, which are rotated 180 degrees.
"""

from __future__ import annotations

import re
from typing import Any

CAP = 10  # the model's turns in an attempt

LEFT_RIGHT = {"left": "right", "right": "left"}  # LiberoProEnv.MIRRORED_SIDE_BY_SIDE

SPATIAL_REF = {  # libero_spatial task -> the bowl's description in its instruction
    0: "between the plate and the ramekin", 1: "next to the ramekin", 2: "from table center", 3: "on the cookie box",
    4: "in the top drawer of the wooden cabinet", 5: "on the ramekin", 6: "next to the cookie box", 7: "on the stove",
    8: "next to the plate", 9: "on the wooden cabinet",
}  # fmt: skip
OBJECT_NAME = {  # libero_object task -> (object, its name in the instruction)
    0: ("alphabet_soup_1", "alphabet soup"), 1: ("cream_cheese_1", "cream cheese"),
    2: ("salad_dressing_1", "salad dressing"), 3: ("bbq_sauce_1", "bbq sauce"), 4: ("ketchup_1", "ketchup"),
    5: ("tomato_sauce_1", "tomato sauce"), 6: ("butter_1", "butter"), 7: ("milk_1", "milk"),
    8: ("chocolate_pudding_1", "chocolate pudding"), 9: ("orange_juice_1", "orange juice"),
}  # fmt: skip
BASKET = "basket_1_contain_region"
BOWL = "akita_black_bowl_1"


def pp(obj: str, pred: list[str], pick: str, place: str) -> dict:
    """A pick-place step."""
    return {"kind": "pickplace", "object": obj, "pred": pred, "pick": pick, "place": place}


def unary(pred: list[str], text: str, pre: bool = False) -> dict:
    """A unary step. pre: a precondition the instruction asks for but the goal (LIBERO's success) does not check
    (libero_goal/3's open drawer): an atomic task of its own, but undoing it later is no regression."""
    return {"kind": "unary", "pred": pred, "text": text, **({"pre": True} if pre else {})}


def basket(obj: str, name: str) -> dict:
    return pp(obj, ["in", obj, BASKET], f"pick up the {name}", f"place the {name} in the basket")


GOAL = {
    0: [unary(["open", "wooden_cabinet_1_middle_region"], "open the middle drawer of the cabinet")],
    1: [pp(BOWL, ["on", BOWL, "flat_stove_1_cook_region"], "pick up the bowl", "place the bowl on the stove")],
    2: [pp("wine_bottle_1", ["on", "wine_bottle_1", "wooden_cabinet_1_top_side"], "pick up the wine bottle",
           "place the wine bottle on top of the cabinet")],
    3: [unary(["open", "wooden_cabinet_1_top_region"], "open the top drawer of the cabinet", pre=True),
        pp(BOWL, ["in", BOWL, "wooden_cabinet_1_top_region"], "pick up the bowl",
           "place the bowl inside the top drawer of the cabinet")],
    4: [pp(BOWL, ["on", BOWL, "wooden_cabinet_1_top_side"], "pick up the bowl", "place the bowl on top of the cabinet")],
    5: [unary(["on", "plate_1", "main_table_stove_front_region"], "push the plate to the front of the stove")],
    6: [pp("cream_cheese_1", ["on", "cream_cheese_1", BOWL], "pick up the cream cheese",
           "place the cream cheese in the bowl")],
    7: [unary(["turnon", "flat_stove_1"], "turn on the stove")],
    8: [pp(BOWL, ["on", BOWL, "plate_1"], "pick up the bowl", "place the bowl on the plate")],
    9: [pp("wine_bottle_1", ["on", "wine_bottle_1", "wine_rack_1_top_region"], "pick up the wine bottle",
           "place the wine bottle on the rack")],
}  # fmt: skip
LONG = {
    0: [basket("alphabet_soup_1", "alphabet soup"), basket("tomato_sauce_1", "tomato sauce")],
    1: [basket("cream_cheese_1", "cream cheese box"), basket("butter_1", "butter")],
    2: [unary(["turnon", "flat_stove_1"], "turn on the stove"),
        pp("moka_pot_1", ["on", "moka_pot_1", "flat_stove_1_cook_region"], "pick up the moka pot",
           "place the moka pot on the stove")],
    3: [pp(BOWL, ["in", BOWL, "white_cabinet_1_bottom_region"], "pick up the black bowl",
           "place the black bowl in the bottom drawer of the cabinet"),
        unary(["close", "white_cabinet_1_bottom_region"], "close the bottom drawer of the cabinet")],
    4: [pp("porcelain_mug_1", ["on", "porcelain_mug_1", "plate_1"], "pick up the white mug",
           "place the white mug on the left plate"),
        pp("white_yellow_mug_1", ["on", "white_yellow_mug_1", "plate_2"], "pick up the yellow and white mug",
           "place the yellow and white mug on the right plate")],
    5: [pp("black_book_1", ["in", "black_book_1", "desk_caddy_1_back_contain_region"], "pick up the book",
           "place the book in the back compartment of the caddy")],
    6: [pp("porcelain_mug_1", ["on", "porcelain_mug_1", "plate_1"], "pick up the white mug",
           "place the white mug on the plate"),
        pp("chocolate_pudding_1", ["on", "chocolate_pudding_1", "living_room_table_plate_right_region"],
           "pick up the chocolate pudding", "place the chocolate pudding to the right of the plate")],
    7: [basket("alphabet_soup_1", "alphabet soup"), basket("cream_cheese_1", "cream cheese box")],
    # the two pots in either order: one grasp text, which the current frames resolve
    8: [pp("moka_pot_1", ["on", "moka_pot_1", "flat_stove_1_cook_region"], "pick up a moka pot that is not on the stove",
           "place the moka pot on the stove"),
        pp("moka_pot_2", ["on", "moka_pot_2", "flat_stove_1_cook_region"], "pick up a moka pot that is not on the stove",
           "place the moka pot on the stove"),
        unary(["turnon", "flat_stove_1"], "turn on the stove")],
    9: [pp("white_yellow_mug_1", ["in", "white_yellow_mug_1", "microwave_1_heating_region"],
           "pick up the yellow and white mug", "place the yellow and white mug in the microwave"),
        unary(["close", "microwave_1"], "close the microwave")],
}  # fmt: skip


def steps(suite: str, task_id: int) -> list[dict]:
    """The ordered steps of a LIBERO task."""
    if suite == "libero_spatial":
        return [pp(BOWL, ["on", BOWL, "plate_1"], f"pick up the black bowl {SPATIAL_REF[task_id]}",
                   "place the black bowl on the plate")]  # fmt: skip
    if suite == "libero_object":
        return [basket(*OBJECT_NAME[task_id])]
    if suite == "libero_goal":
        return GOAL[task_id]
    if suite == "libero_10":
        return LONG[task_id]
    raise ValueError(suite)


def mirror(text: str) -> str:
    """The text with left and right swapped, as the rotated frames show them."""
    return re.sub(r"\b(left|right)\b", lambda m: LEFT_RIGHT[m.group(1)], text)


def held_text(place: str) -> str:
    """A place's instruction with what the gripper holds: "place the X on Y" -> "The X is already in the gripper. Place
    it on Y"."""
    m = re.match(r"place the (.+?) (on|in|inside|to the) (.+)$", place)
    return f"The {m.group(1)} is already in the gripper. Place it {m.group(2)} {m.group(3)}"


def task_text(task: dict) -> str:
    """What the model is asked to do, unmirrored: a place's held text, the others' own text."""
    return held_text(task["text"]) if task["type"] == "place" else task["text"]


def instruction(task: dict) -> str:
    """The instruction the model reads, mirrored for the rotated frames."""
    return mirror(task_text(task))


def assign(task_steps: list[dict], holds: list[bool], carried: list[str]) -> dict | None:
    """The atomic task at a start: ``holds`` says which steps' predicates hold there, ``carried`` which goal objects
    rose with the probe's lift. A carried object's unfinished pick-place: place it; else the first unfinished step (a
    grasp, or a unary task). None if every step holds.
    final: doing this step completes the task's goal (every other step the goal checks already holds; a precondition,
    ``pre``, is not checked and is never final)."""
    open_steps = [(i, s) for i, (s, h) in enumerate(zip(task_steps, holds)) if not h]
    if not open_steps:
        return None

    def final(i: int) -> bool:
        return not task_steps[i].get("pre") and all(
            h for j, (s, h) in enumerate(zip(task_steps, holds)) if j != i and not s.get("pre")
        )

    for i, s in open_steps:
        if s["kind"] == "pickplace" and s["object"] in carried:
            return {"type": "place", "step": i, "text": s["place"], "goal": [s["pred"]], "object": s["object"],
                    "final": final(i)}  # fmt: skip
    i, s = open_steps[0]
    if s["kind"] == "pickplace":
        return {"type": "grasp", "step": i, "text": s["pick"], "goal": None, "object": s["object"], "final": False}
    return {"type": "unary", "step": i, "text": s["text"], "goal": [s["pred"]], "object": None, "final": final(i)}


def undone(task_steps: list[dict], start_holds: list[bool], end_holds: list[bool]) -> list[int]:
    """The steps that held at the start and no longer hold at the end; a precondition (``pre``) may be undone."""
    return [
        i for i, (s, a, b) in enumerate(zip(task_steps, start_holds, end_holds)) if a and not b and not s.get("pre")
    ]


def grasp_targets(task_steps: list[dict], start_holds: list[bool], task: dict) -> list[str]:
    """The objects a grasp's instruction asks for: its own step's, and those of the other unfinished pick-places with
    the same pick text (libero_10/8's two pots: "a moka pot that is not on the stove", either one)."""
    return [s["object"] for s, h in zip(task_steps, start_holds)
            if s["kind"] == "pickplace" and not h and s["pick"] == task["text"]]  # fmt: skip


def grasped(task_steps: list[dict], start_holds: list[bool], task: dict, end: dict) -> bool:
    """A grasp's success at its end probe: an object ``grasp_targets`` names rose with the lift (``lifted``, the named
    objects, or ``rose``, the unsatisfied goals' objects), and no step is undone. Not any goal object: in libero_10's
    two-object tasks the other one would pass for the instructed one."""
    up = set(end.get("lifted") or []) | set(end.get("rose") or [])
    target_rose = bool(up & set(grasp_targets(task_steps, start_holds, task)))
    return target_rose and not undone(task_steps, start_holds, end["holds"])


def released(task: dict) -> bool:
    """Whether the attempt is a middle place: it must let go, and only its probe judges it (the env never ends it with
    success)."""
    return task["type"] == "place" and not task["final"]


def attempt_goal(task: dict) -> list | None:
    """The predicates whose holding ends the attempt with success (AtomicEnv's goal): a final step, LIBERO's own (None);
    a middle place, none ([]: it ends at its release); a grasp, the task's own (None: only if the whole task completes);
    a middle unary, its step's predicate."""
    if task["final"]:
        return None
    if released(task):
        return []
    return task["goal"]


def closes(action: dict[str, Any]) -> bool:
    """Whether the action closes the gripper. The controller takes a width change's sign alone
    (pear/envs/libero_pro/controller.py): any negative change closes the gripper all the way, any positive one opens
    it all the way, and 0 (or -0.0) holds it."""
    return action["gripper"]["width"] < 0


def opens(action: dict[str, Any]) -> bool:
    """Whether the action opens the gripper (all the way, as closes() says)."""
    return action["gripper"]["width"] > 0


def ends_attempt(task: dict, action: dict[str, Any]) -> bool:
    """Whether the model's action ends the attempt: a grasp's close, a place's release (a tighter grip does not end a
    place, a wider one does not end a grasp); nothing the gripper does ends a unary task."""
    if task["type"] == "grasp":
        return closes(action)
    if task["type"] == "place":
        return opens(action)
    return False


def end_probe(task_steps: list[dict], start_holds: list[bool], task: dict) -> dict:
    """The end probe's request (AtomicEnv's probe action): every step's predicate; a middle place also lifts its object
    whatever its predicate says, a grasp the objects its instruction names."""
    probe: dict = {"probe": [s["pred"] for s in task_steps]}
    if released(task):
        probe["lift"] = [task["object"]]
    elif task["type"] == "grasp":
        probe["lift"] = grasp_targets(task_steps, start_holds, task)
    return probe


def judge(task_steps: list[dict], start_holds: list[bool], task: dict, end: dict, last_action: dict) -> bool:
    """An attempt's success at its end probe ``end`` (an attempt that ended at its gripper action or its cap).

    - grasp: an object its instruction names rose with the lift, and no step is undone (``grasped``);
    - final step: every LIBERO goal predicate holds after the settle;
    - middle place: it let go (its last action opened the gripper), its predicate holds after the settle, its object
      does not rise with the lift (a weak grip can leave it behind too, hence the open), and nothing is undone;
    - middle unary: its predicate holds after the settle.
    """
    if task["type"] == "grasp":
        return grasped(task_steps, start_holds, task, end)
    if task["final"]:
        return bool(end["preds"]) and all(end["preds"])
    if released(task):
        opened = opens(last_action)
        return (opened and bool(end["holds"][task["step"]]) and task["object"] not in end["lifted"]
                and not undone(task_steps, start_holds, end["holds"]))  # fmt: skip
    return bool(end["holds"][task["step"]])
