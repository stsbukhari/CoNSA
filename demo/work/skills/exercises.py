"""A9: structured tabletop exercises run as CoNSA skills, against plain scripts.

Five exercises (kr/consa_skills.json), hand-written for CoNSA and not learned:
  1 sort_by_category   2 sort_by_colour   3 match_to_sample   4 finished_box   5 follow_order
Arms (same perception, same grasp planner, same motions, same target for each item):
  consa            CoNSA mind: rules + Monitor step tests (grasp and place) + re-locate and one retry
  script           fixed script, no checks
  script_blind     script that reads the gripper after a grasp and retries once at the same pose
  script_relocate  script that reads the gripper after a grasp, locates the item again and retries once
  consa_nomonitor  CoNSA without the Monitor codelet (rules only)
  consa_norules    CoNSA without the rule codelet (Monitor only)
The robot asks no questions: an item the rules judge out of reach is refused and logged.
Disturbance: in half the scenes (by seed) the first item is pushed 3 cm between locate and grasp,
the same push for every arm. One scene in five (exercises 1, 4, 5) has one item out of reach.
Lighting changes per scene (sim/tasks.py). Every step logs the sensed test and the simulator's
true state, so Monitor-vs-truth disagreement can be counted for every arm.

Writes demo/out/A9_exercises.csv (one row per exercise run) and demo/out/A9_steps.csv (one row per step).
Success measures (fixed before the full run): `complete` = every reachable item in its target and
nothing in a wrong place; the out-of-reach item is scored separately (far_refused,
far_grasp_attempts, far_in_target). Pushed (odd seeds) and unpushed scenes are reported apart.
  python exercises.py --quick          # 2 scenes per exercise (seeds 3 and 4), UR5 only
  python exercises.py                  # 20 scenes, UR5 + Baxter all exercises, myBuddy exercise 4
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sim"))
sys.path.insert(0, HERE)
import tasks as T          # noqa: E402  (imports _gl before mujoco)
import scene_ycb as Y      # noqa: E402
from consa.core.entities import ConsaCodelet, CycleMind   # noqa: E402  (the toolkit core)

SKILLS = json.load(open(os.path.join(HERE, "kr", "consa_skills.json")))
EXERCISES = [s["name"] for s in SKILLS["skills"]]
ARMS = ["consa", "script", "script_blind", "script_relocate", "consa_nomonitor", "consa_norules"]
CFG = {   # rules, check_grasp, check_place, retry
    "consa":           (True, True, True, "relocate"),
    "script":          (False, False, False, "none"),
    "script_blind":    (False, True, False, "blind"),
    "script_relocate": (False, True, False, "relocate"),
    "consa_nomonitor": (True, False, False, "none"),
    "consa_norules":   (False, True, True, "relocate"),
}
# The A9 experiment protocol: which objects form each exercise and the colour rule were fixed before any
# run and must stay as they are, so these results can be repeated (they match the experiment code).
FOOD = ["strawberry", "lemon", "peach", "plum"]
NOTFOOD = ["racquetball", "golf ball", "marker", "cup"]
WARM = ["strawberry", "lemon", "peach", "plum", "cup"]       # texture mean hue/sat, fixed beforehand
OTHER = ["golf ball", "marker", "racquetball"]          # dice left out: often under 15 camera pixels on UR5/Baxter (G2)
SMALL = ["strawberry", "golf ball", "marker", "plum"]       # two fit side by side in myBuddy's 10 cm bin
PUSH_M = 0.03


def colour_group(seen):
    """Colour group from the camera (rule fixed before any run): warm = red to yellow and saturated."""
    h, s = seen["hue"], seen["sat"]
    return "bin_warm" if s >= 0.30 and (h < 75 or h >= 300) else "bin_other"


# ------------------------------------------------------------------------------ scenes
def build(ex, robot, seed):
    """Scene and plan: list of dicts(name, label, target) in execution order (or None for 'leave')."""
    rng = np.random.default_rng(seed * 101 + EXERCISES.index(ex))
    item_fa = [0.15, 0.38, 0.62, 0.85]
    far = robot != "mybuddy" and seed % 5 == 4 and ex in ("sort_by_category", "finished_box", "follow_order")
    bins, slots, items, plan = [], [], [], []
    if ex == "sort_by_category":
        labs = list(rng.choice(FOOD, 2, replace=False)) + list(rng.choice(NOTFOOD, 2, replace=False))
        rng.shuffle(labs)
        bins = [("bin_food", T.spot(robot, 0.25, 0.78)), ("bin_other", T.spot(robot, 0.75, 0.78))]
        items = [(l, T.spot(robot, fa, 0.2)) for l, fa in zip(labs, item_fa)]
        plan = [dict(label=l, target="bin_food" if l in FOOD else "bin_other") for l in labs]
    elif ex == "sort_by_colour":
        labs = list(rng.choice(WARM, 2, replace=False)) + list(rng.choice(OTHER, 2, replace=False))
        rng.shuffle(labs)
        bins = [("bin_warm", T.spot(robot, 0.25, 0.78)), ("bin_other", T.spot(robot, 0.75, 0.78))]
        items = [(l, T.spot(robot, fa, 0.2)) for l, fa in zip(labs, item_fa)]
        plan = [dict(label=l, target="colour", truth="bin_warm" if l in WARM else "bin_other") for l in labs]
    elif ex == "match_to_sample":
        pool = list(rng.choice(FOOD + NOTFOOD, 3, replace=False))
        samples, odd = pool[:2], pool[2]
        slots = [("mat_0", T.spot(robot, 0.3, 0.62)), ("mat_1", T.spot(robot, 0.7, 0.62))]
        cand = samples + [odd]
        rng.shuffle(cand)
        items = [(samples[0], T.spot(robot, 0.3, 0.95)), (samples[1], T.spot(robot, 0.7, 0.95))]
        items += [(l, T.spot(robot, fa, 0.25)) for l, fa in zip(cand, [0.2, 0.5, 0.8])]
        plan = [dict(label=l, target=f"mat_{samples.index(l)}" if l in samples else None) for l in cand]
        plan = [dict(p, idx=2 + k) for k, p in enumerate(plan)]
    elif ex == "finished_box":
        n = 2 if robot == "mybuddy" else 3
        labs = list(rng.choice(SMALL if robot == "mybuddy" else FOOD + NOTFOOD, n, replace=False))
        fas = [0.1, 0.4] if robot == "mybuddy" else [0.08, 0.28, 0.48]
        bins = [("bin_finished", T.spot(robot, 0.82, 0.55))]
        items = [(l, T.spot(robot, fa, 0.5)) for l, fa in zip(labs, fas)]
        plan = [dict(label=l, target="bin_finished") for l in labs]
    elif ex == "follow_order":
        labs = list(rng.choice(FOOD + NOTFOOD, 4, replace=False))
        order = labs[:3]
        rng.shuffle(labs)
        slots = [(f"slot_{k}", T.spot(robot, fa, 0.8)) for k, fa in enumerate([0.25, 0.5, 0.75])]
        items = [(l, T.spot(robot, fa, 0.2)) for l, fa in zip(labs, item_fa)]
        plan = [dict(label=l, target=f"slot_{order.index(l)}") for l in order]
    for k, p in enumerate(plan):
        p.setdefault("idx", [i for i, (l, _) in enumerate(items) if l == p["label"]][-1])
        p["name"] = f"obj{p['idx']}"
    if far:                         # the last item to be handled lies beyond the arm's reach
        k = max(p["idx"] for p in plan if p["target"])
        c, r, a = T.polar_cells(robot)
        xy = np.asarray(items[k][1], float)
        items[k] = (items[k][0], xy * (r.max() + 0.06) / np.hypot(*xy))
    sim = T.TaskSim(robot, items, bins=bins, slots=slots, seed=seed)
    sim.push_target = plan[0]["name"] if seed % 2 == 1 else None
    sim.push_rng = np.random.default_rng(seed + 77)
    if ex == "finished_box":          # left to right as the robot sees it (angle from its base)
        plan.sort(key=lambda p: -np.arctan2(items[p["idx"]][1][1], items[p["idx"]][1][0]))
    return sim, [p for p in plan if p["target"]], [p for p in plan if not p["target"]], dict(far=far)


def in_target(sim, xy, target):
    if xy is None:
        return False
    if target in sim.bins:
        return sim.in_bin(xy, target)
    return float(np.hypot(*(np.asarray(xy) - sim.slots[target]))) < 0.035


def where(sim, xy):
    for t in list(sim.bins) + list(sim.slots):
        if in_target(sim, xy, t):
            return t
    return None


_ENVELOPE = {}


def out_of_reach(sim, xy):
    """Rule X1's test: farther from the base than the arm's reach envelope in that direction
    (outermost reachable cell per 10-degree sector, from the reach map) plus 2 cm."""
    robot = sim.robot_name
    if robot not in _ENVELOPE:
        c = Y.reachable_cells(robot)
        sec = np.floor(np.degrees(np.arctan2(c[:, 1], c[:, 0])) / 10).astype(int)
        r = np.hypot(c[:, 0], c[:, 1])
        _ENVELOPE[robot] = {k: float(r[sec == k].max()) for k in set(sec.tolist())}
    env = _ENVELOPE[robot]
    k = int(np.floor(np.degrees(np.arctan2(xy[1], xy[0])) / 10))
    return k not in env or float(np.hypot(*xy)) > env[k] + 0.02


# ------------------------------------------------------------------------------ actions
class Run:
    """Shared step functions and logs for one exercise run."""

    def __init__(self, sim, ex, arm, robot, seed):
        self.sim, self.ex, self.arm, self.robot, self.seed = sim, ex, arm, robot, seed
        self.steps = []
        self.in_bin = {}

    def log(self, item, step, attempt, sensed, true, detail, rule=""):
        self.steps.append(dict(exercise=self.ex, arm=self.arm, robot=self.robot, seed=self.seed,
                               item=item["label"], step=step, attempt=attempt, sensed_ok=sensed, true_ok=true,
                               detail=detail, rule=rule, sim_t=round(float(self.sim.d.time), 2)))

    def locate(self, item):
        return self.sim.locate(item["name"])

    def grasp(self, item, seen, attempt):
        s = self.sim
        if s.push_target == item["name"]:                 # a person nudges the item after it was seen
            s.push_target = None
            ang = s.push_rng.uniform(0, 2 * np.pi)
            b = s.m.body(item["name"]).id
            j = s.m.jnt_qposadr[s.m.body_jntadr[b]]
            s.d.qpos[j:j + 2] += PUSH_M * np.array([np.cos(ang), np.sin(ang)])
            s.arm.step(200)
        ok, true, det = s.grasp(item["name"], seen)
        self.log(item, "grasp", attempt, ok, true, det)
        return ok, true

    def target_of(self, item, seen):
        if item["target"] == "colour":
            return colour_group(seen) if seen.get("seen") else "bin_other"
        return item["target"]

    def place(self, item, target, attempt):
        s = self.sim
        if target in s.bins:
            k = self.in_bin.setdefault(target, [])
            if item["name"] not in k:
                k.append(item["name"])
            xy = s.bin_spot(target, k.index(item["name"]))
        else:
            xy = s.slots[target]
        sensed_xy, true_xy, reached = s.place(item["name"], xy)
        sensed, true = in_target(s, sensed_xy, target), in_target(s, true_xy, target)
        d = 1000 * float(np.hypot(*(true_xy - xy)))
        self.log(item, "place", attempt, sensed, true, ("reached" if reached else "unreachable_target") + f" d={d:.0f}mm")
        return sensed, true


# ------------------------------------------------------------------------------ scripts
def run_script(r, plan, retry, check_grasp):
    for item in plan:
        seen = r.locate(item)
        r.log(item, "locate", 1, seen.get("seen", False), True, f"px={seen.get('pixels', 0)}")
        target = r.target_of(item, seen)
        item["chosen"] = target
        ok, _ = r.grasp(item, seen, 1)
        if check_grasp and not ok and retry != "none":
            if retry == "relocate":
                seen = r.locate(item)
                r.log(item, "locate", 2, seen.get("seen", False), True, "relocate")
            ok, _ = r.grasp(item, seen, 2)
        if (ok or not check_grasp) and r.sim.held:
            r.place(item, target, 1)


# ------------------------------------------------------------------------------ CoNSA
class Perceive(ConsaCodelet):           # remember: what is where
    reads, writes = ("step",), ("percept",)

    def calculate_activation(self):
        st = self.get("step")
        self.activation = 1.0 if st and st["do"] == "grasp" and st.get("look", True) else 0.0

    def proc(self):
        st = self.get("step")
        seen = self.run.locate(st["item"])
        self.run.log(st["item"], "locate", st["attempt"], seen.get("seen", False), True, f"px={seen.get('pixels', 0)}")
        self.put("percept", seen)


class Rules(ConsaCodelet):              # apply (before Execute): forward-chain the exercise rules on the percept
    reads, writes = ("step", "percept"), ("facts",)

    def calculate_activation(self):
        st = self.get("step")
        self.activation = 1.0 if st and st["do"] == "grasp" else 0.0

    def proc(self):
        st, seen, facts = self.get("step"), self.get("percept") or {}, []
        if seen.get("seen") and out_of_reach(self.run.sim, seen["xy"]):
            facts.append(("out_of_reach", st["item"]["name"], "X1_reach"))
        if self.run.sim.held:
            facts.append(("release_first", st["item"]["name"], "X2_hand_empty"))
        self.put("facts", facts)


class Execute(ConsaCodelet):            # apply: run the next skill step with its primitive
    reads, writes = ("step", "percept", "facts"), ("result",)

    def proc(self):
        st, r = self.get("step"), self.run
        if st is None:
            return
        item, facts = st["item"], self.get("facts") or []
        if st["do"] == "grasp":
            fired = [f for f in facts if f[1] == item["name"]]
            if any(f[0] == "release_first" for f in fired):
                r.sim.arm.open_gripper(200)
                r.sim.held = None
            if any(f[0] == "out_of_reach" for f in fired):
                r.log(item, "refuse", st["attempt"], False, None, "out_of_reach", rule="X1_reach")
                self.put("result", dict(step="refuse", item=item))
                return
            seen = self.get("percept") or {}
            item.setdefault("chosen", r.target_of(item, seen))
            ok, _ = r.grasp(item, seen, st["attempt"])
            self.put("result", dict(step="grasp", item=item, ok=ok))
        else:
            ok, _ = r.place(item, item["chosen"], st["attempt"])
            self.put("result", dict(step="place", item=item, ok=ok))


class Monitor(ConsaCodelet):            # analyze: step test, then re-locate and one retry
    reads, writes = ("result",), ("monitor",)

    def proc(self):
        res = self.get("result")
        if res is None or res["step"] == "refuse":
            self.put("monitor", None)
            return
        checked = (res["step"] == "grasp" and self.check_grasp) or (res["step"] == "place" and self.check_place)
        self.put("monitor", dict(failed=checked and not res["ok"], step=res["step"]))


def run_consa(r, plan, rules, check_grasp, check_place):
    mind = CycleMind(["step", "percept", "facts", "result", "monitor"])
    # stage names as in the reference agent (agent.py): perception in remember, rules before
    # execution in apply, Monitor in analyze
    codelets = [(Perceive, "remember"), (Execute, "apply")]
    if rules:
        codelets.insert(1, (Rules, "apply"))
    if check_grasp or check_place:
        codelets.append((Monitor, "analyze"))
    for cls, grp in codelets:
        c = mind.add(cls(mind), grp)
        c.run, c.check_grasp, c.check_place = r, check_grasp, check_place
    for item in plan:
        queue = [dict(do="grasp", item=item, attempt=1)]
        retried = False
        while queue:
            st = queue.pop(0)
            for k in ("percept", "facts", "result", "monitor"):
                mind.mo(k).set_info(None)
            mind.mo("step").set_info(st)
            mind.cycle()                       # one mind cycle per skill step
            res, mon = mind.read("result") or {}, mind.read("monitor")
            if res.get("step") == "refuse":
                break
            failed = mon["failed"] if mon else False
            if res.get("step") == "grasp":
                if failed and not retried:
                    retried = True
                    queue.append(dict(do="grasp", item=item, attempt=2))
                elif res.get("ok") or not check_grasp:
                    if r.sim.held:
                        queue.append(dict(do="place", item=item, attempt=st["attempt"]))
            elif res.get("step") == "place" and failed and not retried:
                retried = True                 # item is not in the target: pick it up again
                queue.append(dict(do="grasp", item=item, attempt=2))
    return mind


# ------------------------------------------------------------------------------ one run
def run_one(ex, robot, seed, arm):
    t0 = time.perf_counter()
    sim, plan, leave, meta = build(ex, robot, seed)
    start = {o["name"]: sim.true_xy(o["name"]) for o in sim.objs}
    r = Run(sim, ex, arm, robot, seed)
    r.plan = plan
    rules, cg, cp, retry = CFG[arm]
    if arm.startswith("script"):
        run_script(r, plan, retry, cg)
    else:
        run_consa(r, plan, rules, cg, cp)
    # Outcome from the simulator's true state. Success measures, fixed before the full run:
    #   complete       every item that can be reached is in its target and nothing is in a wrong place
    #                  (the out-of-reach item is left out, so a refusal neither helps nor hurts here)
    #   far_*          for scenes with an out-of-reach item, counted separately: was it refused,
    #                  how many grasp attempts went to it, and did it end in its target anyway
    far_name = None
    if meta["far"]:
        far_name = next(p["name"] for p in plan if out_of_reach(sim, start[p["name"]]))
    n_ok = wrong = 0
    for item in plan:
        truth = item.get("truth", item["target"])
        at = where(sim, sim.true_xy(item["name"]))
        wrong += at is not None and at != truth
        if item["name"] != far_name:
            n_ok += at == truth
    moved_other = sum(float(np.hypot(*(sim.true_xy(p["name"]) - start[p["name"]]))) > 0.02 for p in leave)
    wrong += moved_other
    n_reach = len(plan) - (far_name is not None)
    st = r.steps
    g = [s for s in st if s["step"] in ("grasp", "place")]
    row = dict(exercise=ex, robot=robot, seed=seed, arm=arm, disturbed=int(seed % 2 == 1), far_item=int(meta["far"]),
               items=n_reach, items_ok=n_ok, complete=int(n_ok == n_reach and wrong == 0),
               wrong_actions=wrong, moved_leave_item=moved_other,
               physical_failures=sum(1 for s in g if not s["true_ok"]),
               refusals=sum(1 for s in st if s["step"] == "refuse"),
               retries=sum(1 for s in g if s["attempt"] == 2 and s["step"] == "grasp"),
               missed_failures=sum(1 for s in g if s["sensed_ok"] and not s["true_ok"]),
               false_alarms=sum(1 for s in g if not s["sensed_ok"] and s["true_ok"]),
               sim_time_s=round(float(sim.d.time), 2), wall_s=round(time.perf_counter() - t0, 1))
    if far_name:
        fl = [x for x in st if x["item"] == sim.objs[int(far_name[3:])]["label"]]
        row["far_refused"] = int(any(x["step"] == "refuse" for x in fl))
        row["far_grasp_attempts"] = sum(1 for x in fl if x["step"] == "grasp")
        row["far_in_target"] = int(where(sim, sim.true_xy(far_name)) == next(p.get("truth", p["target"]) for p in plan if p["name"] == far_name))
    # which rule (if any) fired on the items that ended in a wrong place
    row["rule_on_wrong"] = ";".join(sorted({s["rule"] for s in st if s["rule"]})) if wrong else ""
    return row, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--scenes", type=int, default=None)
    ap.add_argument("--robots", nargs="*", default=None)
    ap.add_argument("--exercises", nargs="*", default=None)
    ap.add_argument("--arms", nargs="*", default=None)
    a = ap.parse_args()
    from episode import render_selfcheck
    render_selfcheck()            # stop at once if the camera measures wrongly on this computer
    n = a.scenes or (2 if a.quick else 20)
    robots = a.robots or (["ur5"] if a.quick else ["ur5", "baxter", "mybuddy"])
    rows, steps = [], []
    t0 = time.time()
    for robot in robots:
        for ex in a.exercises or EXERCISES:
            if robot == "mybuddy" and ex != "finished_box":
                continue
            for seed in ([3, 4] if a.quick and not a.scenes else range(n)):   # quick: one pushed, one out-of-reach scene
                for arm in a.arms or ARMS:
                    row, st = run_one(ex, robot, seed, arm)
                    rows.append(row)
                    steps += st
                    print(f"[{time.time() - t0:7.0f}s] {robot} {ex} seed {seed} {arm}: "
                          f"{row['items_ok']}/{row['items']} ok, wrong {row['wrong_actions']}", flush=True)
    import csv
    sfx = "_quick" if a.quick else ""
    out = os.path.join(HERE, "..", "..", "out")
    os.makedirs(out, exist_ok=True)
    for name, rs in (("A9_exercises" + sfx, rows), ("A9_steps" + sfx, steps)):
        with open(os.path.join(out, name + ".csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rs for k in r)))
            w.writeheader()
            w.writerows(rs)
        print("wrote", os.path.join(out, name + ".csv"))


if __name__ == "__main__":
    main()
