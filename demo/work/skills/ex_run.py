"""Run one A9 tabletop exercise with the unchanged exercise code (exercises.py: scene, plan and
the CoNSA mind with Perceive, Rules, Execute and Monitor) and log it in the same form as
skill_run.py, so skill_video.py can show it with the person and voices.

The five exercises are hand-written CoNSA skills based on structured-teaching work systems
in the literature; here they are a simulation demo only, with no claim about teaching.
  python ex_run.py --exercise sort_by_category --robot ur5 --seed 0 --out ex.pkl
"""
import argparse
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl"); os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
sys.path.insert(0, os.path.join(HERE, "..", "sim")); sys.path.insert(0, HERE)
import numpy as np            # noqa: E402
import exercises as EX        # noqa: E402

BIN_NAMES = {"bin_food": "blue box", "bin_other": "orange box", "bin_warm": "orange box", "bin_finished": "finished box",
             "mat_0": "left mat", "mat_1": "right mat", "slot_0": "first mark", "slot_1": "second mark", "slot_2": "third mark"}
TITLES = {"sort_by_category": "Sort by category", "sort_by_colour": "Sort by colour", "match_to_sample": "Match to sample",
          "finished_box": "Finished box", "follow_order": "Follow an order"}
FOOTER = ("Tabletop exercise written as a CoNSA skill, after structured-teaching work systems described in the literature "
          "(sorting, matching, finished box, sequencing). Simulation only, with approximate arm models; no claim about teaching "
          "or about any learner. Grasping and placing are simulated and checked from the camera and gripper. The person is drawn only.")


def request(ex, plan, leave, sim):
    lab = lambda p: p["label"]
    if ex == "sort_by_category":
        return "Could you sort these for me? Food goes in the blue box, everything else in the orange box."
    if ex == "sort_by_colour":
        return "Please sort them by colour: red, orange and yellow things in the orange box, the rest in the blue box."
    if ex == "match_to_sample":
        return "Can you put each object on the mat that shows the same object? Leave anything that has no match."
    if ex == "finished_box":
        return "Please put all of these in the finished box, one at a time, from left to right."
    if ex == "follow_order":
        return "Put them on the three marks in this order: " + ", ".join(f"the {lab(p)}" for p in plan[:-1]) + f", then the {lab(plan[-1])}."
    return "Please do the exercise."


def run(ex, robot, seed, out=None, quiet=False):
    if robot == "mybuddy" and ex != "finished_box":
        raise SystemExit("On myBuddy 280 only the finished-box exercise runs (as in experiment A9): its reach is two small "
                         "table patches. Please choose UR5 or Baxter for this exercise.")
    sim, plan, leave, info = EX.build(ex, robot, seed)
    frames, events, cur = [], [], {"k": -1, "cod": None}
    st = {"t": -1.0}

    def cb(d):
        if d.time - st["t"] >= 1 / 30 - 1e-9:
            st["t"] = d.time; frames.append((d.time, d.qpos.copy(), cur["cod"], cur["k"]))
    sim.arm.render_cb = cb
    cb(sim.d)
    r = EX.Run(sim, ex, "consa", robot, seed)
    order = {p["name"]: k for k, p in enumerate(plan)}
    orig_locate, orig_grasp, orig_place, orig_log = r.locate, r.grasp, r.place, r.log

    def mark(item):
        k = order.get(item["name"], -1)
        if k != cur["k"] and k >= 0:
            cur["k"] = k; events.append(dict(kind="step_start", step=k, t=len(frames)))

    def locate(item):
        mark(item); cur["cod"] = "Perceive"; return orig_locate(item)

    def grasp(item, seen, attempt):
        mark(item); cur["cod"] = "Execute"; return orig_grasp(item, seen, attempt)

    def place(item, target, attempt):
        cur["cod"] = "Execute"; return orig_place(item, target, attempt)

    def log(item, step, attempt, sensed, true, detail, rule=""):
        if step == "refuse":
            mark(item)
        orig_log(item, step, attempt, sensed, true, detail, rule)
        events.append(dict(kind=step, step=order.get(item["name"], -1), ok=bool(sensed), detail=detail, t=len(frames)))
    r.locate, r.grasp, r.place, r.log = locate, grasp, place, log
    EX.run_consa(r, plan, *EX.CFG["consa"][:3])
    # one skill step per item: put it in its target
    steps, status, role_obj, roles = [], [], {}, {}
    for k, p in enumerate(plan):
        role = f"item{k}"
        roles[role], role_obj[role] = p["label"], p["name"]
        tgt = p.get("chosen") or p["target"]
        steps.append(dict(do="put", item=role, to=tgt, say=f"The {p['label']} goes {'on' if tgt.startswith(('mat', 'slot')) else 'in'} the {('blue box' if ex == 'sort_by_colour' and tgt == 'bin_other' else BIN_NAMES.get(tgt, tgt))}."))
        rows = [s for s in r.steps if s["item"] == p["label"]]
        places = [s for s in rows if s["step"] == "place"]
        refused = any(s["step"] == "refuse" for s in rows)
        ok = bool(places and places[-1]["sensed_ok"]) and not refused
        tries = max([s["attempt"] for s in rows] or [1])
        det = "refused: out of reach (rule X1_reach)" if refused else ("in target" if ok else (rows[-1]["detail"] if rows else "not run"))
        status.append(dict(k=k, do="put", ok=ok, tries=tries, detail=det))
    for k, p in enumerate(leave):     # match_to_sample: the odd one stays where it is
        roles[f"left{k}"], role_obj[f"left{k}"] = p["label"], p["name"]
    objects = {role: [lab] for role, lab in roles.items()}
    all_labels = {o["name"]: o["label"] for o in sim.objs}
    for nm, lab in all_labels.items():   # samples and other items on the table
        if nm not in role_obj.values():
            role = f"other_{nm}"; roles[role], role_obj[role] = lab, nm; objects[role] = [lab]
    complete = all(s["ok"] for s in status)
    skill = dict(name=ex, title=TITLES[ex], goal="tabletop exercise (A9)", request=request(ex, plan, leave, sim),
                 objects=objects, steps=steps, names=dict(BIN_NAMES, **({'bin_other': 'blue box'} if ex == 'sort_by_colour' else {})), footer=FOOTER, kind="exercise",
                 dialogue=dict(plan="I will do it one item at a time and check each step with my camera and gripper.",
                               thanks="Well done, thank you.", fail_reply="That's all right, thank you."))
    if info.get("far"):
        skill["robot_note"] = "one item was put beyond the arm's reach on purpose (one scene in five), so rule X1_reach refuses it"
    logd = dict(kind="skill", skill=skill, robot=robot, seed=seed, roles=roles, role_obj=role_obj, sim_objs=sim.objs,
                bins={k: np.asarray(v).tolist() for k, v in sim.bins.items()},
                slots={k: np.asarray(v).tolist() for k, v in sim.slots.items()}, points={},
                bin_half=sim.bin_half, handover=sim.handover.tolist(), events=events, frames=frames,
                status=status, complete=complete, exercise_rows=r.steps)
    if out:
        pickle.dump(logd, open(out, "wb"))
    if not quiet:
        for s in status:
            print(f"item {s['k'] + 1} {roles[f'item{s['k']}']:12s} -> {steps[s['k']]['to']:13s} {'ok' if s['ok'] else 'FAILED'} (tries {s['tries']}, {s['detail']})")
        print("RESULT", "complete" if complete else "not complete", "frames", len(frames))
    return logd


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exercise", default="sort_by_category", choices=list(TITLES))
    ap.add_argument("--robot", default="ur5"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="exercise.pkl"); ap.add_argument("--quiet", action="store_true")
    A = ap.parse_args()
    run(A.exercise, A.robot, A.seed, A.out, A.quiet)
