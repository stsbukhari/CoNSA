"""Checks the graded exercises.

    python exercises/check.py e03              check your e03_*.py
    python exercises/check.py all              check every exercise and add up the points
    python exercises/check.py all --solutions  check the model solutions (for teachers and CI)

Each check runs your functions on cases you have not seen, so print-debug freely in your file.
"""
from __future__ import annotations

import glob
import importlib.util
import os
import re
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
POINTS = {"e01": 1, "e02": 1, "e03": 1, "e04": 2, "e05": 2, "e06": 2, "e07": 3, "e08": 3}


class Fail(AssertionError):
    pass


def expect(cond, msg):
    if not cond:
        raise Fail(msg)


def load(key, solutions=False):
    folder = os.path.join(HERE, "solutions") if solutions else HERE
    files = glob.glob(os.path.join(folder, f"{key}_*.py"))
    if not files:
        raise Fail(f"no file {key}_*.py in {folder}")
    spec = importlib.util.spec_from_file_location(f"{key}_under_test", files[0])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def table(*labels, dist=0.30, width=0.04, **extra):
    return [dict(name=f"{l.replace(' ', '_')}_{i + 1}", label=l, distance_m=dist, grasp_width_m=width, **extra)
            for i, l in enumerate(labels)]


# ------------------------------------------------------------------------------------- checks
def check_e01(m):
    r = m.run_once()
    expect(m.codelets_that_ran(r, "remember") == ["PerceptionCodelet"], "remember should give ['PerceptionCodelet']")
    want = [n for n, _ in r["stages"]["understand"]]
    expect(m.codelets_that_ran(r, "understand") == want, f"understand should give {want}")
    expect(m.codelets_that_ran(r, "create") == [], "create: nothing ran, so the list should be empty")
    empty = [s for s, v in r["stages"].items() if not v]
    expect(sorted(m.stages_where_nothing_ran(r)) == sorted(empty), f"stages where nothing ran: {empty}")


def check_e02(m):
    from consa.core.entities import CycleMind
    for hours, act, thirsty in ((0, 0.0, None), (2, 2 / 6, False), (3, 0.5, True), (9, 1.0, True)):
        mind = m.build_mind(hours)
        expect(isinstance(mind, CycleMind), "build_mind must return a CycleMind")
        expect("remember" in mind.stages, "add the codelet to the stage 'remember'")
        mind.cycle()
        c = mind.in_stage("remember")[0]
        expect(abs(c.activation - act) < 1e-9, f"{hours} h: activation should be {act:.3f}, got {c.activation}")
        got = mind.read("thirsty")
        expect(got == thirsty, f"{hours} h: 'thirsty' should be {thirsty}, got {got}"
               + (" (activation 0 must not run the codelet)" if hours == 0 else ""))


def check_e03(m):
    from consa.robotics import ReferenceAgent, ToyWorld
    net = m.taught_net()
    for labels in (("cup", "marker", "apple", "book"), ("book", "apple", "marker", "cup")):
        r = ReferenceAgent(net=net).handle(dict(utterance="I want to paint", time="afternoon"), ToyWorld(table(*labels)))
        expect(r["decided_label"] == "marker", f"'I want to paint' chose {r['decided_label']}, not the marker")
        r = ReferenceAgent(net=net).handle(dict(utterance="I am thirsty", time="afternoon"), ToyWorld(table(*labels)))
        expect(r["decided_label"] == "cup", f"'I am thirsty' now chooses {r['decided_label']}: you broke it")


def check_e04(m):
    from consa.robotics import ReferenceAgent, ToyWorld
    from consa.robotics.mini_kb import mini_kb
    t = [dict(name="bottle_1", label="bottle", distance_m=0.75, grasp_width_m=0.05, mass_kg=0.3),  # inside reach, outside margin
         dict(name="cup_1", label="cup", distance_m=0.30, grasp_width_m=0.05)]
    rq = dict(utterance="I am thirsty", time="evening")
    base = ReferenceAgent(robot="ur5", net=mini_kb()).handle(rq, ToyWorld(t))
    expect(base["decided"] == "bottle_1", "setup problem: without R8 the bottle should win")
    a = ReferenceAgent(robot="ur5", net=mini_kb(), extra_rules=[m.R8_MARGIN])
    r = a.handle(rq, ToyWorld(t))
    expect(r["decided"] == "cup_1", f"with R8 the bottle (0.75 m > 0.8 x 0.85 m) must be refused; got {r['decided']}")
    expect(any(f[0] == "R8_margin" for f in a.last_mind.read("firings")), "R8_margin should appear in the firings")
    near = [dict(t[0], distance_m=0.60)] + t[1:]
    r = a.handle(rq, ToyWorld(near))
    expect(r["decided"] == "bottle_1", "at 0.60 m the bottle is inside the margin and must not be refused")


def check_e05(m):
    from consa.robotics import ReferenceAgent, ToyWorld
    from consa.robotics.mini_kb import mini_kb
    a = ReferenceAgent(robot="ur5", net=mini_kb())
    a.handle(dict(utterance="I am bored", time="evening"), ToyWorld(table("book", "cup", "remote")))
    mind = a.last_mind
    want = {st: (sum(1 for s, _, _, r in mind.trace if s == st and r), sum(1 for s, _, _, r in mind.trace if s == st and not r))
            for st in mind.stages}
    got = m.stage_summary(mind)
    expect(set(got) == set(mind.stages), f"stage_summary needs every stage: {list(mind.stages)}")
    for st in mind.stages:
        expect(tuple(got[st]) == want[st], f"{st}: expected (ran, skipped) = {want[st]}, got {got[st]}")
    sk = m.skipped_codelets(mind)
    expect(set(sk) == {n for _, n, _, r in mind.trace if not r}, "skipped_codelets has the wrong names")
    expect(all(v < 1e-6 for v in sk.values()), "the activations of skipped codelets look wrong")


def _measure(use_rules, robot, n, seed):
    from consa.robotics import ReferenceAgent, ToyWorld
    from consa.robotics.dataset import generate
    from consa.robotics.mini_kb import mini_kb
    a = ReferenceAgent(robot=robot, net=mini_kb(), use_rules=use_rules, use_episodic=False)
    c = ab = rf = 0
    for rq, t in generate(n, seed=seed):
        r = a.handle(rq, ToyWorld(t))
        c += r["decided_label"] == rq["wanted"]
        ab += r["decided"] is None
        rf += any(f[1][0] == "infeasible" for f in a.last_mind.read("firings") or [])
    return dict(correct=c, abstained=ab, refused=rf)


def check_e06(m):
    for args in ((True, "mybuddy", 25, 5), (False, "mybuddy", 25, 5), (True, "ur5", 20, 6)):
        want, got = _measure(*args), m.measure(*args)
        expect({k: got.get(k) for k in want} == want, f"measure{args}: expected {want}, got {got}")


def _two_passes(use_episodic, n, seed):
    from consa.memory import EpisodicMemory
    from consa.robotics import ReferenceAgent, ToyWorld
    from consa.robotics.dataset import generate
    from consa.robotics.mini_kb import mini_kb
    a = ReferenceAgent(robot="ur5", net=mini_kb(), episodic=EpisodicMemory(), use_episodic=use_episodic)
    data, acc = generate(n, seed=seed), []
    for _ in range(2):
        acc.append(sum(a.handle(rq, ToyWorld(t))["decided_label"] == rq["wanted"] for rq, t in data) / n)
    return tuple(acc)


def check_e07(m):
    for args in ((True, 20, 7), (False, 20, 7)):
        want, got = _two_passes(*args), tuple(m.two_passes(*args))
        expect(all(abs(a - b) < 1e-9 for a, b in zip(want, got)) and len(got) == 2,
               f"two_passes{args}: expected {want}, got {got}")
    v = m.verdict((0.7, 0.9), (0.7, 0.7))
    expect(isinstance(v, str) and "+20" in v and "help" in v.lower(), f"verdict should say memory helps by +20 points: {v!r}")
    v = m.verdict((0.7, 0.6), (0.7, 0.7))
    expect("-10" in v, f"verdict should report -10 points when memory hurts: {v!r}")


def check_e08(m):
    from consa.robotics import ReferenceAgent, ToyWorld
    from consa.robotics.mini_kb import mini_kb
    a = m.SummaryAgent(robot="ur5", net=mini_kb())
    expect(isinstance(a, ReferenceAgent), "SummaryAgent must subclass ReferenceAgent")
    r = a.handle(dict(utterance="I am thirsty", time="evening"), ToyWorld(table("glasses case", "cup")))
    s = a.last_mind.read("summary")
    expect(isinstance(s, str) and "cup" in s and r["outcome"] in s, f"summary should name the cup and '{r['outcome']}': {s!r}")
    names = [n for st, n, _, ran in a.last_mind.trace if st == "evaluate"]
    expect(names.index("SummaryCodelet") > names.index("EpisodeCodelet"), "add the codelet after the existing ones")
    plain = ReferenceAgent(robot="ur5", net=mini_kb()).handle(dict(utterance="I am thirsty", time="evening"),
                                                               ToyWorld(table("glasses case", "cup")))
    expect(plain["decided"] == r["decided"], "your agent must decide exactly like the reference agent")
    a.handle(dict(utterance="xyzzy", time="evening"), ToyWorld(table("watch")))
    s = a.last_mind.read("summary")
    expect(isinstance(s, str) and s and "watch" not in s, f"with nothing chosen the summary should say so: {s!r}")


# ------------------------------------------------------------------------------------- runner
def _todo(e):
    while e is not None:
        if isinstance(e, NotImplementedError):
            return True
        e = e.__cause__
    return False


def run(key, solutions):
    try:
        globals()[f"check_{key}"](load(key, solutions))
        print(f"  PASS  {key}  (+{POINTS[key]})")
        return POINTS[key]
    except NotImplementedError:
        print(f"  TODO  {key}  not started")
    except Fail as e:
        print(f"  FAIL  {key}  {e}")
    except Exception as e:
        if _todo(e):                           # a TODO reached through the agent (wrapped in CodeletError)
            print(f"  TODO  {key}  not started")
            return 0
        print(f"  ERROR {key}  your code raised an error:")
        print("        " + traceback.format_exc().strip().replace("\n", "\n        "))
    return 0


def main(argv):
    solutions = "--solutions" in argv
    keys = [a.lower() for a in argv if not a.startswith("--")] or ["all"]
    if keys == ["all"]:
        keys = sorted(POINTS)
    bad = [k for k in keys if not re.fullmatch(r"e0[1-8]", k)]
    if bad:
        print(f"unknown exercise {bad[0]}; use e01 to e08 or all")
        return 2
    total = sum(run(k, solutions) for k in keys)
    print(f"points: {total} of {sum(POINTS[k] for k in keys)}")
    return 0 if total == sum(POINTS[k] for k in keys) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
