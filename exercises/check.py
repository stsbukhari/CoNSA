"""Checks the graded exercises.

    python exercises/check.py e03              check your e03_*.py
    python exercises/check.py all              check every exercise and add up the points
    python exercises/check.py all --solutions  check the model solutions (for teachers and CI)
    python exercises/check.py e03 --seed 42    repeat the cases of an earlier run

Each check makes up new cases every time it runs (requests, tables, robots, settings) and works out
the expected answer from them, so print-debug freely in your file.
"""
from __future__ import annotations

import glob
import importlib.util
import os
import random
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


# Every case below is made up when the checker runs, from RNG. Nothing is a fixed answer: the
# expected result is worked out here from the case itself. The seed is printed, so a failure can be
# repeated with --seed N.
RNG = random.Random()


def new_word():
    """A made-up word that no knowledge network contains (e.g. 'bokari')."""
    return "".join(RNG.choice("bdfgklmnprstvz") + RNG.choice("aeiou") for _ in range(3))


def new_case():
    """A generated request and its table (consa.robotics.dataset)."""
    from consa.robotics.dataset import generate
    return generate(1, seed=RNG.randrange(10 ** 6))[0]


def new_robot():
    return RNG.choice(["ur5", "baxter", "mybuddy"])


# ------------------------------------------------------------------------------------- checks
def check_e01(m):
    for _ in range(3):
        rq, t = new_case()
        r = m.run_once(rq, t, new_robot())
        for st, items in r["stages"].items():
            want = [n for n, _ in items]
            got = m.codelets_that_ran(r, st)
            expect(list(got) == want, f"{st}: expected {want}, got {got} (request {rq['utterance']!r})")
        empty = [s for s, v in r["stages"].items() if not v]
        expect(sorted(m.stages_where_nothing_ran(r)) == sorted(empty), f"stages where nothing ran: expected {empty}")


def check_e02(m):
    from consa.core.entities import CycleMind
    for _ in range(4):
        full = round(RNG.uniform(1, 12), 1)
        level = round(RNG.uniform(0.1, 0.9), 2)
        for hours in (0, round(RNG.uniform(0.1, full), 1), round(RNG.uniform(full, 3 * full), 1)):
            act = min(1.0, hours / full)
            if hours and abs(act - level) < 1e-6:
                continue                                   # too close to the threshold to judge
            thirsty = None if hours == 0 else act >= level
            case = f"hours={hours}, full_after={full}, drink_level={level}"
            mind = m.build_mind(hours, full, level)
            expect(isinstance(mind, CycleMind), "build_mind must return a CycleMind")
            expect("remember" in mind.stages, "add the codelet to the stage 'remember'")
            mind.cycle()
            c = mind.in_stage("remember")[0]
            expect(abs(c.activation - act) < 1e-9, f"{case}: activation should be {act:.3f}, got {c.activation}")
            got = mind.read("thirsty")
            expect(got == thirsty, f"{case}: 'thirsty' should be {thirsty}, got {got}"
                   + (" (activation 0 must not run the codelet)" if hours == 0 else ""))


def check_e03(m):
    from consa.robotics import ReferenceAgent, ToyWorld
    from consa.robotics.mini_kb import mini_kb
    for _ in range(3):
        rq, t = new_case()
        labels = [o["label"] for o in t]
        word, label = new_word(), RNG.choice(labels)
        before = ReferenceAgent(net=mini_kb()).handle(dict(rq), ToyWorld(table(*labels)))["decided_label"]
        net = m.teach(mini_kb(), word, label)
        expect(net is not None, "teach must return the network")
        order = labels[:]
        RNG.shuffle(order)
        r = ReferenceAgent(net=net).handle(dict(utterance=f"I want to {word}"), ToyWorld(table(*order)))
        expect(r["decided_label"] == label, f"taught {word!r} -> {label}, but 'I want to {word}' chose {r['decided_label']}")
        r = ReferenceAgent(net=net).handle(dict(rq), ToyWorld(table(*labels)))
        expect(r["decided_label"] == before, f"{rq['utterance']!r} chose {before} before teaching and "
                                             f"{r['decided_label']} after: you changed other requests")


def check_e04(m):
    from consa.representation.rules import forward_chain
    from consa.robotics import ReferenceAgent, ToyWorld, household_ontology, robot_frame
    from consa.robotics.mini_kb import mini_kb
    H = household_ontology()
    for _ in range(3):
        fraction, robot = round(RNG.uniform(0.5, 0.95), 2), new_robot()
        R = robot_frame(H, robot)
        reach = R.slot("reach_m")
        rule = m.make_margin_rule(fraction)
        expect(getattr(rule, "name", None) == "R8_margin", "name the rule 'R8_margin' (make_rule's first argument)")
        far = round(reach * RNG.uniform(fraction + 0.02, 0.99), 3)
        near = round(reach * RNG.uniform(0.1, fraction - 0.02), 3)
        for d, refuse in ((far, True), (near, False)):
            frames = {"x_1": H.frame("cup", "x_1", distance_m=d)}
            facts, _ = forward_chain({("decided", "x_1")}, [rule], frames=frames, robot=R)
            got = any(f[0] == "infeasible" and f[1] == "x_1" for f in facts)
            expect(got == refuse, f"fraction {fraction}, {robot} reach {reach} m, distance {d} m: "
                                  f"{'should' if refuse else 'should not'} be infeasible")
        for _ in range(20):                                # a request the agent answers without the rule
            rq, t = new_case()
            t = [dict(o, distance_m=round(reach * RNG.uniform(fraction + 0.02, 0.99), 3)) for o in t]
            if ReferenceAgent(robot=robot, net=mini_kb(), use_rules=False).handle(dict(rq), ToyWorld(t))["decided"]:
                break
        a = ReferenceAgent(robot=robot, net=mini_kb(), extra_rules=[rule])
        r = a.handle(dict(rq), ToyWorld(t))
        expect(r["decided"] is None, f"every object is beyond {fraction} x reach, yet the agent chose {r['decided']}")
        expect(any(f[0] == "R8_margin" for f in a.last_mind.read("firings")), "R8_margin should appear in the firings")


def check_e05(m):
    from consa.robotics import ReferenceAgent, ToyWorld
    from consa.robotics.mini_kb import mini_kb
    for _ in range(2):
        rq, t = new_case()
        a = ReferenceAgent(robot=new_robot(), net=mini_kb())
        a.handle(rq, ToyWorld(t))
        mind = a.last_mind
        want = {st: (sum(1 for s, _, _, r in mind.trace if s == st and r),
                     sum(1 for s, _, _, r in mind.trace if s == st and not r)) for st in mind.stages}
        got = m.stage_summary(mind)
        expect(set(got) == set(mind.stages), f"stage_summary needs every stage: {list(mind.stages)}")
        for st in mind.stages:
            expect(tuple(got[st]) == want[st], f"{st}: expected (ran, skipped) = {want[st]}, got {got[st]}")
        sk = m.skipped_codelets(mind)
        expect(set(sk) == {n for _, n, _, r in mind.trace if not r}, "skipped_codelets has the wrong names")
        acts = {n: act for _, n, act, r in mind.trace if not r}
        expect(all(abs(sk[n] - acts[n]) < 1e-9 for n in sk), "the activations of skipped codelets look wrong")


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
    seed, n = RNG.randrange(10 ** 6), RNG.randint(15, 30)
    for args in ((True, "mybuddy", n, seed), (False, "mybuddy", n, seed), (RNG.random() < 0.5, new_robot(), n, seed + 1)):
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
    seed, n = RNG.randrange(10 ** 6), RNG.randint(12, 25)
    for args in ((True, n, seed), (False, n, seed)):
        want, got = _two_passes(*args), tuple(m.two_passes(*args))
        expect(len(got) == 2 and all(abs(a - b) < 1e-9 for a, b in zip(want, got)),
               f"two_passes{args}: expected {want}, got {got}")
    for sign in (1, -1):
        base = round(RNG.uniform(0.3, 0.6), 2)
        pts = sign * RNG.randint(5, 35)
        with_m, without_m = (base, round(base + pts / 100, 2)), (base, base)
        v = m.verdict(with_m, without_m)
        expect(isinstance(v, str) and f"{pts:+d}" in v, f"verdict{with_m, without_m} should report {pts:+d} points: {v!r}")
        if sign > 0:
            expect("help" in v.lower(), f"verdict should say that memory helps: {v!r}")


def check_e08(m):
    from consa.robotics import ReferenceAgent, ToyWorld
    from consa.robotics.mini_kb import mini_kb
    for _ in range(3):
        rq, t = new_case()
        robot = new_robot()
        a = m.SummaryAgent(robot=robot, net=mini_kb())
        expect(isinstance(a, ReferenceAgent), "SummaryAgent must subclass ReferenceAgent")
        r = a.handle(dict(rq), ToyWorld(t))
        plain = ReferenceAgent(robot=robot, net=mini_kb()).handle(dict(rq), ToyWorld(t))
        expect(plain["decided"] == r["decided"], "your agent must decide exactly like the reference agent")
        s = a.last_mind.read("summary")
        if r["decided"]:
            expect(isinstance(s, str) and r["decided_label"] in s and r["outcome"] in s,
                   f"summary should name the {r['decided_label']} and '{r['outcome']}': {s!r}")
        names = [n for st, n, _, ran in a.last_mind.trace if st == "evaluate"]
        expect(names.index("SummaryCodelet") > names.index("EpisodeCodelet"), "add the codelet after the existing ones")
    labels = [o["label"] for o in t]
    a.handle(dict(utterance=new_word()), ToyWorld(table(*labels)))
    s = a.last_mind.read("summary")
    expect(isinstance(s, str) and s and not any(l in s for l in labels),
           f"with nothing chosen the summary should say so without naming an object: {s!r}")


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
    seed = random.SystemRandom().randrange(10 ** 6)
    if "--seed" in argv:
        i = argv.index("--seed")
        seed = int(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    keys = [a.lower() for a in argv if not a.startswith("--")] or ["all"]
    if keys == ["all"]:
        keys = sorted(POINTS)
    bad = [k for k in keys if not re.fullmatch(r"e0[1-8]", k)]
    if bad:
        print(f"unknown exercise {bad[0]}; use e01 to e08 or all")
        return 2
    print(f"cases from seed {seed} (repeat with --seed {seed})")
    total = 0
    for k in keys:
        RNG.seed(f"{seed}-{k}")
        total += run(k, solutions)
    print(f"points: {total} of {sum(POINTS[k] for k in keys)}")
    return 0 if total == sum(POINTS[k] for k in keys) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
