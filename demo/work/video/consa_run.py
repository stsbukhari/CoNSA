"""Run one request through CoNSA's reference agent (consa.robotics.ReferenceAgent, unchanged)
on the MuJoCo simulation, and log
  * every codelet step: Bloom stage, activation, whether it ran, the memory objects it reads,
    and every memory object it writes, with a short summary of the value;
  * the physics state (qpos) at 30 frames per simulated second, with the codelet running.
render_log2.py (conversation) and flow_video.py (data flow) replay the log. Nothing here changes
what the agent decides; the physics decides what happens to the object.

    python consa_run.py --robot ur5 --index 0 --out run.pkl                       # a prepared request
    python consa_run.py --robot ur5 --text "I am thirsty." --time evening \\
        --scene "can,remote,cup,watch,bottle" --out run.pkl                       # your own request
"""
import argparse
import json
import os
import pickle
import sys
import time

DEMO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(DEMO, "work", "sim"))
import _gl  # noqa: F401,E402  (headless OpenGL on Linux servers)
import scene as S  # noqa: E402
from consa_world import MujocoWorld  # noqa: E402
from consa.core.entities import ConsaCodelet, CycleMind  # noqa: E402
from consa.representation.semantic import InMemorySemanticNetwork  # noqa: E402
from consa.robotics import ReferenceAgent  # noqa: E402
from consa.robotics.agent import stage_report  # noqa: E402


def load_kb(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        s, r, o, w = [x.strip() for x in line.split(",")]
        rows.append((s, r, o, float(w)))
    return InMemorySemanticNetwork(rows)


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--robot", default="ur5", choices=["ur5", "baxter", "mybuddy"])
ap.add_argument("--index", type=int, default=0, help="a prepared request (prepared_requests.json)")
ap.add_argument("--text"); ap.add_argument("--time", default="evening")
ap.add_argument("--scene", default="can,remote,cup,watch,bottle")
ap.add_argument("--wanted", default=None, help="the object the person really wants (feedback for Evaluate)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--kb", default=os.path.join(DEMO, "household_kb.csv"),
                help="the demo's small knowledge file, or 'conceptnet' for the full English ConceptNet "
                     "(build it once with: python -m consa conceptnet)")
ap.add_argument("--memory", default=None, help="episodic memory file: loaded before and saved after the run, "
                "so feedback from earlier runs is remembered")
ap.add_argument("--no-rules", action="store_true", help="switch the feasibility rules off (to show what they prevent)")
ap.add_argument("--out", default="run.pkl")
ap.add_argument("--quiet", action="store_true")
A = ap.parse_args()

if A.text:
    ep = dict(utterance=A.text, time=A.time, scene=[o.strip() for o in A.scene.split(",") if o.strip()], wanted=A.wanted)
else:
    ep = json.load(open(os.path.join(DEMO, "prepared_requests.json"), encoding="utf-8"))[A.index]
labels = [o for o in ep["scene"] if A.robot != "mybuddy" or o not in S.MYBUDDY_EXCLUDE]
world = MujocoWorld(A.robot, labels, seed=A.seed)
sim = world.sim

# ------------------------------------------------------------------ logging (observes, changes nothing)
events, frames, cur = [], [], {"codelet": None}
stage_of = {}


def summ(name, v, mind):
    try:
        if v is None:
            return "None"
        cands = mind.read("candidates") or []
        lab = lambda n: n.rsplit("_", 1)[0].replace("_", " ") if n else n
        if name == "ranking":
            p, opts = v["scores"], [lab(c) for c in cands] + ["none"]
            top = sorted(range(len(p)), key=lambda k: -p[k])[:3]
            return ", ".join(f"{opts[k]} {p[k]:.2f}" for k in top) + f"; margin {v['margin']:.2f}"
        if name == "decision":
            k = v["index"]
            return f"{lab(cands[k]) if k < len(cands) else 'none'} (by {v['by']})"
        if name == "percepts":
            return f"{len(v)} object frames: " + ", ".join(v)
        if name == "candidates":
            return ", ".join(v)
        if name == "evidence":
            return f"{len(v)} knowledge paths" + (f"; strongest: {' ; '.join(f'{a} -{r}-> {b}' for a, r, b, _ in v[0][2])}" if v else "")
        if name == "facts":
            return f"{len(v)} facts: " + ", ".join(sorted(" ".join(map(str, f)) for f in v))
        if name == "firings":
            return "; ".join(f"{r}: {' '.join(map(str, f))}" for r, f in v[-3:]) or "none"
        if name == "outcome":
            return f"{v['status']} (attempt {v['attempts']}, lift {v['info'].get('lift_mm')} mm)"
        if name == "situation":
            return v.linear_form().replace("\n", "; ")[:200]
        if name == "episodic":
            return f"{len(v)} episodes"
        return str(v)[:120]
    except Exception:
        return f"<{type(v).__name__}>"


_step = ConsaCodelet.step


def step(self):
    cur["codelet"] = self.name
    ran = _step(self)
    events.append(dict(kind="step", codelet=self.name, activation=round(float(self.activation), 3), ran=ran,
                       reads=list(self.reads), t=len(frames)))
    if not A.quiet:
        print(f"  {stage_of.get(self.name, ''):10s} {self.name.replace('Codelet', ''):15s} {'ran' if ran else 'did not run'}", flush=True)
    cur["codelet"] = None
    return ran


_put = ConsaCodelet.put


def put(self, name, info, evaluation=None):
    events.append(dict(kind="write", codelet=self.name, memory=name, summary=summ(name, info, self.mind), t=len(frames)))
    if not A.quiet and name not in ("percepts", "candidates"):
        print(f"{'':28s}writes {name}: {events[-1]['summary'][:110]}", flush=True)
    return _put(self, name, info, evaluation)


_run_stage = CycleMind.run_stage


def run_stage(self, stage):
    for c in self.in_stage(stage):
        stage_of[c.name] = stage
    ran = _run_stage(self, stage)
    if ran:
        events.append(dict(kind="workspace", codelet=max(ran, key=lambda c: c.activation).name, t=len(frames)))
    return ran


ConsaCodelet.step, ConsaCodelet.put, CycleMind.run_stage = step, put, run_stage

st = {"t": 0.0}


def cb(d):
    if d.time - st["t"] >= 1 / 30 - 1e-9:
        st["t"] = d.time
        frames.append((d.time, d.qpos.copy(), cur["codelet"]))


sim.arm.render_cb = cb
frames.append((sim.d.time, sim.d.qpos.copy(), None))

# ------------------------------------------------------------------ one request, one cognitive cycle
from consa.memory import EpisodicMemory  # noqa: E402
memory = EpisodicMemory.load(A.memory) if A.memory and os.path.exists(A.memory) else EpisodicMemory()
if A.memory and not A.quiet:
    print(f"episodic memory: {len(memory)} earlier episode(s) from {A.memory}")
if A.kb == "conceptnet":
    from consa.representation.semantic.conceptnet import load_conceptnet
    net = load_conceptnet()
else:
    net = load_kb(A.kb)
agent = ReferenceAgent(robot=A.robot, net=net, episodic=memory, use_rules=not A.no_rules)
request = dict(utterance=ep["utterance"], time=ep["time"])
if ep.get("wanted"):
    request["wanted"] = ep["wanted"]
t0 = time.time()
res = agent.handle(request, world)
if A.memory:
    memory.save(A.memory)
if not A.quiet:
    print("\n" + stage_report(res))
dec = res["decided_label"]
result = dict(decided=dec, gold=ep.get("wanted"), decision_correct=(dec == ep.get("wanted")) if "wanted" in ep else None,
              decided_by=res["decided_by"], physical=res["outcome"], attempts=res["attempts"],
              task_success=bool(dec == ep.get("wanted") and res["outcome"] == "handed_over"),
              explanation=res["explanation"])
log = dict(robot=A.robot, household="-", i=A.index if not A.text else -1, seed=A.seed, disturb=None,
           episode=dict(ep, gold=ep.get("wanted")), objects=ep["scene"], sim_objs=sim.objs, result=result,
           events=events, frames=frames, stage_of=stage_of, handover=sim.handover.tolist(),
           label_to_name={o["label"]: o["name"] for o in sim.objects()}, stages=res["stages"])
pickle.dump(log, open(A.out, "wb"))
print("RESULT", {k: result[k] for k in ("decided", "gold", "decided_by", "physical", "attempts")},
      f"frames {len(frames)}, events {len(events)}, {time.time() - t0:.1f} s")
