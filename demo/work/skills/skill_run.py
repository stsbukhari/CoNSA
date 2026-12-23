"""Run one multi-step skill (demo_skills.json, or a local skill file) on the physics with a small
CoNSA mind, and log it for skill_video.py.

One general runner for every skill: a skill is a list of steps built from a few primitives
(put = locate + grasp + place, press, hand_over, drawn). Each step is one cycle of a CoNSA mind
(core/mind.py) with four codelets, as in the A9 tabletop exercises:
  Perceive (remember)  camera locate of the step's item
  Rules    (apply)     X1_reach, X2_hand_empty on the percept
  Execute  (apply)     runs the step's primitive on the physics
  Monitor  (analyze)   step test from the robot's own sensing; one re-locate and retry on a failure
Outcomes come from the physics. A 'drawn' step changes nothing in the physics: it only marks
an effect (a liquid, a motor) that the video draws and labels as drawn.

  python skill_run.py --skill set_the_table --robot ur5 --seed 0 --out table.pkl
  python skill_run.py --list
"""
import argparse
import json
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl"); os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
sys.path.insert(0, os.path.join(HERE, "..", "sim")); sys.path.insert(0, HERE)
import numpy as np                    # noqa: E402
import tasks as T                     # noqa: E402  (imports _gl before mujoco)
import scene_ycb as Y                 # noqa: E402
from consa.core.entities import ConsaCodelet, CycleMind   # noqa: E402  (the toolkit core)

# demo-only objects (tools/make_demo_objects.py), added to the object table of this copy only
for _d in sorted(os.listdir(Y.ASSETS)):
    _f = os.path.join(Y.ASSETS, _d, "asset.json")
    _a = json.load(open(_f)) if os.path.exists(_f) else {}
    if _a.get("demo_only"):
        Y.YCB.setdefault(_d.replace("_", " "), dict(ycb=_a["ycb"], cls=_a["cls"], mass=_a["mass"], width_mm=_a["width_mm"]))

# demo_skills.json, plus any *.json skill file you put in local_skills/ (not part of the repository)
_LOCAL = os.path.join(HERE, "local_skills")
SKILL_FILES = [os.path.join(HERE, "demo_skills.json")] + (sorted(os.path.join(_LOCAL, f) for f in os.listdir(_LOCAL) if f.endswith(".json")) if os.path.isdir(_LOCAL) else [])


def load_skills():
    out = {}
    for f in SKILL_FILES:
        if os.path.exists(f):
            for s in json.load(open(f, encoding="utf-8"))["skills"]:
                s["_file"] = os.path.basename(f)
                out[s["name"]] = s
    return out


def reach_ok(sim, xy):
    import exercises as EX
    return not EX.out_of_reach(sim, xy)


# ------------------------------------------------------------------------------ fixture looks
LOOK = {}          # fixture name -> dict(shape=square|round, wall=m, rgba="r g b a"); set by build()
_bin_xml = T.bin_xml


def bin_xml(name, xy, half, rgba):
    """Bins as containers of different looks: square box (A9), round bowl, pot, pan or plate."""
    lk = LOOK.get(name, {})
    col, h, t = lk.get("rgba", rgba), lk.get("wall", T.BIN_H), T.BIN_WALL
    if lk.get("shape", "square") == "square":
        return _bin_xml(name, xy, half, col).replace(f"{T.BIN_H / 2:.4f}\"", f"{h / 2:.4f}\"").replace(f"{S_TZ() + T.BIN_H / 2:.4f}", f"{S_TZ() + h / 2:.4f}")
    x, y = xy
    z0, n = S_TZ(), 36
    g = [f'<geom type="cylinder" pos="{x:.4f} {y:.4f} {z0 + 0.002:.4f}" size="{half:.4f} 0.002" rgba="{col}" contype="1" conaffinity="3"/>']
    seg = half * np.tan(np.pi / n) + 0.5 * t
    for i in range(n):
        a = 2 * np.pi * i / n
        g.append(f'<geom type="box" pos="{x + half * np.cos(a):.4f} {y + half * np.sin(a):.4f} {z0 + h / 2:.4f}" size="{t:.4f} {seg:.4f} {h / 2:.4f}" '
                 f'euler="0 0 {np.degrees(a):.2f}" rgba="{col}" contype="1" conaffinity="3"/>')
    return f'<body name="{name}">' + "".join(g) + "</body>"


def S_TZ():
    return T.S.TABLE_Z


T.bin_xml = bin_xml


def wall_h(name):
    return LOOK.get(name, {}).get("wall", T.BIN_H)


# ------------------------------------------------------------------------------ scene
def for_robot(skill, robot):
    """The skill as this arm runs it: a per-robot override (objects, exact positions, skipped steps)."""
    o = skill.get("per_robot", {}).get(robot)
    if not o:
        return skill
    s = dict(skill, objects=o.get("objects", skill["objects"]), xy=o.get("xy"), robot_note=o.get("why", ""))
    s["steps"] = [st for k, st in enumerate(skill["steps"]) if k not in o.get("skip_steps", [])]
    if "plan" in o:
        s["dialogue"] = dict(skill["dialogue"], plan=o["plan"])
    return s


def build(skill, robot, seed):
    rng = np.random.default_rng(seed)
    roles = {r: str(rng.choice(c)) for r, c in skill["objects"].items()}
    names = list(roles)
    xy = skill.get("xy") or {}
    at = lambda n, frac: np.asarray(xy[n], float) if n in xy else T.spot(robot, *frac)
    items = [(roles[r], at(r, skill["layout"].get(r))) for r in names]
    bins = [(f["name"], at(f["name"], f["at"])) for f in skill["fixtures"] if f["kind"] == "bin"]
    slots = [(f["name"], at(f["name"], f["at"])) for f in skill["fixtures"] if f["kind"] == "slot"]
    points = {f["name"]: at(f["name"], f["at"]) for f in skill["fixtures"] if f["kind"] == "point"}
    LOOK.clear()
    LOOK.update({f["name"]: f["look"] for f in skill["fixtures"] if f.get("look")})
    sim = T.TaskSim(robot, items, bins=bins, slots=slots, seed=seed)
    sim.points = points
    role_obj = {r: f"obj{k}" for k, r in enumerate(names)}
    return sim, roles, role_obj


# ------------------------------------------------------------------------------ log
BUTTON_TOP = {"ur5": 0.060, "baxter": 0.060, "mybuddy": 0.035}   # drawn button housing height (m); the press stops 12 mm above it
EVENTS, FRAMES, CUR = [], [], {"codelet": None, "step": None}


def record(sim):
    st = {"t": -1.0}

    def cb(d):
        if d.time - st["t"] >= 1 / 30 - 1e-9:
            st["t"] = d.time
            FRAMES.append((d.time, d.qpos.copy(), CUR["codelet"], CUR["step"]))
    sim.arm.render_cb = cb
    cb(sim.d)


def ev(**k):
    k["t"] = len(FRAMES)
    EVENTS.append(k)


# ------------------------------------------------------------------------------ codelets
class Perceive(ConsaCodelet):          # remember: where is the item
    reads, writes = ("step",), ("percept",)

    def calculate_activation(self):
        st = self.get("step")
        self.activation = 1.0 if st and st["do"] in ("put", "hand_over", "pour", "stir") and not st.get("holding") else 0.0

    def proc(self):
        st = self.get("step")
        seen = self.R.sim.locate(st["obj"])
        ev(kind="locate", step=st["k"], item=st["label"], seen=bool(seen.get("seen")), pixels=int(seen.get("pixels", 0)))
        self.put("percept", seen)


class Rules(ConsaCodelet):             # apply (before Execute): reach and empty hand
    reads, writes = ("step", "percept"), ("facts",)

    def calculate_activation(self):
        st = self.get("step")
        self.activation = 1.0 if st and st["do"] in ("put", "hand_over", "press", "pour", "stir") else 0.0

    def proc(self):
        st, seen, facts = self.get("step"), self.get("percept") or {}, []
        xy = seen.get("xy") if st["do"] != "press" else self.R.sim.points[st["at"]]
        if xy is not None and not reach_ok(self.R.sim, xy):
            facts.append("X1_reach")
        if self.R.sim.held and not st.get("holding"):
            facts.append("X2_hand_empty")
        ev(kind="rules", step=st["k"], fired=facts)
        self.put("facts", facts)


class Execute(ConsaCodelet):           # apply: the step's primitive on the physics
    reads, writes = ("step", "percept", "facts"), ("result",)

    def proc(self):
        st, R = self.get("step"), self.R
        if st is None:
            return
        facts = self.get("facts") or []
        if "X2_hand_empty" in facts:
            R.sim.arm.open_gripper(200); R.sim.held = None
        if "X1_reach" in facts:
            self.put("result", dict(step=st["do"], ok=False, detail="refused: out of reach (rule X1_reach)", refused=True))
            return
        self.put("result", R.do(st, self.get("percept") or {}))


class Monitor(ConsaCodelet):           # analyze: the step test
    reads, writes = ("result",), ("monitor",)

    def proc(self):
        res = self.get("result")
        self.put("monitor", None if res is None or res.get("refused") else dict(failed=not res["ok"]))


class Runner:
    def __init__(self, sim, roles, role_obj):
        self.sim, self.roles, self.role_obj = sim, roles, role_obj

    def place(self, name, xy, drop_h=0.012, wall=None, base=0.0):
        """TaskSim.place with one addition: if the straight carry line is refused (a joint jump, for
        example when myBuddy crosses from one side of its table to the other), carry with a joint
        move instead. Returns (sensed_xy, true_xy, reached)."""
        s, a = self.sim, self.sim.arm
        rot = getattr(s, "_rot", T.R.rot_from_yaw_down(0.0))
        dz = getattr(s, "_grasp_dz", 0.03)
        top = max(a.d.site_xpos[a.site][2], s.table_z + max(wall or T.BIN_H, base) + 0.01 + dz + 0.02)
        goal = np.array([xy[0], xy[1], top])
        ok = a.move_line(goal, rot, s.carry_t * 2.0, waypoints=16) or a.move_pose(goal, rot, s.carry_t * 3.0)
        if not ok:                       # turn the wrist: the held item may be put down at another yaw
            yaw0 = float(np.arctan2(rot[1, 0], rot[0, 0]))
            for dy in (np.pi, np.pi / 2, -np.pi / 2, np.pi / 4, -np.pi / 4, 3 * np.pi / 4, -3 * np.pi / 4):
                r2 = T.R.rot_from_yaw_down(yaw0 + dy)
                if a.ik(goal, r2)[1] and a.move_pose(goal, r2, s.carry_t * 3.0):
                    rot, ok = r2, True
                    break
        if ok:
            a.move_line(np.array([xy[0], xy[1], s.table_z + 0.004 + drop_h + base + dz]), rot, 1.0)
        a.open_gripper(300)
        a.step(300)
        a.move_line(a.d.site_xpos[a.site] + np.array([0, 0, 0.06]), rot, 0.6)
        a.go_home()
        s.held = None
        seen = s.locate(name)
        return (seen["xy"] if seen.get("seen") else None), s.true_xy(name), bool(ok)

    def target_xy(self, name):
        """Where a pour or stir goes: a fixture's centre, or an item located by the camera."""
        s = self.sim
        if name in s.bins:
            return np.asarray(s.bins[name], float), wall_h(name)
        if name in s.slots:
            return np.asarray(s.slots[name], float), 0.0
        obj = self.role_obj[name]
        seen = s.locate(obj)
        ev(kind="locate", step=CUR["step"], item=self.roles[name], seen=bool(seen.get("seen")), pixels=int(seen.get("pixels", 0)))
        xy = seen["xy"] if seen.get("seen") else s.true_xy(obj)
        return np.asarray(xy, float), Y.asset_info(self.roles[name])["extents_m"][2]

    def _take(self, st, seen):
        s = self.sim
        if s.held == st["obj"]:
            return True, ""
        ok, true, det = s.grasp(st["obj"], seen)
        ev(kind="grasp", step=st["k"], ok=bool(ok), true=bool(true), detail=det)
        return bool(ok), det

    def _put_back(self, st, home):
        """Put the held item back where it was picked up."""
        sxy, txy, reached = self.place(st["obj"], home, wall=0.0)
        return reached

    def pour(self, st, seen):
        """Grasp a container, carry it beside the target, tilt it, hold, turn it upright, put it back.
        The tilt and hold are physics; what flows (a liquid or a powder) is drawn."""
        s, a = self.sim, self.sim.arm
        home = s.true_xy(st["obj"]).copy()
        ok, det = self._take(st, seen)
        if not ok:
            return dict(step="grasp", ok=False, detail=det)
        txy, th = self.target_xy(st["into"])
        p = a.d.site_xpos[a.site].copy()
        rot0 = s._rot
        # tip along the fingers' closing direction, so the item turns with the pads and not about them
        xh = np.array([rot0[0, 0], rot0[1, 0]]); xh /= np.linalg.norm(xh) + 1e-9
        d = xh if float(xh @ (txy - p[:2])) > 0 else -xh
        item_h = Y.asset_info(st["label"])["extents_m"][2]
        off = 0.035 if s.robot_name == "mybuddy" else 0.05
        lift = (0.03 if s.robot_name == "mybuddy" else 0.06)
        above = np.array([txy[0] - d[0] * off, txy[1] - d[1] * off, s.table_z + th + item_h + lift])
        reached = a.move_line(above, rot0, s.carry_t * 2.0, waypoints=16) or a.move_pose(above, rot0, s.carry_t * 3.0)
        if not reached:
            yaw0 = float(np.arctan2(rot0[1, 0], rot0[0, 0]))
            for dy in (np.pi, np.pi / 2, -np.pi / 2):
                r2 = T.R.rot_from_yaw_down(yaw0 + dy)
                if a.ik(above, r2)[1] and a.move_pose(above, r2, s.carry_t * 3.0):
                    rot0, reached = r2, True
                    break
        tilt_done = 0.0
        if reached:
            axis = np.array([-d[1], d[0], 0.0])          # tip the top of the item toward the target
            for ang in (np.radians(55), np.radians(45), np.radians(70)):
                c, si = np.cos(ang), np.sin(ang)
                K_ = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
                Rt = np.eye(3) + si * K_ + (1 - c) * K_ @ K_
                if a.move_pose(above, Rt @ rot0, 1.5):
                    tilt_done = float(np.degrees(ang))
                    break
        held = bool(a.pad_contacts(s._geom(st["obj"])))
        ok = bool(reached and tilt_done > 0 and held)
        ev(kind="pour", step=st["k"], ok=ok, tilt_deg=round(tilt_done), held=held)
        if ok:                           # hold the tilt; the pour lasts only while the pads still hold the item
            ev(kind="fx_start", step=st["k"], fx=st.get("fx", []))
            n_ = int(st.get("secs", 2.0) / s.m.opt.timestep)
            for _ in range(0, n_, 50):
                a.step(50)
                if not a.pad_contacts(s._geom(st["obj"])):
                    ok = held = False
                    break
            ev(kind="fx_end", step=st["k"])
            ev(kind="pour_hold", step=st["k"], ok=ok)
        a.move_pose(above, rot0, 1.2)
        s._rot = rot0
        if a.pad_contacts(s._geom(st["obj"])):
            self._put_back(st, home)
        else:
            a.open_gripper(200); a.go_home(); s.held = None
        detail = f"tilted {tilt_done:.0f} degrees over the {self.roles.get(st['into'], st['into']).replace('_', ' ')}" if ok else \
            ("could not reach above the target" if not reached else "could not tilt" if not tilt_done else "slipped while pouring")
        return dict(step="pour", ok=ok, detail=detail)

    def stir(self, st, seen):
        """Grasp the spoon, move it in small circles just above the target, put it back.
        The circles are physics; the stirred drink is drawn."""
        s, a = self.sim, self.sim.arm
        home = s.true_xy(st["obj"]).copy()
        ok, det = self._take(st, seen)
        if not ok:
            return dict(step="grasp", ok=False, detail=det)
        txy, th = self.target_xy(st["into"])
        rot = s._rot
        z = s.table_z + th + (0.02 if s.robot_name == "mybuddy" else 0.03) + s._grasp_dz
        c0 = np.array([txy[0], txy[1], z])
        reached = a.move_line(c0, rot, s.carry_t * 2.0, waypoints=16) or a.move_pose(c0, rot, s.carry_t * 3.0)
        r = 0.010 if s.robot_name == "mybuddy" else 0.015
        laps = 0
        if reached:
            ev(kind="fx_start", step=st["k"], fx=st.get("fx", []))
            for lap in range(3):
                good = True
                for i in range(1, 9):
                    ang = 2 * np.pi * i / 8
                    good &= a.move_line(c0 + np.array([r * np.cos(ang), r * np.sin(ang), 0]), rot, 0.18, waypoints=2)
                laps += int(good)
            ev(kind="fx_end", step=st["k"])
        held = bool(a.pad_contacts(s._geom(st["obj"])))
        ok = bool(reached and laps >= 2 and held)
        ev(kind="stir", step=st["k"], ok=ok, laps=laps)
        a.move_line(c0 + np.array([0, 0, 0.04]), rot, 0.6)
        if held:
            self._put_back(st, home if not st.get("rest") else np.asarray(s.slots[st["rest"]], float))
        else:
            a.open_gripper(200); a.go_home(); s.held = None
        return dict(step="stir", ok=ok, detail=f"{laps} circles over the {self.roles.get(st['into'], st['into']).replace('_', ' ')}" if ok else "could not stir")

    def do(self, st, seen):
        s, a = self.sim, self.sim.arm
        if st["do"] == "put":
            if not st.get("holding"):
                ok, true, det = s.grasp(st["obj"], seen)
                ev(kind="grasp", step=st["k"], ok=bool(ok), true=bool(true), detail=det)
                if not ok:
                    return dict(step="grasp", ok=False, detail=det)
            tgt = st["to"]
            base = 0.0
            if tgt in s.bins and st.get("stack"):        # build a pile in the middle (sandwich, burger, pizza)
                xy = np.asarray(s.bins[tgt], float)
                base = sum(self.heights.get(o, 0.0) for o in self.stack.get(tgt, []))
            elif tgt in s.bins:
                k = sum(1 for p in self.placed if p == tgt)
                xy = s.bin_spot(tgt, k)
            else:
                xy = s.slots[tgt]
            sxy, txy, reached = self.place(st["obj"], xy, wall=wall_h(tgt) if tgt in s.bins else 0.0, base=base)
            if st.get("stack"):
                self.stack.setdefault(tgt, []).append(st["obj"])
            import exercises as EX
            ok, true = EX.in_target(s, sxy, tgt), EX.in_target(s, txy, tgt)
            if ok:
                self.placed.append(tgt)
            ev(kind="place", step=st["k"], ok=bool(ok), true=bool(true), d_mm=round(1000 * float(np.hypot(*(txy - xy))), 1))
            return dict(step="place", ok=bool(ok), detail="in target" if ok else "not in target")
        if st["do"] == "press":
            xy = s.points[st["at"]]
            rot = T.R.rot_from_yaw_down(0.0)
            a.close_gripper(200)
            top = np.array([xy[0], xy[1], s.table_z + s.approach_h + 0.03])
            ok = a.move_pose(top, rot, 1.5)
            tip = np.array([xy[0], xy[1], s.table_z + BUTTON_TOP[s.robot_name] + 0.012])
            if ok:
                ok = a.move_line(tip, rot, 0.8)
            err = float(np.linalg.norm(a.d.site_xpos[a.site] - tip))
            ok = bool(ok and err < 0.015)
            ev(kind="press", step=st["k"], ok=ok, err_mm=round(1000 * err, 1))
            a.step(150)
            a.move_line(top, rot, 0.6)
            a.open_gripper(150)
            a.go_home()
            return dict(step="press", ok=ok, detail=f"tip {1000 * err:.0f} mm from the button")
        if st["do"] == "hand_over":
            if not s.held:
                ok, true, det = s.grasp(st["obj"], seen)
                ev(kind="grasp", step=st["k"], ok=bool(ok), true=bool(true), detail=det)
                if not ok:
                    return dict(step="grasp", ok=False, detail=det)
            rot = getattr(s, "_rot", T.R.rot_from_yaw_down(0.0))
            p = a.d.site_xpos[a.site].copy()
            via = np.array([s.handover[0], s.handover[1], max(p[2], s.handover[2])])
            if not (a.move_line(via, rot, s.carry_t * 2.0, waypoints=16) and a.move_line(s.handover, rot, s.carry_t, waypoints=8)):
                a.move_pose(s.handover, rot, s.carry_t * 3.0)
            a.step(300)
            g = s._geom(st["obj"])
            held = bool(a.pad_contacts(g) and np.linalg.norm(s.obj_pos(st["obj"]) - a.d.site_xpos[a.site]) < 0.08)
            ev(kind="hand_over", step=st["k"], ok=held)
            return dict(step="hand_over", ok=held, detail="held at the hand-over point" if held else "dropped on the way")
        if st["do"] == "pour":
            return self.pour(st, seen)
        if st["do"] == "stir":
            return self.stir(st, seen)
        if st["do"] == "drawn":
            n = int(st.get("secs", 3.0) / s.m.opt.timestep)
            ev(kind="drawn", step=st["k"], effect=st.get("effect"), item=st.get("label"), start=len(FRAMES), secs=st.get("secs", 3.0))
            ev(kind="fx_start", step=st["k"], fx=st.get("fx", []))
            s.arm.step(n)                    # time passes; nothing is moved
            ev(kind="fx_end", step=st["k"])
            ev(kind="drawn_end", step=st["k"], end=len(FRAMES))
            return dict(step="drawn", ok=True, detail="drawn only")
        raise ValueError(st["do"])


MYBUDDY_NOTE = ("myBuddy 280 reaches only two small table patches (about 8 x 10 cm each, on its left and right), "
                "so only skills with a myBuddy layout run on it")


def available(skill, robot):
    return robot != "mybuddy" or "mybuddy" in skill.get("per_robot", {})


def run(skill, robot, seed, out=None, quiet=False):
    if not available(skill, robot):
        raise SystemExit(f"'{skill['name']}' has no layout for myBuddy: {MYBUDDY_NOTE}. Please choose UR5 or Baxter.")
    del EVENTS[:], FRAMES[:]
    skill = for_robot(skill, robot)
    sim, roles, role_obj = build(skill, robot, seed)
    record(sim)
    R = Runner(sim, roles, role_obj); R.placed = []; R.stack = {}
    R.heights = {o: Y.asset_info(roles[r])["extents_m"][2] for r, o in role_obj.items()}
    mind = CycleMind(["step", "percept", "facts", "result", "monitor"])
    stage = {}
    for cls, grp in ((Perceive, "remember"), (Rules, "apply"), (Execute, "apply"), (Monitor, "analyze")):
        c = mind.add(cls(mind), grp); c.R = R; stage[c.name] = grp
    status = []
    for k, step in enumerate(skill["steps"]):
        st = dict(step, k=k)
        if "item" in st:
            st["label"], st["obj"] = roles[st["item"]], role_obj[st["item"]]
        tries, res = 0, None
        while True:
            tries += 1
            CUR["step"] = k
            for nm in ("percept", "facts", "result", "monitor"):
                mind.mo(nm).set_info(None)
            mind.mo("step").set_info(st)
            ev(kind="step_start", step=k, attempt=tries)
            _cycle_logged(mind)
            res, mon = mind.read("result") or {}, mind.read("monitor")
            ev(kind="step_end", step=k, attempt=tries, ok=bool(res.get("ok")), detail=res.get("detail", ""))
            if not quiet:
                print(f"step {k + 1} {st['do']:9s} {st.get('label', st.get('at', '')):12s} try {tries}: "
                      f"{'ok' if res.get('ok') else 'FAILED'} ({res.get('detail', '')})", flush=True)
            if res.get("ok") or res.get("refused") or tries >= 2:
                break
            if res.get("step") == "place":            # item is not in the target: pick it up again
                st = dict(st, holding=False)
        status.append(dict(k=k, do=st["do"], ok=bool(res.get("ok")), tries=tries, detail=res.get("detail", "")))
        if not res.get("ok"):
            break                                     # a failed step stops the skill
    done = len(status) == len(skill["steps"]) and all(s["ok"] for s in status)
    log = dict(kind="skill", skill=skill, robot=robot, seed=seed, roles=roles, role_obj=role_obj,
               sim_objs=sim.objs, bins={k: np.asarray(v).tolist() for k, v in sim.bins.items()},
               slots={k: np.asarray(v).tolist() for k, v in sim.slots.items()},
               points={k: np.asarray(v).tolist() for k, v in sim.points.items()},
               bin_half=sim.bin_half, look=dict(LOOK), handover=sim.handover.tolist(), xml=sim._xml if hasattr(sim, "_xml") else None,
               events=EVENTS[:], frames=FRAMES[:], status=status, complete=done)
    if out:
        pickle.dump(log, open(out, "wb"))
    if not quiet:
        print("RESULT", "complete" if done else "stopped", [(s["do"], s["ok"]) for s in status], "frames", len(FRAMES))
    return log


def _cycle_logged(mind):
    """mind.cycle(), with the running codelet's name kept for the frame log."""
    orig = {}
    for _g, c in mind.codelets:
        orig[c] = c.step

        def wrapped(c=c, f=orig[c], _g=_g):
            CUR["codelet"] = c.name
            ran = f()
            ev(kind="codelet", codelet=c.name, stage=_g, ran=bool(ran))
            return ran
        c.step = wrapped
    try:
        mind.cycle()
    finally:
        for c, f in orig.items():
            c.step = f
        CUR["codelet"] = None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skill", default="set_the_table"); ap.add_argument("--robot", default="ur5")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="skill.pkl")
    ap.add_argument("--list", action="store_true"); ap.add_argument("--quiet", action="store_true")
    A = ap.parse_args()
    S = load_skills()
    if A.list:
        for n, s in S.items():
            print(f"{n:24s} {s['title']}  [{s['_file']}]" + ("" if available(s, "mybuddy") else "  (UR5 and Baxter only)"))
        sys.exit(0)
    run(S[A.skill], A.robot, A.seed, A.out, A.quiet)
