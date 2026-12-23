"""A9 tabletop exercise scenes and primitives (locate, grasp, place, hand over).

Built on the G2 scene (YCB scans, same arms, gripper and camera). Adds bins and marked slots,
per-scene lighting, and step-level primitives whose results are read from the physics. Each
primitive returns both what the robot can sense (camera, gripper contacts and finger gap) and
the simulator's true state, so the Monitor's step test can be checked against the truth.

Layouts are given as fractions of each robot's reachable table area (assets/reachable_cells.json):
the same exercise layout, scaled to each arm.
"""
import colorsys

import _gl  # noqa: F401
import numpy as np
import mujoco

import episode as E
import perception as P
import robot as R
import scene as S
import scene_ycb as Y

BIN_HALF, BIN_WALL, BIN_H = 0.080, 0.004, 0.022       # 16 cm square bin, 2.2 cm walls
SMALL_BIN_HALF = 0.050                                # myBuddy's bin (10 cm)


def polar_cells(robot):
    c = Y.reachable_cells(robot)
    return c, np.hypot(c[:, 0], c[:, 1]), np.arctan2(c[:, 1], c[:, 0])


def spot(robot, fa, fr):
    """Reachable table point at angle fraction fa and radius fraction fr of the robot's area.
    Angles use the central 70% of the reachable sector; its edges are reachable only at some yaws."""
    c, r, a = polar_cells(robot)
    ta = a.min() + (0.15 + 0.7 * fa) * (a.max() - a.min())
    tr = r.min() + fr * (r.max() - r.min())
    p = np.array([tr * np.cos(ta), tr * np.sin(ta)])
    return c[np.argmin(np.hypot(c[:, 0] - p[0], c[:, 1] - p[1]))].astype(float)


def bin_xml(name, xy, half, rgba):
    x, y = xy
    z0 = S.TABLE_Z
    t, h = BIN_WALL, BIN_H
    g = [f'<geom type="box" pos="{x:.4f} {y:.4f} {z0 + 0.002:.4f}" size="{half:.4f} {half:.4f} 0.002" rgba="{rgba}" contype="1" conaffinity="3"/>']
    for dx, dy, sx, sy in ((half, 0, t, half), (-half, 0, t, half), (0, half, half, t), (0, -half, half, t)):
        g.append(f'<geom type="box" pos="{x + dx:.4f} {y + dy:.4f} {z0 + h / 2:.4f}" size="{sx:.4f} {sy:.4f} {h / 2:.4f}" '
                 f'rgba="{rgba}" contype="1" conaffinity="3"/>')
    return f'<body name="{name}">' + "".join(g) + "</body>"


def slot_xml(name, xy):
    return (f'<body name="{name}"><geom type="cylinder" pos="{xy[0]:.4f} {xy[1]:.4f} {S.TABLE_Z + 0.0005:.4f}" '
            f'size="0.03 0.0005" rgba=".95 .95 .95 1" contype="0" conaffinity="0"/></body>')


class TaskSim(E.Sim):
    """A scene with objects at given table spots, bins and slots."""

    def __init__(self, robot, items, bins=(), slots=(), seed=0, light=True, depth_noise_m=0.002, settle=400):
        """items: list of (label, xy); bins: list of (name, xy); slots: list of (name, xy)."""
        self.rng = np.random.default_rng(seed)
        self.robot_name = robot
        half = SMALL_BIN_HALF if robot == "mybuddy" else BIN_HALF
        self.bin_half = half
        self.objs = []
        for i, (lab, xy) in enumerate(items):
            yaw = self.rng.uniform(-np.pi, np.pi)
            self.objs.append(dict(name=f"obj{i}", label=lab, pos=(xy[0], xy[1], S.TABLE_Z + 0.004),
                                  quat=(np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)), mass=Y.YCB[lab]["mass"],
                                  friction=float(self.rng.uniform(0.6, 1.2)), fits=True))
        xml = Y.scene_xml(robot, self.objs)
        extra = "".join(bin_xml(n, xy, half, ".25 .45 .75 1" if k == 0 else ".85 .55 .2 1")
                        for k, (n, xy) in enumerate(bins))
        extra += "".join(slot_xml(n, xy) for n, xy in slots)
        xml = xml.replace("  </worldbody>", extra + "\n  </worldbody>", 1)
        self.m = mujoco.MjModel.from_xml_string(xml)
        if light:                                      # per-scene lighting, fixed by the seed
            k = self.rng.uniform(0.5, 1.0)
            tint = np.clip(1 + self.rng.uniform(-0.15, 0.15, 3), 0, 1.2)
            self.m.light_diffuse[0] = np.clip(k * tint, 0, 1)
        self.d = mujoco.MjData(self.m)
        self.arm = R.Arm(self.m, self.d, home_frac=E.HOME_FRAC[robot])
        self.cam = P.TopCamera(self.m, depth_noise_m=depth_noise_m, rng=self.rng)
        self.arm.step(settle)
        self.table_z = S.TABLE_Z
        self.handover = {"ur5": np.array([0.25, 0.45, S.TABLE_Z + 0.30]),
                         "baxter": np.array([0.25, 0.45, S.TABLE_Z + 0.30]),
                         "mybuddy": np.array([0.08, 0.14, S.TABLE_Z + 0.12])}[robot]
        self.carry_t = 2.0 if robot == "baxter" else 1.0
        self.approach_h, self.lift_h = (0.05, 0.06) if robot == "mybuddy" else (0.12, 0.15)
        self.disturb = None
        self.bins = dict(bins)
        self.slots = dict(slots)
        self.held = None
        self.t_sim = 0.0
        m, arm = self.m, self.arm

        def pad_contacts(geom_id):
            body = m.geom_bodyid[geom_id]
            pl, pr = m.geom("pad_l").id, m.geom("pad_r").id
            l = r = False
            for c in arm.d.contact[: arm.d.ncon]:
                g = {c.geom1, c.geom2}
                if any(m.geom_bodyid[x] == body for x in g):
                    l |= pl in g
                    r |= pr in g
            return l and r
        arm.pad_contacts = pad_contacts

    # ------------------------------------------------------------------ sensing
    def locate(self, name):
        """Camera only: centroid of the object's mask, pixel count and mean colour (HSV)."""
        rgb, depth, seg = self.cam.capture(self.d)
        mask = seg == self._geom(name)
        n = int(mask.sum())
        if n < 15:
            return dict(seen=False, pixels=n)
        pts = self.cam.deproject(self.d, depth, mask)
        col = rgb[mask].mean(0) / 255.0
        h, s, v = colorsys.rgb_to_hsv(*col)
        return dict(seen=True, pixels=n, xy=np.median(pts[:, :2], 0), points=pts, hue=h * 360, sat=s, val=v)

    def true_xy(self, name):
        return self.obj_pos(name)[:2].copy()

    def in_bin(self, xy, bin_name):
        b = self.bins[bin_name]
        return bool(abs(xy[0] - b[0]) < self.bin_half and abs(xy[1] - b[1]) < self.bin_half)

    def bin_spot(self, bin_name, k):
        """Drop spot for the k-th item put in a bin: the four quarters of the bin (two along y for myBuddy)."""
        b = np.asarray(self.bins[bin_name], float)
        h = 0.45 * self.bin_half
        quarters = [(-h, -h), (-h, h), (h, -h), (h, h)] if self.robot_name != "mybuddy" else [(0, -h), (0, h)]
        return b + np.array(quarters[k % len(quarters)])

    def which_bin(self, xy):
        return next((b for b in self.bins if self.in_bin(xy, b)), None)

    # --------------------------------------------------------------- primitives
    def grasp(self, name, seen):
        """Grasp from a locate() result. Returns (sensed_ok, true_ok, detail)."""
        import grasp as G
        if not seen.get("seen"):
            return False, False, "not_visible"
        cands = G.plan_grasps(seen["points"], self.table_z)
        if not cands:
            return False, False, "no_grasp"
        a = self.arm
        a.open_gripper(200)
        reached = False
        for cand in cands:                              # a parallel gripper can also close at yaw + 180 deg
            for yaw in (cand["yaw"], cand["yaw"] + np.pi):
                rot = R.rot_from_yaw_down(yaw)
                if a.move_pose(cand["pos"] + np.array([0, 0, self.approach_h]), rot, 1.5) and \
                        a.move_line(cand["pos"], rot, 1.0):
                    reached = True
                    break
            if reached:
                break
        if not reached:
            a.go_home()
            return False, False, "unreachable"
        a.close_gripper(500)
        z0 = self.obj_pos(name)[2]
        a.move_line(cand["pos"] + np.array([0, 0, self.lift_h]), rot, 1.0)
        a.step(200)
        true_ok = (self.obj_pos(name)[2] - z0) > 0.5 * self.lift_h
        sensed_ok = a.pad_contacts(self._geom(name)) and a.finger_gap() > 0.003 + 0.012   # pads apart = something held
        self._rot = rot
        self._grasp_dz = float(cand["pos"][2] - self.table_z)     # TCP height above the object's base
        self.held = name if sensed_ok else None
        if not sensed_ok:
            a.open_gripper(200)
            a.go_home()
        return bool(sensed_ok), bool(true_ok), "held" if true_ok else "grasp_failed"

    def place(self, name, xy, drop_h=0.012):
        """Carry the held object over xy, lower it until its base is drop_h above the bin floor,
        open, retreat. Returns (sensed_xy, true_xy, reached)."""
        a = self.arm
        rot = getattr(self, "_rot", R.rot_from_yaw_down(0.0))
        top = max(a.d.site_xpos[a.site][2], self.table_z + BIN_H + 0.01 + getattr(self, '_grasp_dz', 0.03) + 0.02)
        ok = a.move_line(np.array([xy[0], xy[1], top]), rot, self.carry_t * 2.0, waypoints=16)
        if ok:
            a.move_line(np.array([xy[0], xy[1], self.table_z + 0.004 + drop_h + getattr(self, '_grasp_dz', 0.03)]), rot, 1.0)
        a.open_gripper(300)
        a.step(300)
        a.move_line(a.d.site_xpos[a.site] + np.array([0, 0, 0.06]), rot, 0.6)
        a.go_home()
        self.held = None
        seen = self.locate(name)
        return (seen["xy"] if seen.get("seen") else None), self.true_xy(name), bool(ok)
