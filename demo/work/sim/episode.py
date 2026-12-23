"""One fetch episode in physics: perceive, plan a grasp, pick, carry to the
hand-over zone, and measure what happened.

Outcome labels, all read from the simulator state:
  not_visible     the target has fewer than 15 pixels in the camera
  no_grasp        no candidate fits the gripper span
  unreachable     inverse kinematics found no pose
  grasp_failed    the object did not rise with the gripper
  dropped         it rose but fell before the hand-over zone
  handed_over     it is held at the hand-over zone
"""
import _gl  # noqa: F401
import numpy as np
import mujoco

import grasp as G
import perception as P
import robot as R
import scene as S


HOME_FRAC = {"ur5": (0.25, 0.0, 0.75), "mybuddy": (0.0, -0.5, 0.6), "baxter": (0.3, 0.0, 0.7)}


class Sim:
    def __init__(self, robot="ur5", labels=("cup", "banana", "phone", "apple"), seed=0,
                 depth_noise_m=0.002, settle=400, disturb=None):
        self.rng = np.random.default_rng(seed)
        self.robot_name = robot
        self.objs = S.sample_objects(self.rng, list(labels), robot)
        self.m = mujoco.MjModel.from_xml_string(S.scene_xml(robot, self.objs))
        self.d = mujoco.MjData(self.m)
        self.arm = R.Arm(self.m, self.d, home_frac=HOME_FRAC[robot])
        self.cam = P.TopCamera(self.m, depth_noise_m=depth_noise_m, rng=self.rng)
        self.arm.step(settle)
        self.table_z = S.TABLE_Z
        self.handover = {"ur5": np.array([0.25, 0.45, S.TABLE_Z + 0.30]),
                         "baxter": np.array([0.25, 0.45, S.TABLE_Z + 0.30]),
                         "mybuddy": np.array([0.08, 0.14, S.TABLE_Z + 0.12])}[robot]
        # Baxter's series-elastic joints are slow in practice; carry at half speed
        self.carry_t = 2.0 if robot == "baxter" else 1.0
        self.approach_h, self.lift_h = (0.05, 0.06) if robot == "mybuddy" else (0.12, 0.15)
        self.disturb = disturb          # None or dict(push_m, friction_scale, mass_scale) applied after perception

    def objects(self):
        return [dict(name=o["name"], label=o["label"]) for o in self.objs]

    def _geom(self, name):
        return self.m.geom(f"{name}_g").id

    def obj_pos(self, name):
        return self.d.xpos[self.m.body(name).id].copy()

    def perceive(self, name):
        rgb, depth, seg = self.cam.capture(self.d)
        mask = seg == self._geom(name)
        pts = self.cam.deproject(self.d, depth, mask)
        return pts, int(mask.sum()), rgb

    def push(self, name, dist):
        """Physically displace the object (simulates a person moving it)."""
        b = self.m.body(name).id
        jadr = self.m.jnt_qposadr[self.m.body_jntadr[b]]
        ang = self.rng.uniform(0, 2 * np.pi)
        self.d.qpos[jadr:jadr + 2] += dist * np.array([np.cos(ang), np.sin(ang)])
        mujoco.mj_forward(self.m, self.d)
        self.arm.step(200)

    def place(self, name, xy):
        """Put an object at table position xy (metres from the robot base) and let it settle."""
        b = self.m.body(name).id
        jadr = self.m.jnt_qposadr[self.m.body_jntadr[b]]
        self.d.qpos[jadr:jadr + 2] = xy
        self.d.qvel[:] = 0
        mujoco.mj_forward(self.m, self.d)
        self.arm.step(200)

    def attempt(self, name, cand=None, speed=1.0, replan=True):
        """Execute one grasp attempt. Returns (outcome, info)."""
        info = {}
        if cand is None or replan:
            pts, npx, _ = self.perceive(name)
            info["pixels"] = npx
            if npx < 15:
                return "not_visible", info
            cands = G.plan_grasps(pts, self.table_z)
            if not cands:
                return "no_grasp", info
            cand = cands[0]
        info["grasp"] = {k: (v.round(4).tolist() if hasattr(v, "round") else v) for k, v in cand.items()}
        info["cand"] = cand
        if self.disturb:                      # only the first attempt is disturbed
            dist, self.disturb = self.disturb, None
            if dist.get("friction_scale"):    # slippery object (property persists for retries)
                self.m.geom_friction[self._geom(name), 0] *= dist["friction_scale"]
            if dist.get("mass_scale"):        # heavier/lighter than it looks
                self.m.body_mass[self.m.body(name).id] *= dist["mass_scale"]
            if dist.get("push_m"):
                self.push(name, dist["push_m"])
        rot = R.rot_from_yaw_down(cand["yaw"])
        above = cand["pos"] + np.array([0, 0, self.approach_h])
        a = self.arm
        a.open_gripper(200)
        if not a.move_pose(above, rot, 1.5 / speed):
            a.go_home()
            return "unreachable", info
        if not a.move_line(cand["pos"], rot, 1.0 / speed):
            a.go_home()
            return "unreachable", info
        a.close_gripper(500)
        z0 = self.obj_pos(name)[2]
        a.move_line(cand["pos"] + np.array([0, 0, self.lift_h]), rot, 1.0 / speed)
        a.step(200)
        z1 = self.obj_pos(name)[2]
        held = (z1 - z0) > 0.5 * self.lift_h and a.pad_contacts(self._geom(name))
        info["lift_mm"] = round(1000 * (z1 - z0), 1)
        info["gap_mm"] = round(1000 * a.finger_gap(), 1)
        if not held:
            a.open_gripper(200)
            a.go_home()
            return "grasp_failed", info
        lift = cand["pos"] + np.array([0, 0, self.lift_h])
        via = np.array([self.handover[0], self.handover[1], lift[2]])
        if not (a.move_line(via, rot, self.carry_t * 2.0 / speed, waypoints=16)
                and a.move_line(self.handover, rot, self.carry_t * 1.0 / speed, waypoints=8)):
            a.move_pose(self.handover, rot, self.carry_t * 3.0 / speed)
        a.step(300)
        held = a.pad_contacts(self._geom(name)) and \
            np.linalg.norm(self.obj_pos(name) - self.arm.d.site_xpos[a.site]) < 0.08
        info["dist_to_tcp_mm"] = round(1000 * float(np.linalg.norm(self.obj_pos(name) - a.d.site_xpos[a.site])), 1)
        a.open_gripper(300)
        a.go_home()
        return ("handed_over" if held else "dropped"), info


SELFCHECK_SCENE = (["book", "remote", "glasses case", "phone"], 23)


def render_selfcheck(tol_mm=3.0, verbose=True):
    """Render one fixed scene and compare the camera's measurements with reference values made in
    the cloud. Stops the run if the camera measures wrongly on this computer (wrong graphics
    driver or settings), so no results are written from a broken camera."""
    ref = {"book": (790, 76.3), "remote": (293, 40.0), "glasses case": (272, 52.3), "phone": (509, 72.6)}
    labels, seed = SELFCHECK_SCENE
    sim = Sim("ur5", labels, seed=seed)
    bad = []
    for o in sim.objects():
        pts, npx, _ = sim.perceive(o["name"])
        c = G.plan_grasps(pts, sim.table_z)
        w = 1000 * min(k["width"] for k in c) if c else float("inf")
        rpx, rw = ref[o["label"]]
        if abs(w - rw) > tol_mm or abs(npx - rpx) > 0.05 * rpx:
            bad.append(f"{o['label']}: {npx} px, {w:.1f} mm (expected about {rpx} px, {rw} mm)")
    if bad:
        raise RuntimeError("Camera self-check failed, results would be wrong on this computer: " + "; ".join(bad))
    if verbose:
        print("camera self-check passed", flush=True)
