"""Render-only 'visual twin': the real robot's published visual meshes follow the
physics run. The physics model (approximate arm) is stepped as in the experiments;
this module only builds a second, never-stepped model for drawing: the same scene
plus the real robot's meshes. Each frame it copies the physics state, hides the
approximate arm links (the physics gripper stays visible), and solves inverse
kinematics so the real arm's flange sits on top of the physics gripper."""
import os, sys, re

_xp = lambda p: os.path.join(os.environ.get("CONSA_HOME", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), p[2:]) if p.startswith("~/") else os.path.expanduser(p)  # package root
import numpy as np, mujoco
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from urdf2mjcf import Conv
from scipy.spatial.transform import Rotation as Rot

A = _xp("~/assets")
SPECS = {
    "ur5": dict(urdf=f"{A}/ur5.urdf", roots=[f"{A}/universal_robot"], flange="tool0", axis=2,
                pos=(-0.08, -0.10, 0.40), yaw=0.0, skip=(), seed=[0, -1.3, 1.6, -1.9, -1.57, 0],
                arm_joints=None, limits={}),
    "baxter": dict(urdf=f"{A}/baxter_common/baxter_description/urdf/baxter.urdf", roots=[f"{A}/baxter_common"],
                   flange="left_hand", axis=2, pos=(-0.164, -0.259, 0.42), yaw=0.0, skip=("right_gripper_base", "left_gripper_base"), seed=None,
                   arm_joints=["left_s0", "left_s1", "left_e0", "left_e1", "left_w0", "left_w1", "left_w2"],
                   rest={"right_s0": 0.3, "right_s1": -0.55, "right_e0": 0.0, "right_e1": 0.75, "right_w0": 0.0, "right_w1": 1.26, "right_w2": 0.0}),
    "mybuddy": dict(urdf=f"{A}/mycobot_ros/mycobot_description/urdf/mybuddy/mybuddy.urdf", roots=[f"{A}/mycobot_ros"],
                    # drawn turned by 180 degrees so the tablet and both arm mounts face the table and the person
                    # (sockets at the back, as on the real robot); the arm on the physics arm's side is then the
                    # right arm. Drawing only: the physics arm is unchanged.
                    flange="link6_R", axis=2, pos=(-0.04, 0.14, 0.40), yaw=3.14159265, skip=(), seed=None,
                    arm_joints=["joint1_R", "joint2_R", "joint3_R", "joint4_R", "joint5_R", "joint6_R"], mesh_scale="auto",
                    rest={"joint2_L": -1.0, "joint3_L": 2.0}),
}
ARM_BODIES = {"base", "shoulder", "upper", "fore", "w1", "w2", "w3", "s0", "s1", "e0", "e1", "w0"}   # physics arm links to hide

def gamma(rgba):
    return [min(1, c ** (1 / 1.8)) for c in rgba[:3]] + [rgba[3]]

class Twin:
    def __init__(self, robot, phys_xml, phys_model, place=None, flange_offset=0.015):
        sp = dict(SPECS[robot]); self.sp = sp; self.robot = robot
        if place: sp.update(place)
        out = _xp(f"~/work/vis/mesh_{robot}")
        urdf = sp["urdf"]
        if sp.get("patch"):          # render-only fixes to the published URDF, written to a copy
            txt = open(urdf).read()
            for a, b in sp["patch"]:
                assert a in txt, a
                txt = txt.replace(a, b)
            urdf = os.path.join(out + "_urdf", os.path.basename(urdf)); os.makedirs(os.path.dirname(urdf), exist_ok=True)
            open(urdf, "w").write(txt)
        c = Conv(urdf, sp["roots"], out, "v_", skip_links=sp["skip"], mesh_scale=sp.get("mesh_scale", 1.0))
        assets, body = c.run()
        body = body.replace(f'<body name="v_{sp["flange"]}"', f'<body name="v_{sp["flange"]}"', 1)
        i = body.index(f'<body name="v_{sp["flange"]}"'); j = body.index(">", i) + 1
        body = body[:j] + '<site name="v_flange" size="0.004"/>' + body[j:]
        q = Rot.from_euler("z", sp.get("yaw") or 0).as_quat()
        p = sp.get("pos") or (0, 0, 0)
        body = body.replace("POS", f"{p[0]} {p[1]} {p[2]}", 1).replace("QUAT", f"{q[3]} {q[0]} {q[1]} {q[2]}", 1)
        xml = phys_xml.replace("</worldbody>", body + "</worldbody>", 1)
        xml = xml.replace("<worldbody>", f"<asset>{assets}</asset><worldbody>", 1) if "<asset>" not in xml else xml.replace("</asset>", assets + "</asset>", 1)
        self.xml = xml
        self.m = mujoco.MjModel.from_xml_string(xml); self.d = mujoco.MjData(self.m)
        self.pm = phys_model
        assert self.m.nq >= phys_model.nq
        # brighten DAE colours (stored linear), hide approximate arm links
        for g in range(self.m.ngeom):
            b = self.m.body(self.m.geom_bodyid[g]).name
            if b.startswith("v_"): self.m.geom_rgba[g] = gamma(self.m.geom_rgba[g])
            elif b in ARM_BODIES: self.m.geom_rgba[g, 3] = 0.0
        vj = [self.m.joint(i).name for i in range(self.m.njnt) if self.m.joint(i).name.startswith("v_")]
        names = sp["arm_joints"] or [n[2:] for n in vj]
        self.jid = [self.m.joint("v_" + n).id for n in names]
        self.qadr = np.array([self.m.jnt_qposadr[j] for j in self.jid]); self.dadr = np.array([self.m.jnt_dofadr[j] for j in self.jid])
        rng = self.m.jnt_range[self.jid]; lim = self.m.jnt_limited[self.jid].astype(bool)
        self.lo = np.where(lim, rng[:, 0], -np.pi * 2); self.hi = np.where(lim, rng[:, 1], np.pi * 2)
        for k, (a, b) in (sp.get("limits") or {}).items(): self.lo[k], self.hi[k] = a, b
        self.qnom = np.array(sp["seed"]) if sp.get("seed") else 0.5 * (self.lo.clip(-3, 3) + self.hi.clip(-3, 3))
        self.site = self.m.site("v_flange").id; self.hand = self.m.body("hand").id
        self.off = flange_offset; self.ax = sp["axis"]
        self.q = None; self.wr = 0.25
        self.err = 0.0
    def target(self):
        R = self.d.xmat[self.hand].reshape(3, 3)
        return self.d.xpos[self.hand] - self.off * R[:, 2], R
    def ik(self, iters=60):
        pt, R = self.target(); z = R[:, 2]; x = R[:, 0]
        q = self.d.qpos[self.qadr].copy()
        jp = np.zeros((3, self.m.nv)); jr = np.zeros((3, self.m.nv))
        for it in range(iters):
            self.d.qpos[self.qadr] = q; mujoco.mj_kinematics(self.m, self.d); mujoco.mj_comPos(self.m, self.d)
            p = self.d.site_xpos[self.site]; S = self.d.site_xmat[self.site].reshape(3, 3)
            ep = pt - p; er = self.wr * np.cross(S[:, self.ax], z)
            if np.linalg.norm(ep) < 2e-4 and np.linalg.norm(er) < 2e-3 * self.wr: break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            J = np.vstack([jp[:, self.dadr], self.wr * jr[:, self.dadr]]); e = np.concatenate([ep, er])
            Jp = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            dq = Jp @ e + (np.eye(len(q)) - Jp @ J) @ (0.05 * (self.qnom - q))
            q = np.clip(q + np.clip(dq, -0.3, 0.3), self.lo, self.hi)
        self.err = float(np.linalg.norm(ep)); self.aerr = float(np.degrees(np.arcsin(min(1, np.linalg.norm(er) / self.wr))))
        return q
    def sync(self, pd):
        nq = self.pm.nq
        self.d.qpos[:nq] = pd.qpos[:nq]
        for jn, v in (self.sp.get("rest") or {}).items(): self.d.qpos[self.m.jnt_qposadr[self.m.joint("v_" + jn).id]] = v
        if self.q is None:
            best = None
            seeds = [self.qnom] + [np.random.default_rng(k).uniform(self.lo.clip(-3, 3), self.hi.clip(-3, 3)) for k in range(60)]
            for s in seeds:
                self.d.qpos[self.qadr] = s; mujoco.mj_kinematics(self.m, self.d)
                q = self.ik(300)
                if best is None or self.err < best[1]: best = (q, self.err)
                if self.err < 1e-3: break
            self.q = best[0]
        self.d.qpos[self.qadr] = self.q
        mujoco.mj_kinematics(self.m, self.d)
        self.q = self.ik()
        self.d.qpos[self.qadr] = self.q
        mujoco.mj_forward(self.m, self.d)
        return self.d
