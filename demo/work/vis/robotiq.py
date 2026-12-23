"""Robotiq 2F-85 visual gripper for the render model (meshes and kinematics from
MuJoCo Menagerie, robotiq_2f85, BSD licence). Render only: it is posed every frame
so that its silicone pads sit on the physics pads, with the same opening.

The 4-bar linkage is solved once by simulating the Menagerie model at a range of
openings; the joint angles are stored in a lookup table indexed by pad gap.
"""
import os, re

_xp = lambda p: os.path.join(os.environ.get("CONSA_HOME", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), p[2:]) if p.startswith("~/") else os.path.expanduser(p)  # package root
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as Rot

D = _xp("~/assets/mujoco_menagerie/robotiq_2f85")
JOINTS = ["right_driver_joint", "right_coupler_joint", "right_spring_link_joint", "right_follower_joint",
          "left_driver_joint", "left_coupler_joint", "left_spring_link_joint", "left_follower_joint"]
PAD_HALF = 0.004      # pad_box half thickness


def _lut():
    m = mujoco.MjModel.from_xml_path(f"{D}/2f85.xml"); d = mujoco.MjData(m)
    m.opt.gravity[:] = 0
    jq = [m.jnt_qposadr[m.joint(j).id] for j in JOINTS]
    rows = []
    for c in np.linspace(0, 255, 52):
        d.ctrl[0] = c
        for _ in range(1500):
            mujoco.mj_step(m, d)
        pr = d.geom_xpos[m.geom("right_pad1").id]; pl = d.geom_xpos[m.geom("left_pad1").id]
        Rr = d.geom_xmat[m.geom("right_pad1").id].reshape(3, 3)
        mid = (d.xpos[m.body("right_pad").id] + d.xpos[m.body("left_pad").id]) / 2
        cen = (pr + pl) / 2
        gap = np.linalg.norm(pr - pl) - 2 * PAD_HALF
        rows.append((gap, d.qpos[jq].copy(), cen.copy(), (pr - pl) / np.linalg.norm(pr - pl)))
    rows.sort(key=lambda r: r[0])
    return rows


class Robotiq:
    def __init__(self, prefix="rq_"):
        cache = _xp("~/work/vis/robotiq_lut.npz")
        if os.path.exists(cache):
            z = np.load(cache); self.gaps, self.q, self.cen, self.ax = z["gaps"], z["q"], z["cen"], z["ax"]
        else:
            rows = _lut()
            self.gaps = np.array([r[0] for r in rows]); self.q = np.array([r[1] for r in rows])
            self.cen = np.array([r[2] for r in rows]); self.ax = np.array([r[3] for r in rows])
            np.savez(cache, gaps=self.gaps, q=self.q, cen=self.cen, ax=self.ax)
        self.p = prefix

    def xml(self):
        """(assets, body) strings; body is a mocap root named rq_mocap."""
        s = open(f"{D}/2f85.xml").read()
        assets = re.search(r"<asset>(.*?)</asset>", s, re.S).group(1)
        assets = re.sub(r'<mesh class="2f85" file="([^"]+)\.stl"/>',
                        lambda mm: f'<mesh name="{self.p}{mm.group(1)}" file="{D}/assets/{mm.group(1)}.stl" scale="0.001 0.001 0.001"/>', assets)
        assets = re.sub(r'<material name="(\w+)" rgba="([^"]+)"/>', lambda mm: f'<material name="{self.p}{mm.group(1)}" rgba="{mm.group(2)}" specular="0.4" shininess="0.5"/>', assets)
        wb = re.search(r"<worldbody>(.*)</worldbody>", s, re.S).group(1)
        wb = re.sub(r"<inertial[^>]*/>", "", wb, flags=re.S)
        wb = re.sub(r'<geom class="collision"[^>]*/>', "", wb)
        wb = re.sub(r'<geom class="pad_box\d"[^>]*/>', "", wb)
        wb = re.sub(r'<site [^>]*/>', "", wb)
        wb = re.sub(r'<geom class="visual" mesh="(\w+)"( material="(\w+)")?/>',
                    lambda mm: f'<geom type="mesh" contype="0" conaffinity="0" mesh="{self.p}{mm.group(1)}" material="{self.p}{mm.group(3) or "metal"}"/>', wb)
        wb = re.sub(r'<joint name="(\w+)" class="\w+"/>', lambda mm: f'<joint name="{self.p}{mm.group(1)}" axis="1 0 0" limited="false"/>', wb)
        wb = re.sub(r'<body name="(\w+)"', lambda mm: f'<body name="{self.p}{mm.group(1)}"', wb)
        wb = wb.replace('childclass="2f85"', "")
        body = f'<body name="{self.p}mocap" mocap="true">{wb}</body>'
        # silicone darker, pads metal-grey
        return assets, body

    def bind(self, m):
        self.qadr = np.array([m.jnt_qposadr[m.joint(self.p + j).id] for j in JOINTS])
        self.mocap = m.body(self.p + "mocap").mocapid[0]

    def state(self, gap):
        g = float(np.clip(gap, self.gaps[0], self.gaps[-1]))
        k = np.searchsorted(self.gaps, g).clip(1, len(self.gaps) - 1); a = (g - self.gaps[k - 1]) / max(self.gaps[k] - self.gaps[k - 1], 1e-9)
        lerp = lambda X: (1 - a) * X[k - 1] + a * X[k]
        ax = lerp(self.ax); return lerp(self.q), lerp(self.cen), ax / np.linalg.norm(ax)

    def place(self, d, pad_mid_world, approach, close_axis, gap):
        """pose the gripper: silicone-pad centre at pad_mid_world, mount z along approach,
        closing direction along close_axis. Returns the mount origin (the arm flange point)."""
        q, cen, ax = self.state(gap)
        z = approach / np.linalg.norm(approach)
        x = close_axis - z * (close_axis @ z); x /= np.linalg.norm(x)
        Rw = np.stack([x, np.cross(z, x), z], 1)              # world frame wanted
        # in the mount frame: closing axis is `ax`, approach is +z
        zl = np.array([0, 0, 1.0]); xl = ax - zl * (ax @ zl); xl /= np.linalg.norm(xl)
        Rl = np.stack([xl, np.cross(zl, xl), zl], 1)
        R = Rw @ Rl.T
        pos = pad_mid_world - R @ cen
        qq = Rot.from_matrix(R).as_quat()
        d.mocap_pos[self.mocap] = pos; d.mocap_quat[self.mocap] = [qq[3], qq[0], qq[1], qq[2]]
        d.qpos[self.qadr] = q
        return pos, R
