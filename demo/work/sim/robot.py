"""Physics-driven arm control: inverse kinematics, motion, gripper, grasp check.

Every outcome here comes from MuJoCo contact dynamics: whether an object rises
with the gripper depends on its mass, friction, shape and the grasp pose.
Nothing is decided by a preset probability.
"""
import _gl  # noqa: F401
import mujoco
import numpy as np

ARM_J = ["j1", "j2", "j3", "j4", "j5", "j6"]
HOME = np.array([0.0, -0.6, 1.6, 0.6, 0.0, 0.0])


def names_b(model):
    return [model.body(i).name for i in range(model.nbody)]


def rot_from_yaw_down(yaw):
    """Gripper pointing down, fingers closing along world direction `yaw`."""
    cx, sx = np.cos(yaw), np.sin(yaw)
    x = np.array([cx, sx, 0.0])
    z = np.array([0.0, 0.0, -1.0])
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


class Arm:
    def __init__(self, model, data, render_cb=None, home_frac=(0.25, 0.0, 0.75)):
        self.m, self.d = model, data
        names = [model.joint(i).name for i in range(model.njnt)]
        self.joints = [f"j{i}" for i in range(1, 10) if f"j{i}" in names]   # 6 (UR5, myBuddy) or 7 (Baxter)
        self.qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in self.joints])
        self.dadr = np.array([model.jnt_dofadr[model.joint(j).id] for j in self.joints])
        self.site = model.site("tcp").id
        # 7-joint arm (Baxter): a neutral elbow-up posture used as an extra IK seed
        self.nominal = None if len(self.joints) == 6 else np.array([0.0, 0.10, 0.0, 1.45, 0.0, 1.55, 0.0])
        rng_ = np.array([model.jnt_range[model.joint(j).id] for j in self.joints])
        self.qlo, self.qhi = rng_[:, 0] + 1e-3, rng_[:, 1] - 1e-3
        self.act = [model.actuator(f"a{i}").id for i in range(1, len(self.joints) + 1)]
        self.gl, self.gr = model.actuator("gl").id, model.actuator("gr").id
        self.render_cb = render_cb
        self.scratch = mujoco.MjData(model)
        self.d.qpos[self.qadr] = HOME[:len(self.joints)] if len(self.joints) == 6 else np.array([0, -0.5, 0, 1.2, 0, 0.9, 0])
        mujoco.mj_forward(model, data)
        # home = gripper pointing down above the middle of the workspace
        if "fore" in names_b(model):
            reach = float(np.linalg.norm(model.body("fore").pos)) + float(np.linalg.norm(model.body("w1").pos))
        else:                                                   # Baxter
            reach = float(np.linalg.norm(model.body("e1").pos)) + float(np.linalg.norm(model.body("w1").pos))
        hp = np.array([home_frac[0] * reach, home_frac[1] * reach,
                       self.d.xpos[model.body("base").id][2] + home_frac[2] * reach])  # high and back, out of the camera's view of the table
        q, ok = self.ik(hp, rot_from_yaw_down(0.0))
        if not ok:
            raise RuntimeError("could not find a home pose")
        self.home = q
        self.d.qpos[self.qadr] = q
        self.d.ctrl[self.act] = q
        self.open_gripper(steps=0)
        mujoco.mj_forward(model, data)

    # ---------------------------------------------------------------- kinematics
    def ik(self, pos, rot, q0=None, iters=400, tol=1e-4, restarts=6):
        """Damped least squares with random restarts; returns (q, ok)."""
        rng = np.random.default_rng(0)
        base = self.d.qpos[self.qadr].copy() if q0 is None else np.asarray(q0, float)
        best = None
        seeds = [base] + ([self.nominal] if self.nominal is not None else [])
        for k in range(restarts + len(seeds) - 1):
            seed = seeds[k] if k < len(seeds) else np.clip(base + rng.normal(0, 0.5, len(base)), self.qlo, self.qhi)
            q, ok, e = self._ik_once(pos, rot, seed, iters, tol)
            if ok:
                return q, True
            if best is None or e < best[1]:
                best = (q, e)
        return best[0], False

    def _ik_once(self, pos, rot, q, iters, tol):
        s = self.scratch
        s.qpos[:] = self.d.qpos
        q = np.array(q, float)
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        for _ in range(iters):
            s.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.m, s)
            mujoco.mj_comPos(self.m, s)
            p = s.site_xpos[self.site]
            R = s.site_xmat[self.site].reshape(3, 3)
            ep = pos - p
            er = 0.5 * (np.cross(R[:, 0], rot[:, 0]) + np.cross(R[:, 1], rot[:, 1]) + np.cross(R[:, 2], rot[:, 2]))
            err = np.concatenate([ep, 0.5 * er])
            if np.linalg.norm(ep) < tol and np.linalg.norm(er) < 1e-3:
                return q, True, 0.0
            mujoco.mj_jacSite(self.m, s, jp, jr, self.site)
            J = np.vstack([jp[:, self.dadr], 0.5 * jr[:, self.dadr]])
            lam = 1e-3
            Jp = J.T @ np.linalg.inv(J @ J.T + lam * np.eye(6))
            dq = Jp @ err
            if self.nominal is not None:      # redundant arm: drift toward a neutral posture in the null space
                dq = dq + (np.eye(len(q)) - Jp @ J) @ (0.05 * (self.nominal - q))
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.qlo, self.qhi)   # respect joint limits
        e = np.linalg.norm(ep) + 0.1 * np.linalg.norm(er)
        return q, (np.linalg.norm(ep) < 2e-3 and np.linalg.norm(er) < 1e-2), e

    # -------------------------------------------------------------------- motion
    def step(self, n=1):
        for _ in range(n):
            mujoco.mj_step(self.m, self.d)
            if self.render_cb is not None:
                self.render_cb(self.d)

    def move_joints(self, q_target, duration=1.5):
        q_start = self.d.ctrl[self.act].copy()
        n = int(duration / self.m.opt.timestep)
        for i in range(n):
            a = 0.5 - 0.5 * np.cos(np.pi * (i + 1) / n)
            self.d.ctrl[self.act] = q_start + a * (q_target - q_start)
            self.step()
        self.step(150)

    def move_pose(self, pos, rot, duration=1.5):
        q, ok = self.ik(pos, rot, q0=self.d.ctrl[self.act].copy())
        if not ok:
            return False
        self.move_joints(q, duration)
        return np.linalg.norm(self.d.site_xpos[self.site] - pos) < 0.02

    def move_line(self, pos_to, rot, duration=1.0, waypoints=8):
        """Straight-line Cartesian motion: IK at waypoints, then one smooth
        joint-space trajectory through them (no stop at each waypoint)."""
        p0 = self.d.site_xpos[self.site].copy()
        waypoints = max(waypoints, int(np.linalg.norm(pos_to - p0) / 0.01) + 1)
        q = self.d.ctrl[self.act].copy()
        path = [q]
        for k in range(1, waypoints + 1):
            q_new, ok = self.ik(p0 + (pos_to - p0) * k / waypoints, rot, q0=q, restarts=1)
            # refuse a branch switch: a large joint jump between waypoints would
            # whip the arm and is not a straight-line motion
            if not ok or np.max(np.abs(q_new - q)) > 0.6:
                return False
            path.append(q_new)
            q = q_new
        path = np.array(path)
        n = max(2, int(duration / self.m.opt.timestep))
        for i in range(n):
            s = 0.5 - 0.5 * np.cos(np.pi * (i + 1) / n)      # smooth start and stop
            x = s * (len(path) - 1)
            k = min(int(x), len(path) - 2)
            self.d.ctrl[self.act] = path[k] + (x - k) * (path[k + 1] - path[k])
            self.step()
        self.step(150)
        return True

    # ------------------------------------------------------------------- gripper
    def open_gripper(self, steps=300):
        self.d.ctrl[self.gl], self.d.ctrl[self.gr] = 0.0, 0.0
        self.step(steps)

    def close_gripper(self, steps=500):
        self.d.ctrl[self.gl], self.d.ctrl[self.gr] = -0.045, 0.045
        self.step(steps)

    def finger_gap(self):
        jl = self.d.qpos[self.m.jnt_qposadr[self.m.joint("fl").id]]
        jr = self.d.qpos[self.m.jnt_qposadr[self.m.joint("fr").id]]
        return float(0.09 + jl - jr)   # distance between pad centres

    def pad_contacts(self, geom_id):
        pl, pr = self.m.geom("pad_l").id, self.m.geom("pad_r").id
        l = r = False
        for c in self.d.contact[: self.d.ncon]:
            pair = {c.geom1, c.geom2}
            if geom_id in pair and pl in pair:
                l = True
            if geom_id in pair and pr in pair:
                r = True
        return l and r

    def go_home(self):
        self.move_joints(self.home, 1.5)
