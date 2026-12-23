"""The MuJoCo simulation as a CoNSA world (consa.robotics.world.World).

objects()            the objects really placed on this robot's table
perceive(name)       measured slots from the top RGB-D camera (None when fewer than 15 pixels)
attempt(name, replan) one physical grasp, lift and hand-over; the status is read from the physics:
                      handed_over, dropped, grasp_failed, unreachable, no_grasp or not_visible
"""
import numpy as np

import grasp as G
from episode import Sim


class MujocoWorld:
    def __init__(self, robot="ur5", labels=("cup", "banana", "phone", "apple"), seed=0, disturb=None):
        self.sim = Sim(robot, list(labels), seed=seed, disturb=disturb)
        self._last = {}                      # last grasp candidate per object (for a blind retry)
        # readable names for the agent (cup_1, toy_block_2); the physics keeps its own body names
        self.to_sim = {f"{o['label'].replace(' ', '_')}_{k + 1}": o["name"] for k, o in enumerate(self.sim.objects())}
        self.labels = {n: o["label"] for n, o in zip(self.to_sim, self.sim.objects())}

    def objects(self):
        return [dict(name=n, label=self.labels[n]) for n in self.to_sim]

    def perceive(self, name):
        pts, npx, _ = self.sim.perceive(self.to_sim[name])
        if npx < 15:
            return None
        c = pts.mean(0)
        cands = G.plan_grasps(pts, self.sim.table_z)
        if cands:
            width = min(k["width"] for k in cands)
        else:                                # narrowest horizontal extent of the points
            xy = pts[:, :2] - pts[:, :2].mean(0)
            _, _, vt = np.linalg.svd(xy, full_matrices=False)
            width = float(np.ptp(xy @ vt[1]))
        return dict(position=c.round(3).tolist(), grasp_width_m=round(float(width), 4),
                    distance_m=round(float(np.linalg.norm(c[:2])), 3))

    def attempt(self, name, replan=True):
        status, info = self.sim.attempt(self.to_sim[name], cand=self._last.get(name),
                                        replan=replan or name not in self._last)
        if "cand" in info:
            self._last[name] = info.pop("cand")
        return status, info
