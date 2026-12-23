"""Model-free grasp planning for arbitrary objects ("grasp anything").

Given the 3-D points of one object seen from above, propose top-down parallel-jaw
grasps: centre on the object's footprint, close across its narrowest horizontal
extent, and descend to a height set by its top surface. Works for any shape the
gripper can span; no object model or training data is used. A learned grasp
network (e.g. GR-ConvNet trained on Grasp-Anything) can replace `plan_grasps`
without changing anything else.
"""
import numpy as np

MAX_OPEN = 0.085      # gripper span (m)
PAD_HALF = 0.016      # half height of a finger pad (m)


def plan_grasps(points, table_z, max_open=MAX_OPEN):
    """Return grasp candidates sorted best first: dicts with pos, yaw, width."""
    if len(points) < 15:
        return []
    xy = points[:, :2]
    c = np.median(xy, axis=0)
    cov = np.cov((xy - c).T)
    evals, evecs = np.linalg.eigh(cov)
    top = float(np.percentile(points[:, 2], 95))
    height = top - table_z
    cands = []
    for k in (0, 1):                     # 0 = minor axis (narrow), 1 = major axis
        axis = evecs[:, k]
        proj = (xy - c) @ axis
        width = float(np.percentile(proj, 98) - np.percentile(proj, 2))
        if width > max_open - 0.008:
            continue
        # recentre along the closing axis
        centre = c + axis * 0.5 * (np.percentile(proj, 98) + np.percentile(proj, 2))
        z = max(table_z + PAD_HALF + 0.003, top - min(0.035, 0.6 * height))
        yaw = float(np.arctan2(axis[1], axis[0]))
        cands.append(dict(pos=np.array([centre[0], centre[1], z]), yaw=yaw, width=width,
                          height=height, axis="minor" if k == 0 else "major"))
    return cands
