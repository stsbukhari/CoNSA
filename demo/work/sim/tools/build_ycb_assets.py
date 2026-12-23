"""Build the G2 object assets from YCB google_16k scans (CC BY 4.0, ycbbenchmarks.com).

For each object: rotate the scan into its most likely resting pose, put its base at z = 0 and
its centre over the origin, export the textured visual mesh, and split the same scan into
convex pieces with CoACD (fixed seed) for collision. Output: sim/assets/ycb/<object>/.

Collision rule (fixed by object type, not by results): an object with a cavity (the cup) is
split into convex pieces; every solid object uses one convex hull. With several pieces, the
gripper pads could wedge into the seams between pieces of a solid object and not let go.

    python tools/build_ycb_assets.py <folder with the extracted *_google_16k folders>
Needs trimesh, coacd, scipy (only to build the assets; the experiment just reads them).
"""
import json
import os
import sys

import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "assets", "ycb")
sys.path.insert(0, os.path.join(HERE, ".."))
from scene_ycb import YCB  # noqa: E402


def main(src):
    import coacd
    coacd.set_log_level("error")
    for key, spec in YCB.items():
        d = os.path.join(src, spec["ycb"], "google_16k")
        vis = trimesh.load(os.path.join(d, "textured.obj"), force="mesh", process=False)
        col = trimesh.load(os.path.join(d, "nontextured.stl"))
        T, p = trimesh.poses.compute_stable_poses(col, n_samples=1)
        for m in (vis, col):
            m.apply_transform(T[0])
        lo, hi = col.bounds
        shift = np.array([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
        for m in (vis, col):
            m.apply_translation(shift)
        o = os.path.join(OUT, key.replace(" ", "_"))
        os.makedirs(o, exist_ok=True)
        vis.export(os.path.join(o, "visual.obj"))       # writes the .mtl and the texture next to it
        for old in [f for f in os.listdir(o) if f.startswith("collision_")]:
            os.remove(os.path.join(o, old))             # files from an earlier build
        if spec.get("hollow"):
            parts = coacd.run_coacd(coacd.Mesh(col.vertices, col.faces), threshold=0.05, seed=0,
                                    max_convex_hull=16)
        else:
            h = col.convex_hull
            parts = [(h.vertices, h.faces)]
        for i, (v, f) in enumerate(parts):
            trimesh.Trimesh(v, f).export(os.path.join(o, f"collision_{i:02d}.stl"))
        ext = (col.bounds[1] - col.bounds[0]).tolist()
        json.dump(dict(ycb=spec["ycb"], parts=len(parts), extents_m=ext, rest_probability=float(p[0])),
                  open(os.path.join(o, "asset.json"), "w"), indent=1)
        print(key, len(parts), "convex parts, extents mm", [round(1000 * e) for e in ext], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
