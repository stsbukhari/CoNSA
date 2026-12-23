"""Centre YCB textured meshes at their bounding-box centre (render-only overlays)."""
import os, trimesh, numpy as np, shutil, sys
src = os.path.join(os.environ.get("CONSA_HOME", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "assets", "ycb"); out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "objmesh")
for o in sys.argv[1:]:
    m = trimesh.load(f"{src}/{o}/google_16k/textured.obj", force="mesh", process=False)
    m.apply_translation(-m.bounds.mean(0))
    d = os.path.join(out, o); os.makedirs(d, exist_ok=True)
    v, f, uv = m.vertices, m.faces, m.visual.uv
    with open(f"{d}/mesh.obj", "w") as fh:
        for p in v: fh.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
        for t in uv: fh.write(f"vt {t[0]:.6f} {t[1]:.6f}\n")
        for a, b, c in f + 1: fh.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")
    shutil.copy(f"{src}/{o}/google_16k/texture_map.png", f"{d}/texture.png")
    np.save(f"{d}/extents.npy", m.extents)
    print(o, m.extents)
