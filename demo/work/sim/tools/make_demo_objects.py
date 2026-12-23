"""Simple demo-only objects for the class-demo skills (not used in any experiment).

Each object gets the same files as the YCB assets (visual.obj + material_0.png, one convex
collision part, asset.json), so sim/scene_ycb.py can load it. Shapes are plain solids made here
with trimesh, sized so that every arm's gripper can hold them (narrowest width <= 60 mm,
height >= 15 mm, light). Their looks are plain colours: they are props, not scans.
  python work/sim/tools/make_demo_objects.py
"""
import json
import os

import numpy as np
import trimesh
from PIL import Image

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "ycb")

# name: (shape, dims in m, colour, mass kg, class)   box dims = x, y, z; cyl = r, h; sphere = r; capsule = r, length
OBJECTS = {
    "glass":       ("cyl", (0.028, 0.085), (0.86, 0.92, 0.95), 0.060, "drinkable"),
    "mug":         ("cyl", (0.029, 0.075), (0.22, 0.42, 0.72), 0.090, "drinkable"),
    "spoon":       ("box", (0.120, 0.014, 0.016), (0.78, 0.80, 0.83), 0.025, "tool"),
    "pill bottle": ("cyl", (0.019, 0.065), (0.90, 0.55, 0.15), 0.040, "medicine"),
    "pill box":    ("box", (0.045, 0.060, 0.025), (0.30, 0.55, 0.85), 0.030, "medicine"),
}


def mesh(shape, dims):
    if shape == "cyl":
        m = trimesh.creation.cylinder(radius=dims[0], height=dims[1], sections=40); m.apply_translation([0, 0, dims[1] / 2])
    elif shape == "box":
        m = trimesh.creation.box(extents=dims); m.apply_translation([0, 0, dims[2] / 2])
    elif shape == "sphere":
        m = trimesh.creation.icosphere(subdivisions=3, radius=dims[0]); m.apply_translation([0, 0, dims[0]])
    elif shape == "capsule":                         # lying along x
        m = trimesh.creation.capsule(radius=dims[0], height=dims[1] - 2 * dims[0], count=[16, 16])
        m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])); m.apply_translation([0, 0, dims[0]])
    else:
        raise ValueError(shape)
    return m


def make(name, shape, dims, rgb, mass, cls):
    d = os.path.join(OUT, name.replace(" ", "_")); os.makedirs(d, exist_ok=True)
    col = mesh(shape, dims)
    col.convex_hull.export(os.path.join(d, "collision_00.stl"))
    vis = col.copy()
    Image.new("RGB", (8, 8), tuple(int(255 * c) for c in rgb)).save(os.path.join(d, "material_0.png"))
    vis.visual = trimesh.visual.TextureVisuals(uv=np.full((len(vis.vertices), 2), 0.5), image=Image.open(os.path.join(d, "material_0.png")))
    vis.export(os.path.join(d, "visual.obj"))
    ext = (col.bounds[1] - col.bounds[0]).tolist()
    json.dump({"ycb": "demo_" + name.replace(" ", "_"), "parts": 1, "extents_m": ext, "demo_only": True, "mass": mass, "cls": cls,
               "width_mm": round(1000 * min(ext[0], ext[1])), "colour": list(rgb),
               "note": "plain solid made by tools/make_demo_objects.py for the class demo"},
              open(os.path.join(d, "asset.json"), "w"), indent=1)
    return ext




# ------------------------------------------------------------------------------------------------
# Drawn looks (visual mesh only; the collision shape above is unchanged). Same idea as the robots:
# a realistic drawing over a simple physics shape. Each look is built from parts that share one
# texture atlas: every part samples its own patch of the image.
from PIL import ImageDraw, ImageFont

TEX = 512
OBJMESH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "video", "objmesh")


def _font(n, bold=True):
    import matplotlib
    return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), n)


def revolve(profile, sections=48):
    """profile: list of (r, z) from bottom centre outward and up; returns a mesh and per-vertex (angle, z)."""
    pts = np.array(profile, float)
    m = trimesh.creation.revolve(pts, sections=sections)
    return m


def cyl_uv(m, h, v0, v1):
    """u from the angle around z, v from height, mapped into the atlas rows v0..v1 (0 = top of image)."""
    a = (np.arctan2(m.vertices[:, 1], m.vertices[:, 0]) / (2 * np.pi)) % 1.0
    z = np.clip(m.vertices[:, 2] / max(h, 1e-6), 0, 1)
    return np.column_stack([a, 1 - (v0 + (1 - z) * (v1 - v0))])


def patch_uv(m, u, v):
    """every vertex samples one point of the atlas (a flat colour patch)."""
    return np.tile([[u, 1 - v]], (len(m.vertices), 1))


def build(parts, img, d):
    meshes, uvs = [], []
    for m, uv in parts:
        meshes.append(m); uvs.append(uv)
    off, faces, verts = 0, [], []
    for m in meshes:
        verts.append(m.vertices); faces.append(m.faces + off); off += len(m.vertices)
    out = trimesh.Trimesh(np.vstack(verts), np.vstack(faces), process=False)
    img.save(os.path.join(d, "material_0.png"))
    out.visual = trimesh.visual.TextureVisuals(uv=np.vstack(uvs), image=img)
    out.export(os.path.join(d, "visual.obj"))


def atlas(base=(200, 200, 200)):
    return Image.new("RGB", (TEX, TEX), base)


def look_glass(d):
    r, h, t = 0.028, 0.085, 0.0025
    prof = [(0, 0), (r - 0.002, 0), (r, 0.004), (r, h), (r - t, h), (r - t, 0.008), (0, 0.008)]
    img = atlas((225, 238, 245))
    m = revolve(prof)
    build([(m, patch_uv(m, 0.5, 0.5))], img, d)


def look_mug(d, rgb=(56, 107, 184)):
    r, h, t = 0.029, 0.075, 0.003
    prof = [(0, 0), (r - 0.002, 0), (r, 0.003), (r, h), (r - t, h), (r - t, 0.007), (0, 0.007)]
    body = revolve(prof)
    handle = trimesh.creation.torus(major_radius=0.018, minor_radius=0.0045, major_sections=24, minor_sections=10)
    handle.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    handle.apply_translation([r + 0.006, 0, 0.040])
    keep = handle.vertices[:, 0] > r - 0.004                     # only the outer half of the ring shows
    img = atlas(rgb)
    ImageDraw.Draw(img).rectangle([0, 0, TEX // 4, TEX // 4], fill=(245, 245, 240))
    # inside of the cup is white: vertices inside the wall map to the white patch
    uv = patch_uv(body, 0.6, 0.6)
    inner = np.hypot(body.vertices[:, 0], body.vertices[:, 1]) < r - t / 2
    uv[inner] = [0.1, 1 - 0.1]
    build([(body, uv), (handle, patch_uv(handle, 0.6, 0.6))], img, d)


def look_spoon(d):
    handle = trimesh.creation.box(extents=[0.085, 0.010, 0.003]); handle.apply_translation([-0.017, 0, 0.012])
    bowl = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    bowl.apply_scale([0.019, 0.013, 0.006]); bowl.apply_translation([0.040, 0, 0.008])
    neck = trimesh.creation.box(extents=[0.014, 0.006, 0.003]); neck.apply_translation([0.027, 0, 0.010])
    img = atlas((205, 208, 214))
    build([(handle, patch_uv(handle, 0.5, 0.5)), (neck, patch_uv(neck, 0.5, 0.5)), (bowl, patch_uv(bowl, 0.5, 0.5))], img, d)


LOOKS = {
    "glass": look_glass,
    "mug": look_mug,
    "spoon": look_spoon,
}


def make_looks():
    for k, f in LOOKS.items():
        d = os.path.join(OUT, k.replace(" ", "_"))
        f(d)
        a = json.load(open(os.path.join(d, "asset.json")))
        a["look"] = "drawn: " + ("YCB scan (CC BY 4.0) scaled to the physics size" if k in ("orange", "apple") else "modelled shape") + \
                    "; the collision shape is the plain solid"
        json.dump(a, open(os.path.join(d, "asset.json"), "w"), indent=1)
        print("look", k)


if __name__ == "__main__":
    for k, v in OBJECTS.items():
        e = make(k, *v)
        assert min(e[0], e[1]) <= 0.060 and e[2] >= 0.015, (k, e)
        print(f"{k:12s} {[round(1000 * x) for x in e]} mm")
    make_looks()
