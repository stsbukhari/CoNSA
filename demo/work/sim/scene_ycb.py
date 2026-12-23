"""G2 scenes: small real household objects (YCB scans) that fit every robot.

The object set was fixed from limits set before any G2 run:
  * narrowest horizontal grasp width <= 60 mm in the most likely resting pose
    (the pads are 90 mm apart centre to centre, leaving about 78 mm of clear opening);
  * height above the table >= 15 mm (the pads must reach below the top surface);
  * mass <= 150 g (myBuddy 280's payload is 250 g including the gripper);
  * one of the 8 affordance classes used in the paper.
Widths are the narrowest horizontal extent of each scan in its resting pose (asset.json,
tools/build_ycb_assets.py). A first list used the smallest overall dimension by mistake; the
foam brick (81 mm when resting) and the Rubik's cube (66 mm) fail the limit and were removed
before any full G2 run. Visual geometry is the textured scan; collision geometry is one convex
hull of the same scan (a CoACD convex decomposition for the hollow cup), so what a video shows
is what the physics used. Masses: YCB object table
(Calli et al., 2015). YCB models: CC BY 4.0, https://www.ycbbenchmarks.com/.

Placements:
  reachable  (main) positions inside each robot's own reachable table area, from an IK reach map
             (tools/reach_map.py, assets/reachable_cells.json). The three arms have no common
             reachable area in these models (myBuddy reaches 0.11-0.20 m from its base, Baxter
             0.20-0.71 m), so the same random draws pick the same relative position in each
             robot's area: the same layout, scaled to each arm. This isolates grasping from reach.
  own        each robot's G1 placement area, to measure how reach affects the result.
"""
import json
import os

import numpy as np

import scene as S

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "ycb")

# key: YCB id, affordance class, mass in kg (YCB table), measured grasp width (mm)
YCB = {
    "strawberry":   dict(ycb="012_strawberry", cls="edible", mass=0.018, width_mm=46),
    "lemon":        dict(ycb="014_lemon", cls="edible", mass=0.029, width_mm=53),
    "peach":        dict(ycb="015_peach", cls="edible", mass=0.033, width_mm=60),
    "plum":         dict(ycb="018_plum", cls="edible", mass=0.025, width_mm=56),
    "cup":          dict(ycb="065-a_cups", cls="drinkable", mass=0.013, width_mm=57, hollow=True),
    "marker":       dict(ycb="040_large_marker", cls="writable", mass=0.016, width_mm=19),
    "racquetball":  dict(ycb="057_racquetball", cls="playable", mass=0.041, width_mm=56),
    "golf ball":    dict(ycb="058_golf_ball", cls="playable", mass=0.046, width_mm=43),
    "dice":         dict(ycb="062_dice", cls="playable", mass=0.005, width_mm=17),
}
LABELS = list(YCB)
OWN_AREA = {"ur5": (0.30, 0.55), "mybuddy": (0.10, 0.20), "baxter": (0.30, 0.60)}   # as in G1
REACH_FILE = os.path.join(ASSETS, "..", "reachable_cells.json")


def _folder(key):
    return os.path.join(ASSETS, key.replace(" ", "_"))


def asset_info(key):
    with open(os.path.join(_folder(key), "asset.json")) as f:
        return json.load(f)


def reachable_cells(robot):
    with open(REACH_FILE) as f:
        return np.array(json.load(f)["cells"][robot])


def sample_objects(rng, keys, robot, placement="reachable"):
    """Place each object upright in its resting pose with a random yaw, without overlaps.
    The random draws do not depend on the robot, so a seed gives the same layout for every robot."""
    cells = reachable_cells(robot) if placement == "reachable" else None
    placed, objs = [], []
    for i, key in enumerate(keys):
        ext = asset_info(key)["extents_m"]
        foot = 0.5 * float(np.hypot(ext[0], ext[1]))
        fits = False
        for _ in range(500):
            if cells is not None:
                u, j1, j2 = rng.random(), rng.uniform(-0.008, 0.008), rng.uniform(-0.008, 0.008)
                cx, cy = cells[min(int(u * len(cells)), len(cells) - 1)]
                x, y = cx + j1, cy + j2
                rng.random(); rng.random()                   # keep the draw count equal in both modes
            else:
                inner, reach = OWN_AREA[robot]
                rng.random(); rng.random(); rng.random()
                ang, rad = rng.uniform(-1.2, 1.2), rng.uniform(inner, reach)
                x, y = rad * np.cos(ang), rad * np.sin(ang)
            if all(np.hypot(x - px, y - py) > foot + pf + 0.02 for px, py, pf in placed):
                fits = True
                break
        placed.append((x, y, foot))
        yaw = rng.uniform(-np.pi, np.pi)
        objs.append(dict(name=f"obj{i}", label=key, pos=(x, y, S.TABLE_Z + 0.002),
                         quat=(np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)), mass=YCB[key]["mass"],
                         friction=float(rng.uniform(0.6, 1.2)), fits=fits))
    return objs


def scene_xml(robot, objs):
    """The G1 scene (same table, camera, arms and gripper) with mesh objects."""
    base = S.scene_xml(robot, [])
    assets, bodies = [], []
    for o in objs:
        key, f = o["label"], _folder(o["label"])
        tag = key.replace(" ", "_")
        n = asset_info(key)["parts"]
        assets.append(f'<texture name="tex_{o["name"]}" type="2d" file="{os.path.join(f, "material_0.png")}"/>'
                      f'<material name="mat_{o["name"]}" texture="tex_{o["name"]}"/>'
                      f'<mesh name="vis_{o["name"]}" file="{os.path.join(f, "visual.obj")}"/>')
        assets += [f'<mesh name="col_{o["name"]}_{k}" file="{os.path.join(f, f"collision_{k:02d}.stl")}"/>'
                   for k in range(n)]
        pm = o["mass"] / n                                   # mass spread over the convex parts
        cols = "".join(f'<geom type="mesh" mesh="col_{o["name"]}_{k}" mass="{pm:.5f}" group="3" '
                       f'friction="{o["friction"]:.2f} 0.01 0.001" condim="4" contype="1" conaffinity="3"/>'
                       for k in range(n))
        bodies.append(f"""
    <body name="{o['name']}" pos="{o['pos'][0]:.4f} {o['pos'][1]:.4f} {o['pos'][2]:.4f}" quat="{' '.join(f'{q:.5f}' for q in o['quat'])}">
      <freejoint/>
      <geom name="{o['name']}_g" type="mesh" mesh="vis_{o['name']}" material="mat_{o['name']}" contype="0" conaffinity="0" mass="0" density="0"/>
      {cols}
    </body>""")
        del tag
    xml = base.replace("<worldbody>", "<asset>" + "".join(assets) + "</asset>\n  <worldbody>", 1)
    return xml.replace("  </worldbody>", "".join(bodies) + "\n  </worldbody>", 1)
