"""MuJoCo scene: a UR5-dimensioned arm (or a myBuddy-dimensioned arm) with a
parallel-jaw gripper, a table, and randomly generated household objects.

The arm models use the published link lengths of each robot with simplified
capsule geometry. They are kinematic and dynamic approximations, not the
manufacturers' meshes, and the paper must say so.
"""
import numpy as np

# Object catalogue: label -> (shape, size ranges in m). Sizes are half-extents
# (MuJoCo convention) chosen so the object fits an 8.5 cm gripper opening.
CATALOGUE = {
    "cup":        ("cylinder", [(0.030, 0.038), (0.040, 0.055)]),
    "bottle":     ("cylinder", [(0.026, 0.033), (0.070, 0.095)]),
    "can":        ("cylinder", [(0.030, 0.034), (0.050, 0.060)]),
    "apple":      ("sphere",   [(0.032, 0.040)]),
    "orange":     ("sphere",   [(0.033, 0.040)]),
    "ball":       ("sphere",   [(0.030, 0.040)]),
    "banana":     ("capsule",  [(0.016, 0.020), (0.055, 0.070)]),
    "marker":     ("capsule",  [(0.009, 0.012), (0.050, 0.065)]),
    "pen":        ("capsule",  [(0.006, 0.008), (0.060, 0.070)]),
    "phone":      ("box",      [(0.035, 0.040), (0.070, 0.078), (0.004, 0.006)]),
    "book":       ("box",      [(0.036, 0.040), (0.090, 0.110), (0.012, 0.020)]),
    "soap":       ("box",      [(0.025, 0.032), (0.040, 0.048), (0.015, 0.020)]),
    "sponge":     ("box",      [(0.030, 0.037), (0.045, 0.055), (0.015, 0.022)]),
    "toy block":  ("box",      [(0.020, 0.028), (0.020, 0.028), (0.020, 0.028)]),
    "remote":     ("box",      [(0.020, 0.025), (0.075, 0.090), (0.010, 0.013)]),
    "watch":      ("ellipsoid", [(0.020, 0.025), (0.030, 0.035), (0.008, 0.011)]),
    "glasses case": ("ellipsoid", [(0.025, 0.030), (0.065, 0.075), (0.018, 0.022)]),
}

# myBuddy 280: 250 g payload and a small workspace, so large items are excluded
MYBUDDY_EXCLUDE = {"book", "glasses case", "remote", "bottle"}

ROBOTS = {
    # name: (shoulder height, upper arm, forearm, wrist offsets, base x on table edge)
    "ur5":     dict(d1=0.089, a2=0.425, a3=0.392, d4=0.109, d5=0.095, d6=0.082, r=0.045, kp=4000),
    # myBuddy 280 single arm: 280 mm reach class, scaled accordingly
    "mybuddy": dict(d1=0.080, a2=0.110, a3=0.096, d4=0.060, d5=0.054, d6=0.045, r=0.020, kp=600),
}

# Baxter (Rethink Robotics) one arm, 7 joints, from the published kinematics
# (shoulder offset 69 mm, upper arm 364 mm, forearm 374 mm, wrist 229 mm; 2.2 kg payload)
BAXTER = dict(d1=0.270, a1=0.069, d3=0.364, a3=0.069, d5=0.374, a5=0.010, d7=0.120, r=0.050, kp=3000)

TABLE_Z = 0.40


def arm_xml(robot):
    p = ROBOTS[robot]
    r = p["r"]
    kp = p["kp"]
    return f"""
    <body name="base" pos="0 0 {TABLE_Z}">
      <geom contype="2" conaffinity="0" type="cylinder" size="{r*1.6} {p['d1']/2}" pos="0 0 {p['d1']/2}" rgba=".3 .3 .35 1"/>
      <body name="shoulder" pos="0 0 {p['d1']}">
        <joint name="j1" axis="0 0 1" range="-3.14 3.14" damping="2"/>
        <geom contype="2" conaffinity="0" type="capsule" fromto="0 0 0 0 0 0.02" size="{r}" rgba=".5 .6 .7 1"/>
        <body name="upper" pos="0 0 0.02">
          <joint name="j2" axis="0 1 0" range="-3.14 3.14" damping="2"/>
          <geom contype="2" conaffinity="0" type="capsule" fromto="0 0 0 0 0 {p['a2']}" size="{r}" rgba=".5 .6 .7 1"/>
          <body name="fore" pos="0 0 {p['a2']}">
            <joint name="j3" axis="0 1 0" range="-3.0 3.0" damping="2"/>
            <geom contype="2" conaffinity="0" type="capsule" fromto="0 0 0 0 0 {p['a3']}" size="{r*0.8}" rgba=".5 .6 .7 1"/>
            <body name="w1" pos="0 0 {p['a3']}">
              <joint name="j4" axis="0 1 0" range="-3.14 3.14" damping="1"/>
              <geom contype="2" conaffinity="0" type="capsule" fromto="0 0 0 0 0 {p['d4']}" size="{r*0.7}" rgba=".5 .6 .7 1"/>
              <body name="w2" pos="0 0 {p['d4']}">
                <joint name="j5" axis="0 0 1" range="-3.14 3.14" damping="1"/>
                <geom contype="2" conaffinity="0" type="capsule" fromto="0 0 0 0 0 {p['d5']}" size="{r*0.7}" rgba=".5 .6 .7 1"/>
                <body name="w3" pos="0 0 {p['d5']}">
                  <joint name="j6" axis="0 1 0" range="-3.14 3.14" damping="1"/>
                  <body name="hand" pos="0 0 {p['d6']}">
                    <geom contype="2" conaffinity="0" type="box" size="0.05 0.012 0.015" rgba=".2 .2 .2 1" mass="0.3"/>
                    <site name="tcp" pos="0 0 0.09" size="0.005" rgba="1 0 0 1"/>
                    <body name="fl" pos="0 0 0.05">
                      <joint name="fl" type="slide" axis="1 0 0" range="-0.045 0.0" damping="20"/>
                      <geom name="pad_l" contype="2" conaffinity="0" type="box" pos="0.045 0 0.04" size="0.006 0.012 0.016" friction="1.2 0.02 0.001" condim="4" solref="0.004 1" solimp="0.95 0.99 0.001" rgba=".9 .9 .9 1" mass="0.05"/>
                    </body>
                    <body name="fr" pos="0 0 0.05">
                      <joint name="fr" type="slide" axis="1 0 0" range="0.0 0.045" damping="20"/>
                      <geom name="pad_r" contype="2" conaffinity="0" type="box" pos="-0.045 0 0.04" size="0.006 0.012 0.016" friction="1.2 0.02 0.001" condim="4" solref="0.004 1" solimp="0.95 0.99 0.001" rgba=".9 .9 .9 1" mass="0.05"/>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>""", f"""
    <position name="a1" joint="j1" kp="{kp}" kv="{kp/20}"/>
    <position name="a2" joint="j2" kp="{kp}" kv="{kp/20}"/>
    <position name="a3" joint="j3" kp="{kp}" kv="{kp/20}"/>
    <position name="a4" joint="j4" kp="{kp/2}" kv="{kp/40}"/>
    <position name="a5" joint="j5" kp="{kp/2}" kv="{kp/40}"/>
    <position name="a6" joint="j6" kp="{kp/2}" kv="{kp/40}"/>
    <position name="gl" joint="fl" kp="1500" kv="30" forcerange="-40 40"/>
    <position name="gr" joint="fr" kp="1500" kv="30" forcerange="-40 40"/>"""


HAND_XML = """                  <body name=\"hand\" pos=\"0 0 0.082\">
                    <geom contype=\"2\" conaffinity=\"0\" type=\"box\" size=\"0.05 0.012 0.015\" rgba=\".2 .2 .2 1\" mass=\"0.3\"/>
                    <site name=\"tcp\" pos=\"0 0 0.09\" size=\"0.005\" rgba=\"1 0 0 1\"/>
                    <body name=\"fl\" pos=\"0 0 0.05\">
                      <joint name=\"fl\" type=\"slide\" axis=\"1 0 0\" range=\"-0.045 0.0\" damping=\"20\"/>
                      <geom name=\"pad_l\" contype=\"2\" conaffinity=\"0\" type=\"box\" pos=\"0.045 0 0.04\" size=\"0.006 0.012 0.016\" friction=\"1.2 0.02 0.001\" condim=\"4\" solref=\"0.004 1\" solimp=\"0.95 0.99 0.001\" rgba=\".9 .9 .9 1\" mass=\"0.05\"/>
                    </body>
                    <body name=\"fr\" pos=\"0 0 0.05\">
                      <joint name=\"fr\" type=\"slide\" axis=\"1 0 0\" range=\"0.0 0.045\" damping=\"20\"/>
                      <geom name=\"pad_r\" contype=\"2\" conaffinity=\"0\" type=\"box\" pos=\"-0.045 0 0.04\" size=\"0.006 0.012 0.016\" friction=\"1.2 0.02 0.001\" condim=\"4\" solref=\"0.004 1\" solimp=\"0.95 0.99 0.001\" rgba=\".9 .9 .9 1\" mass=\"0.05\"/>
                    </body>
                  </body>"""


def baxter_xml():
    p = BAXTER
    r, kp = p["r"], p["kp"]
    g = 'contype="2" conaffinity="0" rgba=".75 .15 .15 1"'
    hand = HAND_XML.replace('<body name="hand" pos="0 0 ' + str(ROBOTS["ur5"]["d6"]) + '"', f'<body name="hand" pos="0 0 {p["d7"]}"')
    xml = f"""
    <body name="base" pos="-0.10 0 {TABLE_Z}">
      <geom contype="2" conaffinity="0" type="cylinder" size="0.09 0.05" pos="0 0 0.05" rgba=".2 .2 .2 1"/>
      <body name="s0" pos="0 0 0.10">
        <joint name="j1" axis="0 0 1" range="-1.70 1.70" damping="2"/>
        <geom {g} type="capsule" fromto="0 0 0 0 0 {p['d1'] - 0.10}" size="{r}"/>
        <body name="s1" pos="{p['a1']} 0 {p['d1'] - 0.10}">
          <joint name="j2" axis="0 1 0" range="-2.15 1.05" damping="2"/>
          <geom {g} type="capsule" fromto="0 0 0 0 0 0.02" size="{r}"/>
          <body name="e0" pos="0 0 0.02">
            <joint name="j3" axis="0 0 1" range="-3.05 3.05" damping="2"/>
            <geom {g} type="capsule" fromto="0 0 0 0 0 {p['d3']}" size="{r}"/>
            <body name="e1" pos="{p['a3']} 0 {p['d3']}">
              <joint name="j4" axis="0 1 0" range="-0.05 2.62" damping="2"/>
              <geom {g} type="capsule" fromto="0 0 0 0 0 0.02" size="{r*0.9}"/>
              <body name="w0" pos="0 0 0.02">
                <joint name="j5" axis="0 0 1" range="-3.06 3.06" damping="1"/>
                <geom {g} type="capsule" fromto="0 0 0 0 0 {p['d5']}" size="{r*0.8}"/>
                <body name="w1" pos="{p['a5']} 0 {p['d5']}">
                  <joint name="j6" axis="0 1 0" range="-1.57 2.09" damping="1"/>
                  <geom {g} type="capsule" fromto="0 0 0 0 0 0.03" size="{r*0.7}"/>
                  <body name="w2" pos="0 0 0.03">
                    <joint name="j7" axis="0 0 1" range="-3.06 3.06" damping="1"/>
{hand}
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>"""
    act = "".join(f'\n    <position name="a{i}" joint="j{i}" kp="{kp if i < 5 else kp/2}" kv="{kp/20 if i < 5 else kp/40}"/>'
                  for i in range(1, 8))
    act += '\n    <position name="gl" joint="fl" kp="1500" kv="30" forcerange="-40 40"/>'
    act += '\n    <position name="gr" joint="fr" kp="1500" kv="30" forcerange="-40 40"/>'
    return xml, act


def sample_objects(rng, labels, robot="ur5"):
    """Place each label as a free body at a random non-overlapping table spot."""
    reach, inner = {"ur5": (0.55, 0.30), "mybuddy": (0.20, 0.10), "baxter": (0.60, 0.30)}[robot]
    placed, objs = [], []
    for i, lab in enumerate(labels):
        shape, ranges = CATALOGUE[lab]
        size = [rng.uniform(*r) for r in ranges]
        foot = max(size[:2]) if shape in ("box", "ellipsoid") else size[0] * (1 if shape != "capsule" else 1)
        if shape == "capsule":
            foot = size[1] + size[0]
        for _ in range(200):
            ang = rng.uniform(-1.2, 1.2)
            rad = rng.uniform(inner, reach)
            x, y = rad * np.cos(ang), rad * np.sin(ang)
            if all(np.hypot(x - px, y - py) > foot + pf + 0.03 for px, py, pf in placed):
                break
        placed.append((x, y, foot))
        yaw = rng.uniform(-np.pi, np.pi)
        if shape == "cylinder":
            z = size[1]
            quat = (1, 0, 0, 0)
        elif shape == "sphere":
            z = size[0]
            quat = (1, 0, 0, 0)
        elif shape == "capsule":      # lying down
            z = size[0]
            q = _quat_mul((np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)), (np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0))
            quat = q
        else:
            z = size[2]
            quat = (np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
        objs.append(dict(name=f"obj{i}", label=lab, shape=shape, size=size, pos=(x, y, TABLE_Z + z + 0.002),
                         quat=quat, mass=float(rng.uniform(0.04, 0.20 if robot == "mybuddy" else 0.35)), friction=float(rng.uniform(0.6, 1.2)),
                         rgba=tuple(rng.uniform(0.15, 0.95, 3)) + (1,)))
    return objs


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2)


def scene_xml(robot, objs):
    arm, act = baxter_xml() if robot == "baxter" else arm_xml(robot)
    bodies = []
    for o in objs:
        sz = " ".join(f"{s:.4f}" for s in o["size"])
        if o["shape"] == "capsule":
            sz = f"{o['size'][0]:.4f} {o['size'][1] - o['size'][0]:.4f}"
        bodies.append(f"""
    <body name="{o['name']}" pos="{o['pos'][0]:.4f} {o['pos'][1]:.4f} {o['pos'][2]:.4f}" quat="{' '.join(f'{q:.5f}' for q in o['quat'])}">
      <freejoint/>
      <geom name="{o['name']}_g" type="{o['shape']}" size="{sz}" mass="{o['mass']:.3f}" friction="{o['friction']:.2f} 0.01 0.001" rgba="{' '.join(f'{c:.2f}' for c in o['rgba'])}" condim="4" contype="1" conaffinity="3"/>
    </body>""")
    return f"""<mujoco model="iort_{robot}">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="5"/>
  <visual><global offwidth="640" offheight="480"/></visual>
  <worldbody>
    <light pos="0.3 0 2.5" dir="0 0 -1" diffuse=".9 .9 .9"/>
    <geom type="plane" contype="1" conaffinity="3" size="2 2 .1" rgba=".85 .85 .85 1"/>
    <geom name="table" contype="1" conaffinity="3" type="box" pos="0.35 0 {TABLE_Z/2}" size="0.45 0.75 {TABLE_Z/2}" rgba=".55 .4 .3 1" friction="0.8 0.01 0.001"/>
    <camera name="top" pos="{0.15 if robot == 'mybuddy' else 0.40} 0 {TABLE_Z + (0.55 if robot == 'mybuddy' else 1.0)}" xyaxes="0 -1 0 1 0 0" fovy="60"/>
    {arm}
    {''.join(bodies)}
  </worldbody>
  <actuator>{act}
  </actuator>
</mujoco>"""
