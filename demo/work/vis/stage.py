"""Shared render-only look for every CoNSA video: the experiment scene (unchanged physics
bodies), the manufacturer's arm meshes (twin.py), a Robotiq 2F-85 drawn on the physics
pads (robotiq.py), a realistic seated person (mhperson.py), and a furnished room.

Nothing here is part of the physics model: the robot's camera and planner never see the
person, the room or the visual gripper.
"""
import os, sys

_xp = lambda p: os.path.join(os.environ.get("CONSA_HOME", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), p[2:]) if p.startswith("~/") else os.path.expanduser(p)  # package root
import numpy as np, mujoco
sys.path.insert(0, _xp("~/work/video")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import visscene as V
from twin import Twin
from robotiq import Robotiq
from mhperson import Person

VD = _xp("~/work/video")
ROOM = """<texture name="art" type="2d" file="{VD}/art.png"/><material name="art" texture="art" specular="0.1"/>
<material name="frame" rgba=".18 .14 .10 1" specular=".3"/><material name="cab" rgba=".80 .78 .74 1" specular=".2"/>
<material name="chairwood" texture="wood" rgba=".75 .62 .5 1" specular=".25"/><material name="cushion" rgba=".42 .44 .46 1"/>
<material name="leaf" rgba=".20 .42 .18 1" specular=".2"/><material name="pot" rgba=".72 .40 .28 1" specular=".2"/>
<material name="skirting" rgba=".85 .84 .80 1"/><texture name="winv" type="2d" file="{VD}/window.png"/><material name="window" texture="winv" emission=".75" specular="0"/>"""


def room_xml():
    g = 'contype="0" conaffinity="0" group="1"'
    b = ""
    # framed picture and a window on the back wall (x = -1.3), cabinet and a plant
    b += f'<geom type="box" pos="-1.29 0.4 1.45" size=".01 .42 .30" material="frame" {g}/>'
    b += f'<geom type="box" pos="-1.28 0.4 1.45" size=".005 .38 .26" material="art" {g}/>'
    b += f'<geom type="box" pos="-1.29 -1.0 1.4" size=".01 .45 .55" material="frame" {g}/>'
    b += f'<geom type="box" pos="-1.28 -1.0 1.4" size=".005 .42 .52" material="window" {g}/>'
    b += f'<geom type="box" pos="-1.0 1.2 0.45" size=".28 .55 .45" material="cab" {g}/>'
    b += f'<geom type="cylinder" pos="-1.0 1.55 0.98" size=".09 .08" material="pot" {g}/>'
    for k, (dx, dy, dz) in enumerate([(0, 0, .22), (.06, .04, .18), (-.05, .05, .2), (.03, -.06, .17), (-.04, -.04, .23)]):
        b += f'<geom type="ellipsoid" pos="{-1.0 + dx} {1.55 + dy} {1.06 + dz}" size=".07 .035 .14" quat="1 {dx * 4:.2f} {dy * 4:.2f} 0" material="leaf" {g}/>'
    b += f'<geom type="box" pos="-1.29 0 0.05" size=".01 3 .05" material="skirting" {g}/>'
    b += f'<geom type="box" pos="0 1.89 0.05" size="3 .01 .05" material="skirting" {g}/>'
    b += f'<geom type="plane" pos="0 -1.9 1.5" zaxis="0 1 0" size="3 1.5 .1" material="wall" {g}/>'
    b += f'<geom type="box" pos="0 -1.89 0.05" size="3 .01 .05" material="skirting" {g}/>'
    b += ('<light pos="-1.2 -1.0 1.8" dir="1 0.6 -0.5" diffuse=".35 .35 .33" specular=".05 .05 .05" castshadow="false"/>')
    return b


def table_xml(tz):
    """visual table (top + legs) drawn over the physics table box, which is hidden in the render."""
    g = 'contype="0" conaffinity="0" group="1"'
    b = f'<geom type="box" pos="0.35 0 {tz - 0.02:.3f}" size="0.46 0.76 0.02" material="wood" {g}/>'
    b += f'<geom type="box" pos="0.35 0 {tz - 0.06:.3f}" size="0.42 0.72 0.02" rgba=".30 .22 .15 1" {g}/>'
    for x in (-0.07, 0.77):
        for y in (-0.71, 0.71):
            b += f'<geom type="box" pos="{x} {y} {(tz - 0.06) / 2:.3f}" size="0.025 0.025 {(tz - 0.06) / 2:.3f}" rgba=".30 .22 .15 1" {g}/>'
    return b


def chair_xml(seat, yaw):
    g = 'contype="0" conaffinity="0" group="1"'
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    def P(v): return np.array(seat) + R @ np.array(v)
    deg = np.degrees(yaw)
    b = f'<body name="chair" pos="{seat[0]} {seat[1]} {seat[2]}" quat="{np.cos(yaw / 2)} 0 0 {np.sin(yaw / 2)}">'
    b += f'<geom type="box" pos="0.0 0 -0.03" size=".23 .23 .025" material="chairwood" {g}/>'
    b += f'<geom type="box" pos="0.0 0 0.005" size=".21 .21 .012" material="cushion" {g}/>'
    b += f'<geom type="box" pos="-0.22 0 0.30" size=".02 .22 .22" material="chairwood" {g}/>'
    for dx in (-0.2, 0.2):
        for dy in (-0.2, 0.2):
            b += f'<geom type="box" pos="{dx} {dy} {-seat[2] / 2 - 0.02:.3f}" size=".018 .018 {seat[2] / 2 - 0.03:.3f}" material="chairwood" {g}/>'
    return b + "</body>"


def person_place(robot, handover):
    """seat at the table's +y side, facing the robot's hand-over point."""
    ho = np.asarray(handover)
    if robot == "mybuddy":
        seat = (0.20, 1.25, 0.42)
    else:
        seat = (ho[0] + 0.10, 1.25, 0.42)
    yaw = np.arctan2(ho[1] - seat[1], ho[0] - seat[0])
    return seat, yaw


class Stage:
    def __init__(self, robot, sim_objs, phys_model, handover, person=True, gripper=True, persona=None, seed=0,
                 base_xml=None, extra=("", "")):
        """base_xml: physics scene XML to draw (default: the request scene from sim_objs);
        extra: (assets, worldbody) XML of drawn-only props."""
        self.robot = robot
        xml = V.vis_xml(robot, sim_objs, base=base_xml)
        import scene as S
        assets, body = extra[0], room_xml() + table_xml(S.TABLE_Z) + extra[1]
        self.person = None
        if person:
            seat, yaw = person_place(robot, handover)
            import personas as PS
            self.persona = persona or PS.ROSTER[0]
            self.person = Person(seat, yaw, **PS.person_kwargs(self.persona, seed))
            self.person.state["look"] = np.array(handover)
            pa, pb = self.person.xml(); assets += pa; body += pb + chair_xml(seat, yaw)
        if not os.path.exists(f"{VD}/art.png"):
            _make_art(f"{VD}/art.png")
        if not os.path.exists(f"{VD}/window.png"):
            _make_window(f"{VD}/window.png")
        # lighting: warm key light through the window side, soft fill, low ambient
        xml = xml.replace('<light pos="1.5 -1.5 2.8" dir="-1 1 -1.6" diffuse=".45 .45 .45" specular=".2 .2 .2" castshadow="true"/>',
                          '<light pos="-0.6 -0.9 2.6" dir="0.45 0.55 -1" diffuse=".62 .58 .52" specular=".25 .25 .25" castshadow="true" cutoff="75" exponent="1" directional="false"/>'
                          '<light pos="2.2 1.6 2.2" dir="-1 -0.6 -0.8" diffuse=".22 .24 .28" specular="0 0 0" castshadow="false" directional="true"/>')
        xml = xml.replace('<light pos="-1 1.5 2.5" dir="1 -1 -1.4" diffuse=".25 .25 .27" castshadow="false"/>', '')
        xml = xml.replace('<quality shadowsize="4096"/><headlight ambient=".35 .35 .35" diffuse=".35 .35 .35"/>',
                          '<quality shadowsize="%d" offsamples="%d"/>' % ((4096, 2) if os.environ.get("CONSA_PREVIEW") else (8192, 8)) + '<headlight ambient=".28 .28 .30" diffuse=".18 .18 .18" specular="0 0 0"/><map shadowclip="1.5" shadowscale="0.6"/>')
        assets += ROOM.format(VD=VD)
        self.rq = Robotiq() if gripper else None
        if gripper:
            ra, rb = self.rq.xml(); assets += ra; body += rb
        xml = xml.replace("</asset>", assets + "</asset>", 1)
        xml = xml.replace("</worldbody>", body + "</worldbody>", 1)
        self.tw = Twin(robot, xml, phys_model, flange_offset=0.023)
        self.m, self.d = self.tw.m, self.tw.d
        m = self.m
        if gripper:
            self.rq.bind(m)
            m.geom_rgba[m.geom("table").id, 3] = 0.0
            for gi in range(m.ngeom):      # hide the physics gripper (its pads still do the grasping in the physics model)
                if m.body(m.geom_bodyid[gi]).name in ("hand", "fl", "fr"):
                    m.geom_rgba[gi, 3] = 0.0
        if person:
            self.person.bind(m)
        self.pm = phys_model
        self.ctx = None
        self.h = phys_model.body("hand").id
        self.gl, self.gr = phys_model.geom("pad_l").id, phys_model.geom("pad_r").id
        self.jl = phys_model.jnt_qposadr[phys_model.joint("fl").id]; self.jr = phys_model.jnt_qposadr[phys_model.joint("fr").id]

    def sync(self, pd):
        """copy the physics state into the render model and pose everything drawn."""
        if self.rq is not None:
            R = pd.xmat[self.h].reshape(3, 3)
            mid = (pd.geom_xpos[self.gl] + pd.geom_xpos[self.gr]) / 2
            gap = 0.078 + pd.qpos[self.jl] - pd.qpos[self.jr]
            pos, Rm = self.rq.place(self.d, mid, R[:, 2], R[:, 0], gap)
            self.tw.off = float((pd.xpos[self.h] - pos) @ R[:, 2])
        self.tw.sync(pd)
        if self.person is not None:
            self.person.update(self.m, self.d, self.ctx)
        return self.d

    def renderer(self, H, W):
        r = mujoco.Renderer(self.m, H, W)
        self.ctx = r._mjr_context
        return r


def _make_window(path):
    """a daytime garden view with window bars (procedural, ours)."""
    from PIL import Image, ImageDraw, ImageFilter
    rng = np.random.default_rng(3)
    W_, H_ = 512, 640
    sky = np.zeros((H_, W_, 3), np.uint8)
    for y in range(H_):
        t = y / H_; sky[y] = (np.array([150, 190, 235]) * (1 - t) + np.array([215, 230, 245]) * t).astype(np.uint8)
    im = Image.fromarray(sky); dr = ImageDraw.Draw(im)
    for k in range(40):
        x = rng.integers(-40, W_); y = rng.integers(300, 420); r = rng.integers(40, 110)
        g = rng.integers(70, 120); dr.ellipse([x - r, y - r, x + r, y + r], fill=(40 + g // 3, g + 40, 45))
    dr.rectangle([0, 470, W_, H_], fill=(110, 150, 80))
    im = im.filter(ImageFilter.GaussianBlur(3)); dr = ImageDraw.Draw(im)
    for x in (0, W_ // 2 - 6, W_ - 12): dr.rectangle([x, 0, x + 12, H_], fill=(245, 245, 242))
    for y in (0, H_ // 2 - 6, H_ - 12): dr.rectangle([0, y, W_, y + 12], fill=(245, 245, 242))
    im.save(path)


def _make_art(path):
    """an abstract painting (procedural, ours)."""
    from PIL import Image, ImageDraw, ImageFilter
    rng = np.random.default_rng(7)
    im = Image.new("RGB", (760, 520), (236, 230, 218)); dr = ImageDraw.Draw(im)
    cols = [(196, 120, 72), (70, 110, 140), (220, 190, 120), (120, 150, 120), (60, 60, 70)]
    for k in range(9):
        x, y = rng.integers(0, 700), rng.integers(0, 460); w, h = rng.integers(80, 300), rng.integers(60, 220)
        dr.ellipse([x, y, x + w, y + h] if k % 2 else [x, y, x + w, y + h // 2], fill=cols[k % len(cols)])
    im = im.filter(ImageFilter.GaussianBlur(2)); im.save(path)
