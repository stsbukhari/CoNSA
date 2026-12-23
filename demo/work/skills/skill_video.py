"""Render a logged skill run (skill_run.py) as a conversation video, or play it live.

The 3D view is the logged physics state, frame by frame (the physics is not re-run), drawn
with the shared look (vis/stage.py): the robot's real meshes, a Robotiq 2F-85 on the physics
pads, a furnished room and one seated person who is drawn only. The right panel shows the
skill's steps as they run, each marked "physics" (outcome read from the simulation) or
"drawn" (an effect the simulation cannot model, such as a liquid). Robot lines are templates
filled from the run.
  python skill_video.py table.pkl table.mp4
  python skill_video.py table.pkl --live
"""
import argparse
import os
import pickle
import subprocess
import sys
import wave

_xp = lambda p: os.path.join(os.environ.get("CONSA_HOME", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), p[2:]) if p.startswith("~/") else os.path.expanduser(p)
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl"); os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _xp("~/work/video")); sys.path.insert(0, _xp("~/work/vis"))
sys.path.insert(0, os.path.join(HERE, "..", "sim")); sys.path.insert(0, HERE)
import numpy as np                       # noqa: E402
import skill_run as K                    # noqa: E402  (registers the demo objects; imports _gl first)
import mujoco                            # noqa: E402
from PIL import Image, ImageDraw, ImageFont   # noqa: E402
import scene as S                        # noqa: E402
import scene_ycb as Y                    # noqa: E402
import tasks as T                        # noqa: E402
import stage as ST                       # noqa: E402
import personas as PSN                   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("log"); ap.add_argument("out", nargs="?")
ap.add_argument("--live", action="store_true"); ap.add_argument("--person", default=None)
ap.add_argument("--label", default=None)
ap.add_argument("--speed", type=int, default=1, help="show the robot's motion at this many times real speed (said on screen)")
ap.add_argument("--stills", default=None, help="comma-separated log frames to save as PNG (for checks)")
ap.add_argument("--stills_prefix", default="/tmp/still_")
ap.add_argument("--stills_cam", default="work", choices=["work", "close"])
ap.add_argument("--max_s", type=float, default=None, help="stop after this many seconds of video (for tests)")
A = ap.parse_args()
L = pickle.load(open(A.log, "rb"))
robot, sk = L["robot"], K.for_robot(L["skill"], L["robot"])
roles = L["roles"]
W, H, FPS = 1280, 720, 30
PANEL = 420; VW = W - PANEL


def _font(n, bold=False):
    import matplotlib
    return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), n)


F1, F2, F3, F4, FS = _font(22, True), _font(17), _font(14), _font(14, True), _font(22, True)
NAMES = {"ur5": "UR5", "mybuddy": "myBuddy 280", "baxter": "Baxter"}
VOICES = _xp("~/assets/voices")
fill = lambda t: t.format(**roles)

# ---------------------------------------------------------------- scene
K.LOOK.clear(); K.LOOK.update(L.get("look", {}))     # the same container shapes the physics used


def phys_xml():
    """The physics scene exactly as skill_run built it (same objects, bins and slots)."""
    xml = Y.scene_xml(robot, L["sim_objs"])
    blue, orange = ".25 .45 .75 1", ".85 .55 .2 1"
    col = lambda k, n: orange if n == "bin_warm" else (blue if ("bin_warm" in L["bins"] and n == "bin_other") else (blue if k == 0 else orange))
    extra = "".join(T.bin_xml(n, xy, L["bin_half"], col(k, n)) for k, (n, xy) in enumerate(L["bins"].items()))
    extra += "".join(T.slot_xml(n, xy) for n, xy in L["slots"].items())
    return xml.replace("  </worldbody>", extra + "\n  </worldbody>", 1)


SC = 0.6 if robot == "mybuddy" else 1.0
TZ = S.TABLE_Z
mach = sk.get("machine") or {}


def machine_xml():
    """Drawn-only props (no collision): a machine tower, its spout and button, and what flows from it."""
    if not mach:
        return "", ""
    bt = K.BUTTON_TOP[robot]
    b = np.array(L["bins"][mach["bowl"]]) if mach.get("bowl") else None
    p = np.array(L["slots"][mach["spout"]])
    q = np.array(L["points"][mach["button"]])
    az = np.radians(155.0)                                       # the work camera's azimuth (WORK below)
    u = np.array([np.cos(az), np.sin(az)])                       # away from the camera: the tower stands behind the spout
    tw = p + u * 0.075 * SC
    th = 0.20 * SC
    nz = p + u * 0.012 * SC                                      # nozzle tip, just inside the glass rim
    top = TZ + (0.085 + 0.045) * SC if robot != "mybuddy" else TZ + 0.085 + 0.03
    ang = np.degrees(np.arctan2(u[1], u[0]))
    arm_len = np.linalg.norm(tw - nz) / 2
    mid = (tw + nz) / 2
    c = mach.get("colour", [1, .7, .15])
    body = mach.get("body_rgba", ".9 .9 .9 1")
    g = (f'<geom name="mx_tower" type="box" pos="{tw[0]:.4f} {tw[1]:.4f} {TZ + th / 2:.4f}" size="{0.03 * SC:.4f} {0.045 * SC:.4f} {th / 2:.4f}" '
         f'euler="0 0 {ang:.1f}" rgba="{body}" contype="0" conaffinity="0"/>'
         f'<geom name="mx_arm" type="box" pos="{mid[0]:.4f} {mid[1]:.4f} {top + 0.012 * SC:.4f}" size="{arm_len:.4f} {0.014 * SC:.4f} {0.010 * SC:.4f}" '
         f'euler="0 0 {ang:.1f}" rgba=".80 .82 .84 1" contype="0" conaffinity="0"/>'
         f'<geom name="mx_nozzle" type="cylinder" pos="{nz[0]:.4f} {nz[1]:.4f} {top:.4f}" size="{0.007 * SC:.4f} {0.012 * SC:.4f}" rgba=".35 .36 .38 1" contype="0" conaffinity="0"/>'
         f'<geom name="mx_stream" type="cylinder" pos="{nz[0]:.4f} {nz[1]:.4f} {(top + TZ + 0.03) / 2:.4f}" size="0.0025 {(top - TZ - 0.03) / 2:.4f}" rgba="{c[0]} {c[1]} {c[2]} 0" contype="0" conaffinity="0"/>'
         + (f'<geom name="mx_pipe" type="capsule" fromto="{b[0]:.4f} {b[1]:.4f} {TZ + 0.006:.4f} {tw[0]:.4f} {tw[1]:.4f} {TZ + 0.006:.4f}" size="{0.006 * SC:.4f}" rgba=".80 .82 .84 1" contype="0" conaffinity="0"/>' if b is not None else "") +
         f'<geom name="mx_bbase" type="box" pos="{q[0]:.4f} {q[1]:.4f} {TZ + bt / 2:.4f}" size="{0.022 * SC:.4f} {0.022 * SC:.4f} {bt / 2:.4f}" rgba=".93 .93 .91 1" contype="0" conaffinity="0"/>'
         f'<geom name="mx_button" type="cylinder" pos="{q[0]:.4f} {q[1]:.4f} {TZ + bt + 0.003:.4f}" size="{0.013 * SC:.4f} 0.003" rgba=".85 .12 .10 1" contype="0" conaffinity="0"/>')
    return "", g


base = phys_xml()
FXS = [e for e in L["events"] if e["kind"] in ("fx_start", "fx_end")]
FILL_ROLES = sorted({f["fill"] for e in FXS if e["kind"] == "fx_start" for f in e.get("fx", []) if "fill" in f})
cup_obj = L["role_obj"].get("cup")
LIQ = {}                                 # role -> (geom name, max height)
FIX_LIQ = []
for r_ in FILL_ROLES:
    if r_ in L["role_obj"]:              # inside an item: a cylinder in the item's body
        ob = L["role_obj"][r_]
        ext = Y.asset_info(roles[r_])["extents_m"]
        rad = 0.85 * min(ext[0], ext[1]) / 2
        i0 = base.index(f'<body name="{ob}" ')
        j = base.index("<freejoint/>", i0) + len("<freejoint/>")
        base = base[:j] + (f'<geom name="lq_{r_}" type="cylinder" pos="0 0 0.004" size="{rad:.4f} 0.001" material="liq_mat" '
                           f'rgba="1 1 1 0" contype="0" conaffinity="0" mass="0" density="0"/>') + base[j:]
        LIQ[r_] = (f"lq_{r_}", ext[2] - 0.012)
    elif r_ in L["bins"]:                # in a bowl, pot or pan: a drawn layer inside its walls
        xy_ = L["bins"][r_]; wl = L.get("look", {}).get(r_, {}).get("wall", T.BIN_H)
        FIX_LIQ.append(f'<geom name="lq_{r_}" type="cylinder" pos="{xy_[0]:.4f} {xy_[1]:.4f} {TZ + 0.005:.4f}" size="{0.85 * L["bin_half"]:.4f} 0.001" material="liq_mat" rgba="1 1 1 0" contype="0" conaffinity="0"/>')
        LIQ[r_] = (f"lq_{r_}", wl - 0.004)
SHELL_A, SHELL_B = '<material name="liq_mat" emission="0.6" specular="0" shininess="0" reflectance="0"/>', ""                 # round containers drawn as smooth tubes (their physics walls are hidden)
for _bn, _lk in L.get("look", {}).items():
    if _lk.get("shape") == "round" and _bn in L["bins"]:
        import trimesh
        _f = os.path.join(HERE, "_tts", f"shell_{_bn}_{L['bin_half']:.3f}_{_lk['wall']:.3f}.stl")
        if not os.path.exists(_f):
            os.makedirs(os.path.dirname(_f), exist_ok=True)
            trimesh.creation.annulus(r_min=L["bin_half"] - 0.002, r_max=L["bin_half"] + 0.002, height=_lk["wall"], sections=64).export(_f)
        _xy = L["bins"][_bn]
        SHELL_A += f'<mesh name="shell_{_bn}" file="{_f}"/>'
        SHELL_B += (f'<geom name="mx_shell_{_bn}" type="mesh" mesh="shell_{_bn}" pos="{_xy[0]:.4f} {_xy[1]:.4f} {TZ + _lk["wall"] / 2:.4f}" '
                    f'rgba="{_lk["rgba"]}" contype="0" conaffinity="0"/>')
POUR = '<geom name="mx_pour" type="cylinder" pos="0 0 -1" size="0.003 0.01" material="liq_mat" rgba="1 1 1 0" contype="0" conaffinity="0"/>'
phys = mujoco.MjModel.from_xml_string(phys_xml())
ho = np.array(L["handover"])
PERSONA = PSN.by_id(A.person) if A.person else PSN.ROSTER[sum(map(ord, sk["name"])) % len(PSN.ROSTER)]
stg = ST.Stage(robot, L["sim_objs"], phys, ho, persona=PERSONA, seed=sum(map(ord, sk["name"])),
               base_xml=base, extra=(machine_xml()[0] + SHELL_A, machine_xml()[1] + POUR + "".join(FIX_LIQ) + SHELL_B))
m, PER = stg.m, stg.person
GLASS_OBJ = {so["name"] for so in L["sim_objs"] if so["label"] == "glass"}
for gi in range(m.ngeom):                 # the glass is see-through; a machine bowl looks like a bowl
    bn = m.body(m.geom_bodyid[gi]).name
    if bn in GLASS_OBJ and not m.geom(gi).name.startswith("lq_"):
        m.geom_rgba[gi] = [0.85, 0.92, 0.97, 0.35]
    if L.get("look", {}).get(bn, {}).get("shape") == "round" and m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_BOX:
        m.geom_rgba[gi][3] = 0.0           # physics wall pieces: the smooth drawn tube stands in their place
    if mach and bn == mach.get("bowl") and not L.get("look", {}).get(bn):
        m.geom_rgba[gi] = [0.95, 0.95, 0.92, 1.0]
# labelled jars: turn only the drawn mesh so the printed word faces the camera at the start (physics unchanged)
for so in L["sim_objs"]:
    if "jar" in so["label"]:
        yaw0 = 2 * np.arctan2(so["quat"][3], so["quat"][0]) - np.radians(float(os.environ.get("LABEL_TURN", "-90")))
        qz = np.array([np.cos(-yaw0 / 2), 0, 0, np.sin(-yaw0 / 2)])
        for gi in range(m.ngeom):
            if m.body(m.geom_bodyid[gi]).name == so["name"] and m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_MESH:
                q_ = np.zeros(4); mujoco.mju_mulQuat(q_, qz, m.geom_quat[gi].copy()); m.geom_quat[gi] = q_
                m.geom_sameframe[gi] = 0          # else MuJoCo keeps the body frame and ignores the turned quat
                p_ = np.zeros(3); mujoco.mju_rotVecQuat(p_, m.geom_pos[gi].copy(), qz); m.geom_pos[gi] = p_
rend = stg.renderer(H, VW)
cam = mujoco.MjvCamera()
TWO = (np.array([0.22, 0.80, TZ + 0.36]), 2.0 if robot != "mybuddy" else 1.8, 116.0, -13.0)
fx = [np.array(v) for v in list(L["bins"].values()) + list(L["slots"].values()) + list(L["points"].values())]
wc = np.mean(fx, 0) if fx else np.array([0.4, 0.0])
WORK = (np.array([wc[0], wc[1], TZ + 0.05]), 1.2 if robot != "mybuddy" else 0.72, 155.0, -40.0)
cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = TWO
pd = mujoco.MjData(phys)
frames = L["frames"]
gid = lambda n: m.geom(n).id
LQG = {r_: (gid(g_), h_) for r_, (g_, h_) in LIQ.items()}
PG = gid("mx_pour")
HIDE_G = {r_: [gi for gi in range(m.ngeom) if m.body(m.geom_bodyid[gi]).name == ob and m.geom_group[gi] != 3 and not m.geom(gi).name.startswith("lq_")]
          for r_, ob in L["role_obj"].items()}
RING = None
LID = None
STREAM = gid("mx_stream") if mach else None
if STREAM is not None:
    m.geom_matid[STREAM] = m.material("liq_mat").id
BUTTON = gid("mx_button") if mach else None

# ---------------------------------------------------------------- what happened, from the log
status = {s["k"]: s for s in L["status"]}
steps = sk["steps"]
drawn_ev = [e for e in L["events"] if e["kind"] == "drawn"]
drawn_end = {e["step"]: e["end"] for e in L["events"] if e["kind"] == "drawn_end"}
press_ev = [e for e in L["events"] if e["kind"] == "press"]
step_start = {}
for e in L["events"]:
    if e["kind"] == "step_start":
        step_start.setdefault(e["step"], e["t"])
k_start_pre = {v: k for k, v in step_start.items()}
cut = len(frames)
if L["complete"] and steps[-1]["do"] == "hand_over":
    o = L["role_obj"][steps[-1]["item"]]
    def obj_pos(q, nm):
        pd.qpos[:] = q; mujoco.mj_kinematics(phys, pd); return pd.xpos[phys.body(nm).id].copy()
    near = [k for k, f in enumerate(frames) if np.linalg.norm(obj_pos(f[1], o) - ho) < 0.06]
    if near:
        cut = near[-1] + 1                # stop before the release: no person exists in the physics
objs_txt = [roles[r] for r in sk["objects"]]
art = lambda w: ("an " if w[0] in "aeiou" else "a ") + w
seen_txt = ", ".join(art(o) for o in objs_txt[:-1]) + f" and {art(objs_txt[-1])}"
pre = [("person", "Hello."), ("robot", "Hello. How can I help you?"), ("person", sk["request"]),
       ("robot", f"I can see {seen_txt} on the table" + ((", and the " + mach["label"] + ".") if mach.get("label") else ".")),
       ("robot", fill(sk["dialogue"]["plan"])), ("person", "Yes, please.")]
failed = next((s for s in L["status"] if not s["ok"]), None)
if L["complete"]:
    post = [("person", sk["dialogue"]["thanks"])]
else:
    st = steps[failed["k"]]
    what = {"put": f"put the {roles.get(st.get('item'), 'item')} where it goes", "press": "press the button",
            "hand_over": f"bring you the {roles.get(st.get('item'), 'item')}"}.get(st["do"], "finish that step")
    why = " It is out of my reach." if "out of reach" in failed["detail"] else ""
    post = [("robot", f"Sorry, I could not {what}.{why} I tried twice, so I stopped."), ("person", sk["dialogue"]["fail_reply"])]
step_lines = {k: fill(s["say"]) for k, s in enumerate(steps) if s.get("say") and k in status}

# one work folder per render, so two renders at once never share the video or voice files
tmp = os.path.join(HERE, "_tts", "run_" + (os.path.splitext(os.path.basename(A.out))[0] if A.out else f"live{os.getpid()}"))
os.makedirs(tmp, exist_ok=True)
TTS_ENGINE = ["Piper TTS"]


def tts(text, who, path):
    model, spk = PERSONA["voice"] if who == "person" else PSN.ROBOT_VOICE
    extra = ["-s", str(spk)] if spk is not None else []
    try:
        subprocess.run([sys.executable, "-m", "piper", "-m", f"{VOICES}/{model}", "-f", path, *extra], input=text.encode(), check=True, capture_output=True)
    except Exception:
        if sys.platform != "win32":
            raise
        gender = "Female" if (who == "person" and PERSONA["gender"] == "female") else "Male"
        TTS_ENGINE[0] = "Windows speech (fallback)"
        ps = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
              f"$s.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::{gender}); $s.Rate = 0; "
              f"$s.SetOutputToWaveFile('{path}'); $s.Speak([Console]::In.ReadToEnd()); $s.Dispose()")
        subprocess.run(["powershell", "-NoProfile", "-Command", ps], input=text.encode(), check=True, capture_output=True)
    with wave.open(path) as w:
        sr = w.getframerate(); x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(float)
    hop = sr // FPS
    env = np.array([np.sqrt(np.mean(x[k:k + hop] ** 2)) for k in range(0, len(x), hop)])
    return len(x) / sr, env / (env.max() + 1e-9)


clips, chat = [], []
TOTAL = [10 ** 9]
NOTE = [""]


# ---------------------------------------------------------------- drawing
def wrap(dr, text, font, width):
    rows, cur = [], ""
    for w_ in text.split():
        t = (cur + " " + w_).strip()
        if dr.textlength(t, font=font) > width:
            rows.append(cur); cur = w_
        else:
            cur = t
    return rows + [cur]


def step_name(s):
    it = roles.get(s.get("item"), s.get("item", ""))
    if s["do"] == "put":
        tn = sk.get("names", {}).get(s["to"], s["to"].replace("_", " "))
        return f"Put the {it} " + (f"under the {tn}" if s["to"].endswith(("spout", "tap")) else f"{'on' if s['to'].startswith(('mat', 'slot')) else 'in'} the {tn}")
    if s["do"] == "press":
        return f"Press the {s['at'].replace('_', ' ')}"
    if s["do"] == "hand_over":
        return f"Hand the {it} to the person"
    if s["do"] == "pour":
        return f"Pour from the {it} into the {roles.get(s['into'], s['into']).replace('_', ' ')}"
    if s["do"] == "stir":
        return f"Stir the {roles.get(s['into'], s['into']).replace('_', ' ')} with the {it}"
    if s["do"] == "drawn":
        return s.get("title") or s.get("say", "drawn effect").rstrip(".")
    return s["do"]


CUR = {"k": -1}
_kinds = [st_["do"] for st_ in steps]
PHYS_TXT = ", ".join(dict.fromkeys({"put": "grasping and placing", "press": "the button press", "pour": "tipping a container",
                                    "stir": "stirring", "hand_over": "the hand-over"}[k_] for k_ in _kinds if k_ != "drawn"))
DRAWN_TXT = sk.get("drawn_txt") or "liquids and heat"


def compose(img, fidx, sub, speaking):
    im = Image.new("RGB", (W, H), (245, 246, 248)); im.paste(Image.fromarray(img), (0, 0))
    dr = ImageDraw.Draw(im, "RGBA")
    dr.rectangle([VW, 0, W, H], fill=(236, 239, 243))
    dr.text((VW + 14, 10), f"Skill: {sk['title']}", font=F1, fill=(30, 40, 55))
    dr.text((VW + 14, 38), "steps run by a CoNSA mind (one cycle per step)", font=F3, fill=(110, 120, 130))
    y = 62
    for k, s in enumerate(steps):
        st = status.get(k)
        if CUR["k"] > k or (CUR["k"] == k and TOTAL[0] == 0):
            mark, col = (("✓", (30, 140, 60)) if st and st["ok"] else ("✗", (200, 50, 40))) if st else ("–", (150, 150, 150))
        elif CUR["k"] == k:
            mark, col = "▶", (30, 90, 190)
        else:
            mark, col = "○", (150, 155, 160)
        if st is None and CUR["k"] >= k:
            mark, col = "–", (150, 150, 150)
        dr.text((VW + 14, y), mark, font=F4, fill=col)
        rows = wrap(dr, f"{k + 1}. {step_name(s)}", F3, PANEL - 120)
        for r_i, r_ in enumerate(rows):
            dr.text((VW + 34, y + 18 * r_i), r_, font=F3 if CUR["k"] != k else F4, fill=(25, 30, 40))
        badge, bc = ("drawn", (200, 120, 20)) if s["do"] == "drawn" else ("physics", (40, 110, 180))
        bw = dr.textlength(badge, font=F3) + 12
        dr.rounded_rectangle([W - bw - 12, y, W - 12, y + 18], 8, fill=bc + (40,), outline=bc)
        dr.text((W - bw - 6, y + 1), badge, font=F3, fill=bc)
        if st and st["tries"] > 1 and CUR["k"] >= k:
            dr.text((VW + 34, y + 18 * len(rows)), "Monitor: step test failed, re-located, tried again", font=F3, fill=(170, 90, 20))
            y += 18
        y += 18 * len(rows) + 8
    y += 6
    dr.line([VW + 12, y, W - 12, y], fill=(200, 205, 212), width=1)
    yb = H - 14
    for f0, who, text in reversed([c for c in chat if c[0] <= fidx][-6:]):
        rows = wrap(dr, text, F2, PANEL - 100); hh = 22 * len(rows) + 30; yb -= hh
        if yb < y + 8:
            break
        left = who == "person"
        x0 = VW + (12 if left else 56); x1 = x0 + PANEL - 72
        dr.rounded_rectangle([x0, yb, x1, yb + hh - 8], 12, fill=(255, 255, 255) if left else (214, 232, 250))
        dr.text((x0 + 10, yb + 5), "Person" if left else f"Robot ({NAMES[robot]}, CoNSA)", font=F4, fill=(90, 100, 115))
        for k_, r_ in enumerate(rows):
            dr.text((x0 + 10, yb + 24 + 22 * k_), r_, font=F2, fill=(20, 25, 30))
    dr.rectangle([0, 0, VW, 64], fill=(20, 28, 40, 210))
    dr.text((18, 8), f"{NAMES[robot]} in simulation  ·  " + (A.label or f"class demo skill '{sk['name']}', seed {L['seed']}"), font=F3, fill=(255, 255, 255))
    dr.text((18, 34), sub or "", font=F3, fill=(190, 205, 225))
    if NOTE[0]:
        rows = wrap(dr, NOTE[0], F4, VW - 60)
        dr.rounded_rectangle([18, 74, VW - 18, 82 + 20 * len(rows)], 10, fill=(255, 240, 200, 235), outline=(200, 120, 20))
        for k_, r_ in enumerate(rows):
            dr.text((28, 78 + 20 * k_), r_, font=F4, fill=(120, 60, 0))
    if speaking:
        who, text = speaking
        rows = wrap(dr, text, FS, VW - 120)
        yy = H - 110 - 30 * len(rows)
        col = (255, 236, 160) if who == "person" else (170, 215, 255)
        for k_, r_ in enumerate(rows):
            tw_ = dr.textlength(r_, font=FS); x0 = (VW - tw_) / 2
            dr.rectangle([x0 - 10, yy + 30 * k_ - 2, x0 + tw_ + 10, yy + 30 * k_ + 28], fill=(0, 0, 0, 150))
            dr.text((x0, yy + 30 * k_), r_, font=FS, fill=col)
    full = fidx < 4 * FPS or TOTAL[0] == 0
    foot = sk["footer"] if (full and sk.get("footer")) else ("Physics: approximate arm and gripper; grasps, placing, the button press and the hand-over are simulated and their outcome is read "
            f"from the physics. Drawn only: {DRAWN_TXT} and the person (no contact, not seen by the robot's camera). "
            "Robot lines are templates filled from the run. A class demo, not an experiment.") if full else \
        ("physics: grasp and place, checked by camera and gripper  ·  person drawn only" if sk.get("kind") == "exercise" else
         f"physics: {PHYS_TXT}  ·  drawn only: {DRAWN_TXT}, person")
    if sk.get("robot_note") and full:
        foot += " " + sk["robot_note"][0].upper() + sk["robot_note"][1:] + "."
    rows = wrap(dr, foot, F3, VW - 30)
    dr.rectangle([0, H - 10 - 18 * len(rows), VW, H], fill=(255, 255, 255, 215))
    for k_, r_ in enumerate(rows):
        dr.text((14, H - 6 - 18 * (len(rows) - k_)), r_, font=F3, fill=(40, 40, 40))
    return np.asarray(im)


from sink import Sink, ffmpeg_exe        # noqa: E402
SINK = Sink(W, H, FPS, out=os.path.join(tmp, "video.mp4") if A.out else None, live=A.live)
_lines = pre + post + [("robot", t) for t in step_lines.values()]
TTS = {}
for _k, (_who, _text) in enumerate(_lines):
    if (_who, _text) not in TTS:
        _p = os.path.join(tmp, f"tts{_k}.wav"); TTS[(_who, _text)] = (_p, *tts(_text, _who, _p))
n = [0]
CAM = {"tgt": TWO}


def cam_step():
    tgt = CAM["tgt"]; k = 0.05
    cam.lookat[:] = np.array(cam.lookat) + k * (tgt[0] - np.array(cam.lookat))
    cam.distance += k * (tgt[1] - cam.distance); cam.azimuth += k * ((tgt[2] - cam.azimuth + 180) % 360 - 180)
    cam.elevation += k * (tgt[3] - cam.elevation)


GEST = {"g": 0.0}
FX = {"stream": 0.0, "button": 0.0}
LEVEL = {r_: [0.0, [1, 1, 1]] for r_ in LIQ}
FX.update(pour=None, pour_a=0.0, stream_col=[1, 1, 1])


def apply_fx():
    for r_, (g_, hmax) in LQG.items():
        lv, col = LEVEL[r_]
        h = max(0.001, lv * hmax)
        z0_ = 0.004 if r_ in L["role_obj"] else TZ + 0.004
        m.geom_size[g_][1] = h / 2; m.geom_pos[g_][2] = z0_ + h / 2
        m.geom_rgba[g_] = [*(0.62 * np.asarray(col)), 0.93 if lv > 0.004 else 0.0]   # dimmed: the top face is lit full on and would wash out
    if STREAM is not None:
        m.geom_rgba[STREAM] = [*FX["stream_col"], 0.9 * FX["stream"]]
    if BUTTON is not None:
        m.geom_rgba[BUTTON][:3] = [0.15, 0.75, 0.2] if FX["button"] > 0 else [0.85, 0.12, 0.10]
    m.geom_rgba[PG][3] = 0.0
    for r_, u_ in HIDE.items():
        for gi_ in HIDE_G.get(r_, []):
            m.geom_rgba[gi_][3] = 1.0 - u_
    if LID is not None:
        m.geom_rgba[LID][3] = 0.95 if FX.get("lid") else 0.0
    if RING is not None:
        h_ = FX.get("heat", 0.0)
        m.geom_rgba[RING][:3] = np.array([.25, .25, .26]) * (1 - h_) + np.array([.95, .25, .05]) * h_
    if FX["pour"] and FX["pour_a"] > 0.05:      # stream from the tipped item's mouth into the target
        src_role, tgt_role, col = FX["pour"]
        ob = L["role_obj"][src_role]
        Rb = pd.xmat[phys.body(ob).id].reshape(3, 3)
        hsrc = Y.asset_info(roles[src_role])["extents_m"][2]
        top = pd.xpos[phys.body(ob).id] + Rb[:, 2] * hsrc
        if tgt_role in L["role_obj"]:
            tb = pd.xpos[phys.body(L["role_obj"][tgt_role]).id]
            end = tb + np.array([0, 0, Y.asset_info(roles[tgt_role])["extents_m"][2] * 0.8])
        else:
            xy_ = (L["bins"].get(tgt_role) or L["slots"].get(tgt_role)); end = np.array([xy_[0], xy_[1], TZ + 0.02])
        v = end - top; ln = float(np.linalg.norm(v))
        if top[2] > end[2] and ln < 0.2:
            z = v / ln; x = np.cross([0, 0, 1.0], z); x = x / (np.linalg.norm(x) + 1e-9) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0, 0])
            y = np.cross(z, x); q = np.zeros(4); mujoco.mju_mat2Quat(q, np.column_stack([x, y, z]).flatten())
            m.geom_pos[PG] = (top + end) / 2; m.geom_quat[PG] = q; m.geom_size[PG] = [0.003, ln / 2, 0]
            m.geom_rgba[PG] = [*col, 0.85 * FX["pour_a"]]


def emit(q, sub, speaking=None, jaw=0.0, look=None, hand=None):
    pd.qpos[:] = q; mujoco.mj_kinematics(phys, pd)
    PER.state["t"] = n[0] / FPS
    want = 1.0 if (speaking and speaking[0] == "person" and hand is None) else 0.0
    GEST["g"] += 0.08 * (want - GEST["g"]); PER.state["gesture"] = GEST["g"]; PER.state["nod"] = 0.0
    PER.state["jaw"] = jaw
    PER.state["look"] = look if look is not None else pd.xpos[phys.body("hand").id].copy()
    PER.state["hand"] = hand
    cam_step(); apply_fx()

    def draw():
        dd = stg.sync(pd); rend.update_scene(dd, cam); return compose(rend.render(), n[0], sub, speaking)
    SINK.write(draw); n[0] += 1
    if A.max_s and n[0] >= A.max_s * FPS:
        SINK.close(hold=False); print("stopped at --max_s"); sys.exit(0)


SPEAK = {"until": -1, "line": None}


def start_line(who, text):
    p, dur, env = TTS[(who, text)]
    clips.append((n[0], p)); chat.append((n[0], who, text)); SINK.play(p)
    SPEAK.update(until=n[0] + int(dur * FPS) + 6, line=(who, text), env=env, f0=n[0])
    return dur


def say(who, text, q, sub, gap=0.4, hand=None):
    dur = start_line(who, text)
    for k in range(int((dur + gap) * FPS)):
        env = SPEAK["env"]
        jaw = 0.22 * float(env[k]) if (who == "person" and k < len(env)) else 0.0
        emit(q, sub, (who, text) if k < dur * FPS + 6 else None, jaw=jaw, hand=hand)


HIDE = {}                                 # role -> how far it has faded (a drawn effect)
WIN = []                                  # (start frame, end frame, fx list)
_open = None
for e in FXS:
    if e["kind"] == "fx_start":
        _open = e
    elif _open is not None:
        WIN.append((_open["t"], e["t"], _open.get("fx", []))); _open = None
press_t = [e["t"] for e in press_ev]
_from = {}


def fx_at(fi):
    """Drawn effects at log frame fi: liquid levels rise linearly over each window."""
    FX["button"] = 1 if (press_t and any(0 <= fi - pt < 3 * FPS for pt in press_t)) else 0
    stream, pour, heat = 0.0, None, 0.0
    FX["lid"] = any(a0 - 20 <= fi < a1 + 10 and any(f.get("blend") for f in fx) for a0, a1, fx in WIN)
    if any(a0 <= fi < a1 and any(f.get("blend") for f in fx) for a0, a1, fx in WIN):
        FX["button"] = 1
    for a0, a1, fx in WIN:
        for f in fx:
            for r_ in f.get("hide", []):
                HIDE[r_] = 0.0 if fi < a0 else min(1.0, (fi - a0) / max(1, (a1 - a0) * 0.8))
    for a0, a1, fx in WIN:
        for f in fx:
            if "fill" in f and f["fill"] in LEVEL:
                key = (a0, f["fill"])
                if fi >= a0 and key not in _from:
                    _from[key] = LEVEL[f["fill"]][0]
                if a0 <= fi:
                    u = min(1.0, (fi - a0) / max(1, a1 - a0 - 8))
                    LEVEL[f["fill"]] = [_from[key] + u * (f["to"] - _from[key]), f["colour"]]
        if a0 <= fi < a1:
            for f in fx:
                if f.get("stream"):
                    stream = 1.0; FX["button"] = 1
                    fc = next((g["colour"] for g in fx if "fill" in g), [1, 1, 1]); FX["stream_col"] = fc
                if f.get("heat"):
                    heat = 1.0; FX["button"] = 1
                if "pour" in f:
                    tgt = next((g["fill"] for g in fx if "fill" in g), None) or CUR.get("into")
                    pour = (f["pour"], tgt, f["colour"])
    FX["stream"] = FX["stream"] + 0.15 * (stream - FX["stream"])
    FX["heat"] = FX.get("heat", 0.0) + 0.05 * (heat - FX.get("heat", 0.0))
    FX["pour"] = pour or FX["pour"]
    FX["pour_a"] = FX["pour_a"] + 0.25 * ((1.0 if pour else 0.0) - FX["pour_a"])


q0 = frames[0][1]
pd.qpos[:] = q0; mujoco.mj_kinematics(phys, pd)
_ip = [pd.xpos[phys.body(o).id].copy() for o in L["role_obj"].values() if o in [phys.body(b).name for b in range(phys.nbody)]]
_ip += [np.array([*v, TZ]) for v in list(L["bins"].values()) + list(L["slots"].values()) + list(L["points"].values())]
_ic = np.mean(_ip, 0) if _ip else np.array([wc[0], wc[1], TZ])
_sp = max(float(np.max(np.linalg.norm(np.array(_ip)[:, :2] - _ic[:2], axis=1))), 0.08) if _ip else 0.15
# the close shot looks down steeply, so a tall jug or jar does not hide the small items behind it
CLOSE = (np.array([_ic[0], _ic[1], TZ + 0.03]), float(np.clip(3.2 * _sp + 0.15, 0.42, 1.05)) * (0.8 if robot == "mybuddy" else 1.0), 155.0, -50.0)
if A.stills:
    want = sorted(int(x) for x in A.stills.split(","))
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = CLOSE if A.stills_cam == "close" else WORK
    for fi in range(max(want) + 1):
        t, q, cod, sk_k = frames[fi]
        if fi in k_start_pre:
            CUR["k"] = k_start_pre[fi]; CUR["into"] = steps[CUR["k"]].get("into")
        fx_at(fi)
        if fi in want:
            pd.qpos[:] = q; mujoco.mj_kinematics(phys, pd); apply_fx()
            dd = stg.sync(pd); rend.update_scene(dd, cam)
            Image.fromarray(compose(rend.render(), 10 ** 6, f"log frame {fi}", None)).save(f"{A.stills_prefix}{fi}.png")
    sys.exit(0)
q0 = frames[0][1]
for _ in range(int(0.8 * FPS)):
    emit(q0, "")
for who, text in pre:
    if text.startswith("I can see"):
        CAM["tgt"] = CLOSE
    say(who, text, q0, "Perceived (real run): " + ", ".join(objs_txt) if text.startswith("I can see") else "")
CAM["tgt"] = WORK
k_start = {v: k for k, v in step_start.items()}
rest = PER.p0 + PER.R0 @ np.array([0.38, -0.12, 0.02])
alpha, hand = 0.0, None
last = steps[-1]
for fi, (t, q, cod, sk_k) in enumerate(frames[:cut]):
    if fi in k_start:
        CUR["k"] = k_start[fi]
        s = steps[CUR["k"]]
        NOTE[0] = s.get("note", "") if s["do"] == "drawn" else ""
        if CUR["k"] in step_lines and SPEAK["until"] < n[0]:
            start_line("robot", step_lines[CUR["k"]])
        CAM["tgt"] = TWO if s["do"] == "hand_over" else WORK
        CUR["into"] = s.get("into")
    fx_at(fi)
    spk = SPEAK["line"] if SPEAK["until"] >= n[0] else None
    if L["complete"] and last["do"] == "hand_over" and CUR["k"] == len(steps) - 1:
        o = pd.xpos[phys.body(L["role_obj"][last["item"]]).id].copy()
        if np.linalg.norm(o - ho) < 0.15:
            alpha = min(1.0, alpha + 1 / (1.5 * FPS))
        to_p = PER.p0[:2] - o[:2]; to_p /= np.linalg.norm(to_p)
        htgt = o + np.array([to_p[0] * 0.075, to_p[1] * 0.075, -0.045])
        sm = alpha * alpha * (3 - 2 * alpha)
        hand = None if alpha < 0.02 else (1 - sm) * rest + sm * htgt
    if A.speed > 1 and fi % A.speed and fi not in k_start:
        continue
    stage = {"Perceive": "remember", "Rules": "apply", "Execute": "apply", "Monitor": "analyze"}.get(cod, "")
    emit(q, f"Step {CUR['k'] + 1}/{len(steps)} on the physics (sim time {t:5.1f} s{f', shown at {A.speed}x speed' if A.speed > 1 else ''})  ·  codelet: {cod or '-'}" + (f" ({stage})" if stage else ""),
         spk, look=None, hand=hand)
qe = frames[cut - 1][1]
CUR["k"] = len(steps)
NOTE[0] = ""
CAM["tgt"] = TWO
outcome = "skill complete" if L["complete"] else f"stopped at step {failed['k'] + 1}: {failed['detail']}"
for who, text in post:
    say(who, text, qe, f"Outcome read from physics: {outcome}", hand=hand)
TOTAL[0] = 0
for _ in range(int(3.0 * FPS)):
    emit(qe, f"Outcome read from physics: {outcome}", hand=hand)
SINK.close(hold=not A.out)
if not A.out:
    sys.exit(0)
dur = n[0] / FPS
inputs, filt = [], []
for k, (f0, p) in enumerate(clips):
    inputs += ["-i", p]; filt.append(f"[{k + 1}:a]adelay={int(1000 * f0 / FPS)}|{int(1000 * f0 / FPS)}[a{k}]")
fc = ";".join(filt) + f";{''.join(f'[a{k}]' for k in range(len(filt)))}amix=inputs={len(filt)}:normalize=0,apad,atrim=0:{dur:.2f}[aout]"
subprocess.run([ffmpeg_exe(), "-loglevel", "error", "-y", "-i", os.path.join(tmp, "video.mp4"), *inputs, "-filter_complex", fc,
                "-map", "0:v", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", A.out], check=True)
print("WROTE", A.out, f"{dur:.1f}s", "complete" if L["complete"] else outcome)
