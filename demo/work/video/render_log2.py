"""Render a logged CoNSA run (trace_run.py) as a two-way conversation video.

The 3D view is the logged physics state, frame by frame (the physics is not re-run),
drawn with the shared realistic look (vis/stage.py): the robot's real meshes, a Robotiq
2F-85 on the physics pads, a furnished room and a seated person who is drawn only.
The person speaks (lips move with her voice), the robot answers, the person reacts.
Robot lines are templates filled with the run's real perception, decision and outcome.
Usage: python render_log2.py LOG.pkl OUT.mp4 [--tag " · ..."]"""
import os, sys, pickle, subprocess, wave, argparse

_xp = lambda p: os.path.join(os.environ.get("CONSA_HOME", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), p[2:]) if p.startswith("~/") else os.path.expanduser(p)  # package root
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"): os.environ.setdefault("MUJOCO_GL", "egl"); os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _xp("~/work/sim")); sys.path.insert(0, _xp("~/work/vis")); sys.path.insert(0, HERE)
import numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont
import scene as S, stage as ST

ap = argparse.ArgumentParser(); ap.add_argument("log"); ap.add_argument("out", nargs="?"); ap.add_argument("--tag", default=""); ap.add_argument("--exp", default="F7")
ap.add_argument("--live", action="store_true", help="play in a window with sound (also writes OUT if given)")
ap.add_argument("--person", default=None, help="P1..P6 instead of the experiment's fixed person")
ap.add_argument("--label", default=None, help="header text instead of 'experiment ...'")
A = ap.parse_args()
L = pickle.load(open(A.log, "rb"))
robot, ep, res = L["robot"], L["episode"], L["result"]
W, H, FPS = 1280, 720, 30
PANEL = 400; VW = W - PANEL
def _font(n, bold=False):
    import matplotlib
    return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), n)
F = lambda n, b=False: _font(n, b)
F1, F2, F3, F4, FS = F(24, True), F(19), F(15), F(15, True), F(22, True)
NAMES = {"ur5": "UR5", "mybuddy": "myBuddy 280", "baxter": "Baxter"}
VOICES = _xp("~/assets/voices")

# ---------------------------------------------------------------- scene
phys = mujoco.MjModel.from_xml_string(S.scene_xml(robot, L["sim_objs"]))
ho = np.array(L["handover"])
import personas as PSN
PERSONA = PSN.by_id(A.person) if A.person else PSN.for_experiment(A.exp)
stg = ST.Stage(robot, L["sim_objs"], phys, ho, persona=PERSONA, seed=sum(map(ord, A.exp)))
m, PER = stg.m, stg.person
rend = stg.renderer(H, VW)
cam = mujoco.MjvCamera()
head = PER.p0 + PER.R0 @ np.array([0.0, 0, 0.72])
TWO = (np.array([0.22, 0.80, S.TABLE_Z + 0.36]), 2.0 if robot != "mybuddy" else 1.8, 116.0, -13.0)
cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = TWO
pd = mujoco.MjData(phys)
frames = L["frames"]
name = L["label_to_name"].get(res.get("decided")) if res.get("decided") else None
def obj_pos(q, nm):
    pd.qpos[:] = q; mujoco.mj_kinematics(phys, pd); return pd.xpos[phys.body(nm).id].copy()
cut = len(frames)
if name is not None and res.get("physical") == "handed_over":
    near = [k for k, f in enumerate(frames) if np.linalg.norm(obj_pos(f[1], name) - ho) < 0.06]
    if near: cut = near[-1] + 1                     # stop before the release: no person exists in the physics
lift_frame = None
if name is not None:
    z0 = obj_pos(frames[0][1], name)[2]
    lift_frame = next((k for k, f in enumerate(frames[:cut]) if obj_pos(f[1], name)[2] > z0 + 0.03), None)

# ---------------------------------------------------------------- dialogue (templates filled from the run)
objs = [o for o in L["objects"] if o in L["label_to_name"]]     # what is really on this robot's table
art = lambda w: ("an " if w[0] in "aeiou" else "a ") + w
ranking = next((e["summary"] for e in L["events"] if e["kind"] == "write" and e["memory"] == "ranking"), "")
dec = res.get("decided")
pre = [("person", "Hello."), ("robot", "Hello. How can I help you?"), ("person", ep["utterance"]),
       ("robot", "I can see " + ", ".join(art(o) for o in objs[:-1]) + f" and {art(objs[-1])} on the table.")]
if dec:
    pre += [("robot", f"I will bring you the {dec}."), ("person", "Yes, please.")]
else:
    expl = res.get("explanation") or ""
    why = {"cannot_lift": "is too heavy for me to lift", "out_of_reach": "is out of my reach",
           "cannot_grasp": "is too wide for my gripper"}
    refused = next(((f.split()[1], why[f.split()[0]]) for f in expl.split(": ")[1:2] for k in why if f.startswith(k)), None)
    if refused:     # the feasibility rules vetoed the best choice: say why (from the rule firings)
        pre += [("robot", f"The {refused[0].rsplit('_', 1)[0].replace('_', ' ')} {refused[1]}, so I will not try."),
                ("person", "All right, never mind.")]
    else:
        pre += [("robot", "I don't think anything here is right for that."), ("person", "All right, never mind.")]
post = []
if dec and res.get("physical") == "handed_over":
    post += [("robot", f"Here is your {dec}."),
             ("person", "Thank you." if ep.get("gold") is None else "Thank you, that's the one I wanted." if dec == ep.get("gold") else f"Thanks, but I wanted the {ep.get('gold') or 'nothing'}.")]
elif dec:
    post += [("robot", {"dropped": f"Sorry, the {dec} slipped.", "grasp_failed": f"Sorry, I could not lift the {dec}.",
                        "unreachable": f"Sorry, I can't reach the {dec}."}.get(res.get("physical"), "Sorry, that did not work.")),
             ("person", "That's all right.")]

tmp = os.path.join(HERE, "_tts2"); os.makedirs(tmp, exist_ok=True)
TTS_ENGINE = ["Piper TTS"]
def tts(text, who, path):
    model, spk = PERSONA["voice"] if who == "person" else PSN.ROBOT_VOICE
    extra = ["-s", str(spk)] if spk is not None else []
    try:
        subprocess.run([sys.executable, "-m", "piper", "-m", f"{VOICES}/{model}", "-f", path, *extra], input=text.encode(), check=True, capture_output=True)
    except Exception as e:
        if sys.platform != "win32":
            raise
        # fallback on Windows: the built-in speech voices (System.Speech), chosen by gender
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
TOTAL = [10 ** 9]        # (frame, wav) ; (frame, who, text)

# ---------------------------------------------------------------- drawing
def wrap(dr, text, font, width):
    rows, cur = [], ""
    for w_ in text.split():
        t = (cur + " " + w_).strip()
        if dr.textlength(t, font=font) > width: rows.append(cur); cur = w_
        else: cur = t
    return rows + [cur]
def compose(img, fidx, sub, speaking):
    im = Image.new("RGB", (W, H), (245, 246, 248)); im.paste(Image.fromarray(img), (0, 0))
    dr = ImageDraw.Draw(im, "RGBA")
    dr.rectangle([VW, 0, W, H], fill=(236, 239, 243))
    dr.text((VW + 16, 14), "Conversation", font=F1, fill=(30, 40, 55))
    dr.text((VW + 16, 46), f"two voices, both synthetic ({TTS_ENGINE[0]})", font=F3, fill=(110, 120, 130))
    y = H - 20
    for f0, who, text in reversed([c for c in chat if c[0] <= fidx][-8:]):
        rows = wrap(dr, text, F2, PANEL - 90); hh = 26 * len(rows) + 34; y -= hh
        if y < 80: break
        left = who == "person"
        x0 = VW + (14 if left else 60); x1 = x0 + PANEL - 74
        dr.rounded_rectangle([x0, y, x1, y + hh - 8], 14, fill=(255, 255, 255) if left else (214, 232, 250))
        dr.text((x0 + 12, y + 6), "Person" if left else f"Robot ({NAMES[robot]}, CoNSA)", font=F4, fill=(90, 100, 115))
        for k, r_ in enumerate(rows): dr.text((x0 + 12, y + 28 + 26 * k), r_, font=F2, fill=(20, 25, 30))
    dr.rectangle([0, 0, VW, 64], fill=(20, 28, 40, 210))
    dr.text((18, 8), f"{NAMES[robot]} in simulation  ·  " + (A.label or f"experiment {A.exp}, household {L['household']}, request {L['i']}, seed {L['seed']}") + A.tag, font=F3, fill=(255, 255, 255))
    dr.text((18, 34), sub or "", font=F3, fill=(190, 205, 225))
    if speaking:      # subtitle of the current line
        who, text = speaking
        rows = wrap(dr, text, FS, VW - 120)
        yy = H - 120 - 30 * len(rows)
        col = (255, 236, 160) if who == "person" else (170, 215, 255)
        for k, r_ in enumerate(rows):
            tw_ = dr.textlength(r_, font=FS); x0 = (VW - tw_) / 2
            dr.rectangle([x0 - 10, yy + 30 * k - 2, x0 + tw_ + 10, yy + 30 * k + 28], fill=(0, 0, 0, 150))
            dr.text((x0, yy + 30 * k), r_, font=FS, fill=col)
        tag = "Person speaking" if who == "person" else "Robot speaking"
        dr.rounded_rectangle([18, 76, 18 + dr.textlength(tag, font=F4) + 24, 104], 10, fill=(0, 0, 0, 150))
        dr.text((30, 81), tag, font=F4, fill=col)
    full = fidx < 4 * FPS or TOTAL[0] == 0
    foot = ("Physics: approximate arm and gripper; drawn: real robot and Robotiq 2F-85 meshes on the logged motion. The person is drawn only "
            "(no contact, not seen by the robot's camera). Robot lines are templates filled with the run's real perception, decision and outcome; "
            "speech recognition is not part of the test (the request text goes in directly).") if full else "person drawn only  ·  robot lines: templates filled from the real run"
    rows = wrap(dr, foot, F3, VW - 30)
    dr.rectangle([0, H - 10 - 19 * len(rows), VW, H], fill=(255, 255, 255, 210))
    for k, r_ in enumerate(rows): dr.text((14, H - 6 - 19 * (len(rows) - k)), r_, font=F3, fill=(40, 40, 40))
    return np.asarray(im)

from sink import Sink
SINK = Sink(W, H, FPS, out=os.path.join(tmp, "video.mp4") if A.out else None, live=A.live)
# all lines are synthesised before anything plays, so live speech is not delayed
_lines = pre + post + ([("robot", f"Picking up the {dec}.")] if dec else [])
TTS = {}
for _k, (_who, _text) in enumerate(_lines):
    _p = os.path.join(tmp, f"tts{_k}.wav"); TTS[(_who, _text)] = (_p, *tts(_text, _who, _p))
n = [0]
CAM = {"tgt": TWO}
def cam_step():
    tgt = CAM["tgt"]; k = 0.06
    cam.lookat[:] = np.array(cam.lookat) + k * (tgt[0] - np.array(cam.lookat))
    cam.distance += k * (tgt[1] - cam.distance); cam.azimuth += k * ((tgt[2] - cam.azimuth + 180) % 360 - 180); cam.elevation += k * (tgt[3] - cam.elevation)
GEST = {"g": 0.0, "nod": 0.0}
def emit(q, sub, speaking=None, jaw=0.0, look=None, hand=None):
    pd.qpos[:] = q; mujoco.mj_kinematics(phys, pd)
    PER.state["t"] = n[0] / FPS
    want = 1.0 if (speaking and speaking[0] == "person" and hand is None) else 0.0
    GEST["g"] += 0.08 * (want - GEST["g"]); PER.state["gesture"] = GEST["g"]; PER.state["nod"] = GEST["nod"]
    PER.state["jaw"] = jaw
    PER.state["look"] = look if look is not None else pd.xpos[phys.body("hand").id].copy()
    PER.state["hand"] = hand
    cam_step()
    def draw():
        dd = stg.sync(pd); rend.update_scene(dd, cam); return compose(rend.render(), n[0], sub, speaking)
    SINK.write(draw); n[0] += 1
def say(who, text, q, sub, gap=0.4, hand=None):
    p, dur, env = TTS[(who, text)]
    clips.append((n[0], p)); chat.append((n[0], who, text)); SINK.play(p)
    for k in range(int((dur + gap) * FPS)):
        jaw = 0.22 * float(env[k]) if (who == "person" and k < len(env)) else 0.0
        emit(q, sub, (who, text) if k < dur * FPS + 6 else None, jaw=jaw, hand=hand)

q0 = frames[0][1]
for _ in range(int(0.8 * FPS)): emit(q0, "")
for k, (who, text) in enumerate(pre):
    sub = (f"CoNSA reasoner scores (real run): {ranking}" if who == "robot" and text.startswith("I will") else
           "Perceived (real run): " + ", ".join(objs) if text.startswith("I can see") else "")
    say(who, text, q0, sub)
rest = PER.p0 + PER.R0 @ np.array([0.38, -0.12, 0.02])
alpha = 0.0; spoke = False
for k, (t, q, cod) in enumerate(frames[:cut]):
    if not spoke and dec:
        p = TTS[("robot", f"Picking up the {dec}.")][0]
        clips.append((n[0], p)); chat.append((n[0], "robot", f"Picking up the {dec}.")); spoke = n[0]; SINK.play(p)
    if lift_frame is not None and k >= lift_frame: alpha = min(1.0, alpha + 1 / (2.0 * FPS))
    o = obj_pos(q, name) if name else None
    if name and lift_frame is None or (lift_frame is not None and k < lift_frame):
        CAM["tgt"] = ((o + np.array([0, 0, 0.05])) if o is not None else TWO[0], 1.0, 150.0, -16.0)
    else:
        CAM["tgt"] = TWO
    if o is not None:
        to_p = PER.p0[:2] - o[:2]; to_p /= np.linalg.norm(to_p); htgt = o + np.array([to_p[0] * 0.075, to_p[1] * 0.075, -0.045])
    else: htgt = ho
    sm = alpha * alpha * (3 - 2 * alpha)
    hand = None if alpha < 0.02 else (1 - sm) * rest + sm * htgt
    spk = ("robot", f"Picking up the {dec}.") if (spoke is not False and n[0] - spoke < 1.6 * FPS) else None
    emit(q, f"Executing on the physics (sim time {t:5.2f} s)  ·  codelet: {cod or '-'}", spk, look=o, hand=hand)
qe = frames[cut - 1][1]
CAM["tgt"] = TWO
for who, text in post:
    GEST["nod"] = 1.0 if (who == "person" and dec == ep.get("gold")) else 0.0
    say(who, text, qe, f"Outcome read from physics: {res.get('physical', '').replace('_', ' ')}", hand=hand)
GEST["nod"] = 0.0; TOTAL[0] = 0
for _ in range(int(3.0 * FPS)): emit(qe, f"Outcome read from physics: {res.get('physical', '').replace('_', ' ')}", hand=hand)
SINK.close(hold=not A.out)
if not A.out:
    sys.exit(0)
# ---------------------------------------------------------------- audio mix
dur = n[0] / FPS
inputs, filt = [], []
for k, (f0, p) in enumerate(clips):
    inputs += ["-i", p]; filt.append(f"[{k + 1}:a]adelay={int(1000 * f0 / FPS)}|{int(1000 * f0 / FPS)}[a{k}]")
fc = ";".join(filt) + f";{''.join(f'[a{k}]' for k in range(len(filt)))}amix=inputs={len(filt)}:normalize=0,apad,atrim=0:{dur:.2f}[aout]"
from sink import ffmpeg_exe
subprocess.run([ffmpeg_exe(), "-loglevel", "error", "-y", "-i", os.path.join(tmp, "video.mp4"), *inputs, "-filter_complex", fc,
                "-map", "0:v", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", A.out], check=True)
print("WROTE", A.out, f"{dur:.1f}s", "result", res)
