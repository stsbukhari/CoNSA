"""Data-flow video: one logged CoNSA run (trace_run.py) replayed on the reference-architecture
diagram (arch_fig1). Codelets light up in the order they ran; dots show memory objects being
read (blue) and written (orange) with the real values from the log; Bloom stages light up as
the cycle passes them; codelets that did not run are shown greyed out. The right panel shows
the simulation at the same moment (drawn person, real robot meshes on the logged physics).
Time is slowed down for the codelet steps (they take milliseconds); execution plays at the
logged simulation speed.
Usage: python flow_video.py LOG.pkl OUT.mp4 [--exp F7] [--tag "..."]"""
import os, sys, pickle, subprocess, argparse, io

_xp = lambda p: os.path.join(os.environ.get("CONSA_HOME", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), p[2:]) if p.startswith("~/") else os.path.expanduser(p)  # package root
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"): os.environ.setdefault("MUJOCO_GL", "egl")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _xp("~/work/sim")); sys.path.insert(0, _xp("~/work/vis"))
sys.path.insert(0, _xp("~/work/fig")); sys.path.insert(0, HERE)
import numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont, ImageFilter
ap = argparse.ArgumentParser(); ap.add_argument("log"); ap.add_argument("out", nargs="?"); ap.add_argument("--live", action="store_true"); ap.add_argument("--person", default=None); ap.add_argument("--label", default=None); ap.add_argument("--exp", default="F7"); ap.add_argument("--tag", default=""); ap.add_argument("--max_s", type=float, default=1e9)
A = ap.parse_args()
L = pickle.load(open(A.log, "rb")); ep, res = L["episode"], L["result"]
W, H, FPS = 1920, 1080, 30
def _font(n, bold=False):
    import matplotlib
    return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), n)
F = lambda n, b=False: _font(n, b)

# ------------------------------------------------------------------ base diagram and geometry
import style
ns = {}
_save = style.save; style.save = lambda fig, path: None
src = open(_xp("~/work/fig/arch_fig1_reference_architecture.py")).read()
exec(compile(src, "arch_fig1", "exec"), ns)
style.save = _save
fig, ax = ns["fig"], ns["ax"]
DW0 = 1240
dpi = DW0 / fig.get_size_inches()[0]
buf = io.BytesIO(); fig.savefig(buf, dpi=dpi, format="png"); buf.seek(0)
base = Image.open(buf).convert("RGB"); DW, DH = base.size
fig.set_dpi(dpi); fig.canvas.draw()
def px(x, y):
    X, Y = ax.transData.transform((x, y)); return X, DH - Y
def rect(x, y, w, h):
    x0, y1 = px(x, y); x1, y0 = px(x + w, y + h); return [x0, y0, x1, y1]
cw, gap, n6 = ns["cw"], ns["gap"], ns["n"]; colx = ns["colx"]
COD = {nm: rect(c[0] - (cw - 0.012) / 2, c[1], cw - 0.012, 0.026) for nm, c in ns["centers"].items()}
STAGES = [s for s, _ in ns["stages"]]
STG = {s: rect(colx(i), ns["sy"], cw, 0.034) for i, s in enumerate(STAGES)}
STAGE_OF = {nm: s for s, cods in ns["stages"] for nm, _ in cods}
MEMN = [m_[0] for m_ in ns["mems"]]
MEMR = {nm: rect(colx(i), ns["my"], cw, 0.1) for i, nm in enumerate(MEMN)}
ENV = {k: rect(colx(i) + 0.006, ns["ty"] + 0.01, cw - 0.012, 0.036) for i, k in enumerate(["camera", "person", "arm"])}
WS = rect(ns["L"], ns["wy"], ns["BR"] - ns["L"], 0.032)
MEMOF = {"request": "Sensory", "percepts": "Sensory", "candidates": "Sensory", "evidence": "Working", "llm_prompt": "Working", "facts": "Working", "situation": "Working", "features": "Working", "ranking": "Working",
         "decision": "Working", "firings": "Working", "llm_info": "Working", "episodic": "Episodic", "robot": "Motor", "outcome": "Motor",
         "learning": "Procedural", "plan": "Procedural"}
SHORT = lambda c: c.replace("Codelet", "")

# ------------------------------------------------------------------ timeline from the log
ev = L["events"]
steps, pend, k = [], [], 0
for e in ev:
    if e["kind"] == "write": pend.append(e)
    elif e["kind"] == "step":
        steps.append(dict(cod=SHORT(e["codelet"]), ran=e["ran"], act=e["activation"], reads=e["reads"], writes=[p for p in pend if p["codelet"] == e["codelet"]]))
        pend = [p for p in pend if p["codelet"] != e["codelet"]]
    elif e["kind"] == "workspace":
        steps.append(dict(ws=SHORT(e["codelet"])))

# ------------------------------------------------------------------ right panel: the simulation
import scene as S, stage as ST, personas as PSN
PERS = PSN.by_id(A.person) if A.person else PSN.for_experiment(A.exp)
phys = mujoco.MjModel.from_xml_string(S.scene_xml(L["robot"], L["sim_objs"]))
stg = ST.Stage(L["robot"], L["sim_objs"], phys, np.array(L["handover"]), persona=PERS, seed=sum(map(ord, A.exp)))
PW = W - DW - 30; PW -= PW % 2; PH = int(PW * 0.72) // 2 * 2
rend = stg.renderer(PH, PW); cam = mujoco.MjvCamera()
cam.lookat[:] = [0.22, 0.80, S.TABLE_Z + 0.36]; cam.distance = 2.0; cam.azimuth = 116; cam.elevation = -13
pd = mujoco.MjData(phys); frames = L["frames"]
name = L["label_to_name"].get(res.get("decided")) if res.get("decided") else None
def sim_view(q, t, hand_k=0.0):
    pd.qpos[:] = q; mujoco.mj_kinematics(phys, pd)
    P = stg.person; P.state["t"] = t; P.state["look"] = pd.xpos[phys.body("hand").id].copy()
    if hand_k > 0.02 and name:
        o = pd.xpos[phys.body(name).id]; to_p = P.p0[:2] - o[:2]; to_p /= np.linalg.norm(to_p)
        tgt = o + np.array([to_p[0] * 0.075, to_p[1] * 0.075, -0.045]); rest = P.p0 + P.R0 @ np.array([0.38, -0.12, 0.02])
        s_ = hand_k * hand_k * (3 - 2 * hand_k); P.state["hand"] = (1 - s_) * rest + s_ * tgt
    else:
        P.state["hand"] = None
    rend.update_scene(stg.sync(pd), cam); return Image.fromarray(rend.render())

# ------------------------------------------------------------------ drawing
f_big, f_mid, f_sm, f_b = F(30, True), F(22), F(19), F(20, True)
faded = Image.blend(base, Image.new("RGB", base.size, (255, 255, 255)), 0.35)
ACT, READ, WRITE = (255, 170, 30), (40, 120, 220), (235, 110, 20)
state = dict(done_stages=set(), lit=set(), ws=[], log=[], mem_flash={}, idle=set(), bubble=None, t=0.0)
def frame(active=None, dots=(), view=None, banner=""):
    im = faded.copy(); dr = ImageDraw.Draw(im, "RGBA")
    for s in STAGES:
        r = STG[s]
        if s in state["done_stages"]: dr.rounded_rectangle(r, 10, outline=(90, 200, 120), width=5)
        if active and STAGE_OF.get(active) == s: dr.rounded_rectangle([r[0] - 4, r[1] - 4, r[2] + 4, r[3] + 4], 12, outline=ACT, width=7)
    for nm in state["idle"]:
        r = COD[nm]; dr.rounded_rectangle(r, 8, fill=(200, 200, 200, 200))
    for nm in state["lit"]:
        dr.rounded_rectangle(COD[nm], 8, outline=(90, 200, 120), width=3)
    if active:
        r = COD[active]; dr.rounded_rectangle([r[0] - 5, r[1] - 5, r[2] + 5, r[3] + 5], 10, fill=(255, 200, 80, 90), outline=ACT, width=6)
    for mem, a in list(state["mem_flash"].items()):
        r = MEMR[mem]; dr.rounded_rectangle(r, 10, outline=(235, 110, 20, int(255 * a)), width=6)
    for (p0, p1, u, col, lab) in dots:
        x = p0[0] + (p1[0] - p0[0]) * u; y = p0[1] + (p1[1] - p0[1]) * u
        dr.line([p0, (x, y)], fill=col + (110,), width=4); dr.ellipse([x - 11, y - 11, x + 11, y + 11], fill=col)
        if lab and u > 0.35:
            tw = dr.textlength(lab, font=f_sm); lx = min(max(x + 16, 10), DW - tw - 10)
            dr.rounded_rectangle([lx - 6, y - 16, lx + tw + 6, y + 14], 6, fill=(255, 255, 255, 235), outline=col)
            dr.text((lx, y - 13), lab, font=f_sm, fill=(20, 20, 20))
    if state["ws"]:
        txt = "  ›  ".join(state["ws"]); dr.rounded_rectangle([WS[0], WS[1], WS[2], WS[3]], 8, fill=(245, 245, 245, 235))
        dr.text((WS[0] + 12, WS[1] + 6), "stage winners: " + txt, font=f_sm, fill=(30, 40, 55))
    out = Image.new("RGB", (W, H), (236, 239, 243)); out.paste(im, (0, 0))
    do = ImageDraw.Draw(out, "RGBA")
    x0 = DW + 15
    do.text((x0, 14), "How data moves through CoNSA", font=f_big, fill=(25, 35, 50))
    do.text((x0, 54), "one real run · " + (A.label or f"experiment {A.exp} · household {L['household']} · request {L['i']}") + A.tag, font=F(17), fill=(90, 100, 115))
    do.text((x0, 80), f'request: "{ep["utterance"]}" · time: {ep["time"]}', font=F(19, True), fill=(30, 40, 55))
    if view is not None: out.paste(view, (x0, 115))
    yb = 115 + PH + 10
    do.text((x0, yb), "simulation at this moment (person drawn only)", font=F(16), fill=(90, 100, 115))
    yl = yb + 32
    do.text((x0, yl), "memory writes so far (from the run log)", font=F(17, True), fill=(60, 70, 85)); yl += 28
    for line in state["log"][-11:]:
        do.text((x0, yl), line, font=F(15), fill=(30, 40, 55)); yl += 24
    y0 = DH + 18
    do.line([(20, DH + 4), (DW - 20, DH + 4)], fill=(200, 205, 212), width=2)
    if state["bubble"]:
        who, text = state["bubble"]
        tag = PERS["label"].split(",")[0] + " (drawn person)" if who == "person" else "Robot (sentence filled from the run)"
        do.text((30, y0), tag, font=F(20, True), fill=(80, 90, 105))
        tw = do.textlength(text, font=F(34, True))
        do.rounded_rectangle([24, y0 + 30, 24 + tw + 40, y0 + 92], 18, fill=(255, 247, 214) if who == "person" else (214, 232, 250), outline=(70, 70, 70), width=2)
        do.text((44, y0 + 40), text, font=F(34, True), fill=(20, 20, 20))
        y0 += 112
    if banner:
        lines, cur = [], ""
        for w_ in banner.split():
            if do.textlength(cur + " " + w_, font=F(30)) > DW - 80: lines.append(cur); cur = w_
            else: cur = (cur + " " + w_).strip()
        lines.append(cur)
        for ln in lines[:3]:
            do.text((30, y0), ln, font=F(30), fill=(20, 28, 40)); y0 += 40
    # legend
    lg = H - 40
    do.ellipse([30, lg, 50, lg + 20], fill=READ); do.text((58, lg - 1), "read", font=F(18), fill=(40, 40, 40))
    do.ellipse([130, lg, 150, lg + 20], fill=WRITE); do.text((158, lg - 1), "write", font=F(18), fill=(40, 40, 40))
    do.rounded_rectangle([240, lg, 270, lg + 20], 5, outline=ACT, width=4); do.text((278, lg - 1), "running", font=F(18), fill=(40, 40, 40))
    do.rounded_rectangle([380, lg, 410, lg + 20], 5, outline=(90, 200, 120), width=4); do.text((418, lg - 1), "done", font=F(18), fill=(40, 40, 40))
    do.rounded_rectangle([500, lg, 530, lg + 20], 5, fill=(200, 200, 200)); do.text((538, lg - 1), "did not run", font=F(18), fill=(40, 40, 40))
    do.text((690, lg - 1), "Slowed down: real codelet steps take milliseconds. Simulation, approximate arm models.", font=F(17), fill=(100, 100, 110))
    return np.asarray(out)

sys.path.insert(0, _xp("~/work/vis")); from sink import Sink
SINK = Sink(W, H, FPS, out=A.out, live=A.live, crf=22)
N = [0]
VIEW = {"img": None, "q": frames[0][1]}
def emit(k=1, **kw):
    for _ in range(k):
        t = N[0] / FPS
        for mm in list(state["mem_flash"]):
            state["mem_flash"][mm] -= 0.03
            if state["mem_flash"][mm] <= 0: del state["mem_flash"][mm]
        def draw():
            if N[0] % VIEW.get("every", 3) == 0 or VIEW["img"] is None or A.live: VIEW["img"] = sim_view(VIEW["q"], t, VIEW.get("hk", 0.0))
            return frame(view=VIEW["img"], **kw)
        SINK.write(draw); N[0] += 1
        if N[0] > A.max_s * FPS: SINK.close(hold=False); print("stopped early"); sys.exit(0)
def center(r, side="mid"):
    return ((r[0] + r[2]) / 2, r[1] if side == "top" else r[3] if side == "bottom" else (r[1] + r[3]) / 2)

# 1. the person's request enters
state["bubble"] = ("person", f'"{ep["utterance"]}"')
emit(int(1.5 * FPS), banner="The person makes a request (text goes in directly; no speech recognition is tested)")
p0 = center(ENV["person"], "bottom"); p1 = center(MEMR["Sensory"], "top")
for k in range(int(1.2 * FPS)):
    emit(dots=[(p0, p1, k / (1.2 * FPS), READ, "request")], banner="request -> Sensory memory")
state["mem_flash"]["Sensory"] = 1.0; state["log"].append(f'request: "{ep["utterance"]}"')

# 2. the cycle
for s in steps:
    if "ws" in s:
        cr = COD.get(s["ws"]); stg_ = STAGE_OF.get(s["ws"])
        state["ws"].append(f"{stg_}: {s['ws']}")
        for k in range(int(0.6 * FPS)): emit(dots=[(center(cr, "bottom"), center(WS, "top"), k / (0.6 * FPS), (120, 120, 120), "")], banner=f"stage-winner record: {stg_} -> {s['ws']} (no codelet reads this record)")
        continue
    nm = s["cod"]; stage_ = STAGE_OF.get(nm, "")
    if not s["ran"]:
        state["idle"].add(nm)
        why = {"Deliberation": "no language model loaded in this demo", "EpisodicRecall": "no episode with the same situation",
               "Monitor": "no failed attempt", "Learning": "learning is off"}.get(nm, "activation 0")
        emit(int(1.0 * FPS), active=None, banner=f"{stage_}: {nm} does not run ({why})"); state["log"].append(f"{nm}: not run ({why})")
        continue
    # reads
    rd = []
    for r_ in s["reads"]:
        if r_ in ("sim", "world"): rd.append((center(ENV["camera"], "bottom"), "camera frames"))
        elif r_ in MEMOF: rd.append((center(MEMR[MEMOF[r_]], "top"), r_))
    if nm in ("Rule", "Monitor"): rd.append((center(MEMR["Procedural"], "top"), "production rules"))
    if nm == "ContextGraph": rd.append((center(MEMR["Semantic"], "top"), "semantic network (knowledge paths)"))
    cc = center(COD[nm])
    for k in range(int(0.9 * FPS)):
        u = k / (0.9 * FPS)
        emit(active=nm, dots=[(p, cc, u, READ, lab if j == 0 else "") for j, (p, lab) in enumerate(rd)], banner=f"{stage_}: {nm} runs, reading " + ", ".join(l for _, l in rd[:3]))
    if nm == "Execution":
        # the robot acts: play the logged physics in the side view
        a0 = center(COD[nm], "top"); a1 = center(ENV["arm"], "bottom")
        z0 = None
        VIEW["every"] = 1
        for j, (t_, q, cod) in enumerate(frames):
            VIEW["q"] = q
            if name is not None:
                pd.qpos[:] = q; mujoco.mj_kinematics(phys, pd); z = pd.xpos[phys.body(name).id][2]; z0 = z if z0 is None else z0
                if z > z0 + 0.03: VIEW["hk"] = min(1.0, VIEW.get("hk", 0.0) + 1 / (1.6 * FPS))
            emit(active=nm, dots=[(a0, a1, (j % 30) / 30, ACT, "grasp, lift, hand over")], banner=f"Apply: Execution moves the arm (simulation time {t_:5.2f} s)")
    VIEW["every"] = 3
    # writes
    def fix(mem, summ):
        if mem == "percepts":
            on = [o for o in ep["scene"] if o in L["label_to_name"]]
            return f"{len(on)} object frames: " + ", ".join(on)
        if mem == "situation": return f"conceptual graph of \"{ep['utterance']}\", {ep['time']}"
        return summ
    wr = [(w["memory"], fix(w["memory"], w["summary"])) for w in s["writes"] if w["memory"] in MEMOF]
    for (mem, summ) in wr:
        p1 = center(MEMR[MEMOF[mem]], "top"); lab = f"{mem}: {summ}"[:70]
        for k in range(int(1.0 * FPS)):
            emit(active=nm, dots=[(cc, p1, k / (1.0 * FPS), WRITE, lab)], banner=f"{stage_}: {nm} writes {mem} = {summ}")
        state["mem_flash"][MEMOF[mem]] = 1.0; state["log"].append(f"{nm} -> {mem}: {summ}"[:72])
    state["lit"].add(nm)
    state["done_stages"].add(stage_)

# 3. the robot's answer comes out (template filled from the run)
dec = res.get("decided")
ans = f"Here is your {dec}." if res.get("physical") == "handed_over" else "Sorry, that did not work."
state["bubble"] = ("robot", ans)
emit(int(2.5 * FPS), banner=f"Outcome read from physics: {res.get('physical', '').replace('_', ' ')}  ·  decided: {dec} (by {res.get('decided_by')})")
state["idle"].add("Learning")
emit(int(3.0 * FPS), banner="Create (Learning) did not run: learning is off in evaluations. Analyze (Monitor) runs only after a failed attempt.")
SINK.close(hold=not A.out)
print("WROTE", A.out, N[0] / FPS, "s")
