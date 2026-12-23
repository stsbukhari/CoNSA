"""Drawn people for the CoNSA videos (render only; they are figures, not study participants).
One person per experiment, men and women spread across experiments; the choice is fixed
by a seed so every re-render shows the same person. Voices: Piper TTS, licence-permitted
(LJSpeech: public domain; LibriTTS-R: CC BY 4.0). The robot has its own voice."""
import numpy as np

V_LJ = ("en_US-ljspeech-medium.onnx", None)
V_LT = lambda s: ("en_US-libritts_r-medium.onnx", s)
ROBOT_VOICE = V_LT(81)

ROSTER = [
    dict(id="P1", label="woman, about 30", gender="female", old=0.05, race={"asian": .5, "caucasian": .5}, skin=(.84, .67, .56),
         hair=(.10, .07, .05), hair_style="bob", shirt=(.30, .42, .52), trousers=(.16, .17, .21), voice=V_LJ),
    dict(id="P2", label="man, about 35", gender="male", old=0.10, race={"african": .8, "caucasian": .2}, skin=(.45, .30, .22),
         hair=(.05, .04, .04), hair_style="short", shirt=(.85, .82, .75), trousers=(.20, .22, .30), voice=V_LT(3)),
    dict(id="P3", label="woman, about 55", gender="female", old=0.45, race={"caucasian": .8, "african": .2}, skin=(.80, .63, .54),
         hair=(.45, .40, .36), hair_style="bob", shirt=(.42, .30, .45), trousers=(.18, .18, .20), voice=V_LT(54)),
    dict(id="P4", label="man, about 60", gender="male", old=0.5, race={"caucasian": .7, "asian": .3}, skin=(.82, .64, .55),
         hair=(.58, .56, .53), hair_style="receding", shirt=(.55, .25, .22), trousers=(.25, .23, .20), voice=V_LT(36)),
    dict(id="P5", label="woman, about 25", gender="female", old=0.0, race={"african": .7, "asian": .3}, skin=(.50, .34, .25),
         hair=(.06, .05, .05), hair_style="bob", shirt=(.86, .62, .30), trousers=(.12, .14, .20), voice=V_LT(12)),
    dict(id="P6", label="man, about 28", gender="male", old=0.0, race={"asian": .8, "caucasian": .2}, skin=(.86, .70, .57),
         hair=(.07, .06, .05), hair_style="short", shirt=(.35, .45, .30), trousers=(.18, .17, .16), voice=V_LT(27)),
]

EXPERIMENTS = ["G1", "G2", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11",
               "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"]
_order = np.random.default_rng(2026).permutation(len(EXPERIMENTS))


def for_experiment(exp):
    """fixed, balanced assignment: experiments in a seeded random order take the roster in turn."""
    k = int(np.where(_order == EXPERIMENTS.index(exp))[0][0])
    return ROSTER[k % len(ROSTER)]


def person_kwargs(p, seed=0):
    keys = ("gender", "old", "race", "skin", "hair", "hair_style", "shirt", "trousers")
    return {k: p[k] for k in keys} | {"seed": seed}


def by_id(pid):
    """a roster person by id (P1..P6), e.g. for the class demo"""
    return next(p for p in ROSTER if p["id"] == pid)
