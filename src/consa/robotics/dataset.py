"""Generated requests and per-object features, for machine-learning exercises.

``generate(n, seed)`` makes n simulated requests, each with a table of objects
and the object the (simulated) person wants. ``features(agent, request, world)``
turns one request into one feature row per visible object and the index of the
wanted object, so neural networks or graph networks can be trained on them.

Important for experiments: the labels follow this generator's own templates
(e.g. "thirsty" wants a drink container), so a model trained and tested on
generated requests learns the generator. Requests written by real people are
needed before claiming anything about language.
"""
from __future__ import annotations

import json
import os
import random

from consa.robotics.household import OBJECTS, PHYSICAL, ROBOTS

DATA = os.path.join(os.path.dirname(__file__), "data", "generated_requests.json")


def load_templates(path: str | None = None) -> tuple[dict, list]:
    """(templates, times, first_choice_time) from a JSON file; the shipped data/generated_requests.json by default.
    templates maps a need phrase to the labels that satisfy it. The simulated person prefers the
    first at first_choice_time and the second at other times; when there are two or more, both are put on
    the table, so the time of day matters and knowledge alone cannot always pick the right one."""
    with open(path or DATA, encoding="utf-8") as f:
        d = json.load(f)
    return d["templates"], d["times"], d.get("first_choice_time", d["times"][-1])


TEMPLATES, TIMES, FIRST_CHOICE_TIME = load_templates()

FEATURES = ["evidence_sum", "n_paths", "evidence_max", "mass_kg", "grasp_width_m", "distance_m",
            "fragility", "friction", "liftable", "reachable"]


def generate(n: int, seed: int = 0, n_objects: int = 4, templates: dict | None = None,
             times: list | None = None, first_choice_time: str | None = None) -> list[tuple[dict, list[dict]]]:
    """n (request, table) pairs; request has utterance, time and wanted (a label).
    templates and times default to data/generated_requests.json; the labels must be household
    objects (data/household.json)."""
    TEMPLATES, TIMES = (templates or globals()["TEMPLATES"]), (times or globals()["TIMES"])
    first = first_choice_time or FIRST_CHOICE_TIME
    rng = random.Random(seed)
    labels = list(OBJECTS)
    out = []
    for i in range(n):
        utt = rng.choice(list(TEMPLATES))
        time = rng.choice(TIMES)
        options = TEMPLATES[utt]
        wanted = options[0] if time == first or len(options) == 1 else options[min(1, len(options) - 1)]
        rivals = [l for l in options if l != wanted][:1]          # another object that also fits the need
        others = rng.sample([l for l in labels if l not in options], n_objects - 1 - len(rivals))
        table_labels = others + rivals + [wanted]
        rng.shuffle(table_labels)
        table = []
        for k, lab in enumerate(table_labels):
            frag, mu, w = PHYSICAL[lab]
            table.append(dict(name=f"{lab.replace(' ', '_')}_{k}", label=lab,
                              distance_m=round(rng.uniform(0.12, 0.5), 3),
                              grasp_width_m=round(w * rng.uniform(0.9, 1.1), 4),
                              mass_kg=round(OBJECTS[lab][1] * rng.uniform(0.8, 1.2), 3)))
        out.append((dict(utterance=utt, time=time, wanted=wanted), table))
    return out


def features(agent, request: dict, world) -> tuple[list[list[float]], int, list[str]]:
    """(X, y, names): X has one row per visible object (columns FEATURES), y is the
    index of the wanted object (len(X) if it is not on the table)."""
    from consa.robotics.codelets import _label
    from consa.robotics.reasoner import gather_evidence
    from consa.robotics.household import robot_frame
    onto, robot = agent.onto, robot_frame(agent.onto, agent.robot)
    names, frames = [], {}
    for o in world.objects():
        mm = world.perceive(o["name"])
        if mm is not None:
            names.append(o["name"])
            frames[o["name"]] = onto.frame(o["label"], o["name"], **mm)
    labels = [_label(frames[n]) for n in names]
    ev = gather_evidence(agent.net, request["utterance"], labels)
    X = []
    for j, n in enumerate(names):
        f = frames[n]
        ws = [w for k, w, _ in ev if k == j]
        mass = f.slot("mass_kg", f.slot("typical_mass_kg", 0.0))
        dist = f.slot("distance_m", 0.0)
        X.append([sum(ws), float(len(ws)), max(ws, default=0.0), mass, f.slot("grasp_width_m", 0.0), dist,
                  f.slot("fragility", 0.5), f.slot("friction", 0.5),
                  float(mass <= robot.slot("payload_kg")), float(dist <= robot.slot("reach_m"))])
    wanted = request.get("wanted")
    y = labels.index(wanted) if wanted in labels else len(names)
    return X, y, names
