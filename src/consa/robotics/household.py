"""Household ontology used by the CoNSA reference architecture.

The classes, the 17 household objects and the three robots are read from
``data/household.json``. Typical masses and sizes there are illustrative household values
chosen for teaching and simulation, not measurements; robot payload and reach are the
published values (the simulated gripper opens 85 mm on all three). To model another home
or robot, edit that file or pass your own: ``household_ontology("my_home.json")``.
"""
from __future__ import annotations

import json
import os

from consa.representation.ontology.ontology import Ontology

DATA = os.path.join(os.path.dirname(__file__), "data", "household.json")
_PHYS = ("fragility", "friction", "typical_grasp_width_m")


def load_household(path: str | None = None) -> dict:
    """The household data (classes, objects, robots) from a JSON file; the shipped one by default."""
    with open(path or DATA, encoding="utf-8") as f:
        return json.load(f)


_D = load_household()
# Read-only views of the shipped file, kept for code that uses them directly.
OBJECTS = {k: (v["parent"], v["typical_mass_kg"], v["typical_length_m"],
               {x: y for x, y in v.items() if x not in _PHYS + ("parent", "typical_mass_kg", "typical_length_m")})
           for k, v in _D["objects"].items()}
PHYSICAL = {k: tuple(v[x] for x in _PHYS) for k, v in _D["objects"].items()}
ROBOTS = {k: (v["class_name"], v["payload_kg"], v["reach_m"], v["dof"]) for k, v in _D["robots"].items()}


def household_ontology(path: str | None = None) -> Ontology:
    """The frame ontology of a household, from data/household.json or your own file."""
    d = _D if path is None else load_household(path)
    o = Ontology(d.get("root", "thing"))
    for name, parent, slots in d["classes"]:
        o.cls(name, parent, **slots)
    for label, v in d["objects"].items():
        o.cls(label, v["parent"], **{k: x for k, x in v.items() if k != "parent"})
    rc = d["robot_class"]
    o.cls(rc["parent"], "artifact" if "artifact" in o else o.root.name)
    o.cls(rc["name"], rc["parent"], **{k: x for k, x in rc.items() if k not in ("name", "parent")})
    for v in d["robots"].values():
        o.cls(v["class_name"], rc["name"], **{k: x for k, x in v.items() if k != "class_name"})
    return o


def robot_frame(onto: Ontology, robot: str):
    """Instance frame of one robot, e.g. robot_frame(onto, 'mybuddy')."""
    cname = ROBOTS[robot][0] if robot in ROBOTS else robot
    return onto.frame(cname, f"this {cname}")


def class_for(onto: Ontology, label: str, net=None) -> str:
    """The class of an object the ontology may not know. A known label is returned as it is.

    An unknown label is added as a new class. Its parent is a known class that the semantic
    network links to it by IsA: first directly, then through one more IsA step. The network is
    undirected, so a two-step link can run sideways (towel - wash cloth - ball); a two-step
    parent must therefore be a general class (one with subclasses) reached at least twice.
    With no such link the parent is the root class. Returns the parent's name for a new class,
    or the label itself when it was already known."""
    if label in onto:
        return label
    from collections import Counter
    first = [t for t, r, _w in (net.neighbours(label) if net is not None else []) if r == "IsA"]
    direct = Counter(t.replace("_", " ") for t in first if t.replace("_", " ") in onto)
    parent = direct.most_common(1)[0][0] if direct else None
    if parent is None and first:
        votes = Counter()
        for t in first[:50]:
            for t2, r2, _w in net.neighbours(t):
                t2 = t2.replace("_", " ")
                if r2 == "IsA" and t2 != label and t2 in onto and onto.subclasses(t2):
                    votes[t2] += 1
        best = votes.most_common(1)
        parent = best[0][0] if best and best[0][1] >= 2 else None
    parent = parent or onto.root.name
    onto.cls(label, parent)
    return parent
