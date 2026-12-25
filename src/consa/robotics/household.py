"""Household ontology used by the CoNSA reference architecture.

17 household object classes under parent classes, plus three robot classes
with their published payload and reach (the simulated gripper opens 85 mm on
all three). Typical masses and sizes are ordinary household values chosen by
the authors.
"""
from __future__ import annotations

from consa.representation.ontology.ontology import Ontology

# object label: (parent class, typical mass kg, typical longest side m, extra slots)
# All values are illustrative household figures chosen by the CoNSA authors for teaching and
# simulation; they are not measurements.
OBJECTS = {
    "cup":          ("container", 0.20, 0.10, {}),
    "bottle":       ("container", 0.50, 0.18, {"fragile": False}),
    "can":          ("container", 0.35, 0.12, {"fragile": False}),
    "apple":        ("fruit", 0.18, 0.08, {}),
    "orange":       ("fruit", 0.20, 0.08, {}),
    "banana":       ("fruit", 0.12, 0.17, {}),
    "phone":        ("electronic device", 0.18, 0.15, {"affordance": "callable"}),
    "remote":       ("electronic device", 0.12, 0.17, {"affordance": "playable"}),
    "watch":        ("accessory", 0.05, 0.07, {}),
    "glasses case": ("accessory", 0.10, 0.15, {}),
    "pen":          ("stationery", 0.01, 0.14, {"fragile": False}),
    "marker":       ("stationery", 0.02, 0.13, {"fragile": False}),
    "book":         ("printed matter", 0.30, 0.20, {}),
    "soap":         ("toiletry", 0.12, 0.09, {}),
    "sponge":       ("toiletry", 0.03, 0.10, {}),
    "ball":         ("toy", 0.10, 0.08, {}),
    "toy block":    ("toy", 0.05, 0.05, {}),
}

# label: (fragility 0..1, friction coefficient, typical grasp width m) - illustrative values
PHYSICAL = {
    "cup": (0.8, 0.5, 0.075), "bottle": (0.2, 0.4, 0.065), "can": (0.3, 0.35, 0.066),
    "apple": (0.4, 0.6, 0.075), "orange": (0.3, 0.7, 0.075), "banana": (0.6, 0.6, 0.035),
    "phone": (0.7, 0.45, 0.075), "remote": (0.4, 0.5, 0.045), "watch": (0.7, 0.5, 0.04),
    "glasses case": (0.3, 0.5, 0.06), "pen": (0.1, 0.4, 0.01), "marker": (0.1, 0.45, 0.018),
    "book": (0.1, 0.55, 0.03), "soap": (0.2, 0.25, 0.06), "sponge": (0.0, 0.9, 0.07),
    "ball": (0.0, 0.7, 0.07), "toy block": (0.1, 0.6, 0.05),
}

ROBOTS = {   # key: (class name, payload kg, reach m, degrees of freedom)
    "ur5": ("UR5", 5.0, 0.85, 6),
    "mybuddy": ("myBuddy 280", 0.25, 0.28, 6),
    "baxter": ("Baxter", 2.2, 1.21, 7),
}


def household_ontology() -> Ontology:
    o = Ontology("thing")
    o.cls("artifact")
    o.cls("natural object")
    o.cls("container", "artifact", affordance="drinkable", fragile=True)
    o.cls("food", "natural object", affordance="edible", perishable=True)
    o.cls("fruit", "food")
    o.cls("electronic device", "artifact", fragile=True)
    o.cls("stationery", "artifact", affordance="writable")
    o.cls("toiletry", "artifact", affordance="cleanable")
    o.cls("toy", "artifact", affordance="playable")
    o.cls("accessory", "artifact", affordance="wearable")
    o.cls("printed matter", "artifact", affordance="readable")
    for label, (parent, m, length, extra) in OBJECTS.items():
        frag, mu, w = PHYSICAL[label]
        o.cls(label, parent, typical_mass_kg=m, typical_length_m=length, fragility=frag, friction=mu,
              typical_grasp_width_m=w, **extra)
    o.cls("robot", "artifact")
    o.cls("manipulator arm", "robot", gripper_max_opening_m=0.085)
    for cname, payload, reach, dof in ROBOTS.values():
        o.cls(cname, "manipulator arm", payload_kg=payload, reach_m=reach, dof=dof)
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
