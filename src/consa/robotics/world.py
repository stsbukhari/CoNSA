"""The world interface the reference codelets act on, and a toy world.

Any simulator or real robot driver can be plugged in if it offers:

    objects()            -> [{"name": "cup_1", "label": "cup"}, ...]
    perceive(name)       -> {"distance_m": .., "grasp_width_m": .., ...} or None (not visible)
    attempt(name, replan=True) -> (status, info)
        status: "handed_over" | "grasp_failed" | "dropped" | "slipped" | "not_visible"

:class:`ToyWorld` is a deterministic stand-in with no physics, for examples,
tests and teaching. Outcomes are scripted per object; it produces no numbers
that could be reported as robot results.
"""
from __future__ import annotations

from typing import Protocol


class World(Protocol):
    def objects(self) -> list[dict]: ...
    def perceive(self, name: str) -> dict | None: ...
    def attempt(self, name: str, replan: bool = True) -> tuple[str, dict]: ...


class ToyWorld:
    """objects: list of dicts with name, label and optional measured slots
    (distance_m, grasp_width_m, mass_kg), plus optional script keys:
    ``visible`` (default True) and ``fail`` (list of statuses returned by the
    first attempts, e.g. ["slipped"] fails once then succeeds when replanned;
    a blind retry repeats the failure)."""

    MEASURED = ("distance_m", "grasp_width_m", "mass_kg", "position", "fragility", "friction")

    def __init__(self, objects: list[dict], ontology=None):
        for o in objects:
            if "name" not in o or "label" not in o:
                raise ValueError(f"each object needs a 'name' and a 'label', e.g. dict(name='cup_1', label='cup'); "
                                 f"got {o!r}")
            if ontology is not None:
                ontology[o["label"]]            # raises a helpful error for unknown labels
        self._objs = {o["name"]: dict(o) for o in objects}
        self.log: list[tuple[str, str]] = []
        self._tries: dict[str, int] = {}

    def objects(self) -> list[dict]:
        return [dict(name=o["name"], label=o["label"]) for o in self._objs.values()]

    def perceive(self, name: str) -> dict | None:
        o = self._objs.get(name)
        if o is None or not o.get("visible", True):
            return None
        return {k: o[k] for k in self.MEASURED if k in o}

    def attempt(self, name: str, replan: bool = True) -> tuple[str, dict]:
        o = self._objs.get(name)
        if o is None or not o.get("visible", True):
            status = "not_visible"
        else:
            k = self._tries.get(name, 0)
            script = o.get("fail", [])
            if not replan and k > 0 and script:
                status = script[min(k - 1, len(script) - 1)]   # same grasp, same failure
            else:
                status = script[k] if k < len(script) else "handed_over"
            self._tries[name] = k + 1
        self.log.append((name, status))
        return status, {"attempt": self._tries.get(name, 0)}

    # ------------------------------------------------------------ grasp model
    def grasp(self, name: str, force_N: float, approach_speed: float = 0.2, open_width_m: float = 0.08,
              seed: int | None = 0, ontology=None) -> dict:
        """A parameterised, deterministic-by-seed grasp model for optimisation and fuzzy
        control exercises (no physics engine). Uses the object's mass, fragility,
        friction and grasp width (own slots, else the household ontology's defaults).

        status:  "success" | "slip" (too little force) | "crush" (too much for its fragility)
                 | "miss" (gripper not open wide enough, or knocked by a fast approach)
        quality: a smooth score in [0, 1] (1 = centred in the safe force band), useful as fitness.

        Model: required force F_req = m g (1 + 2 v) / (2 mu) (two pads, approach speed v
        in m/s adds dynamic load); crush force F_crush = 5 + 95 (1 - fragility) N;
        width must exceed the object by at least 5 mm, and a fast approach with
        little clearance can knock the object over. Friction carries seeded noise (+-10 %).
        """
        import math
        import random
        o = self._objs.get(name)
        if o is None:
            from consa.errors import UnknownNameError
            raise UnknownNameError("object", name, self._objs)
        if ontology is None:
            from consa.robotics.household import household_ontology
            ontology = household_ontology()
        cls = ontology[o["label"]]
        m = o.get("mass_kg", cls.slot("typical_mass_kg"))
        frag = o.get("fragility", cls.slot("fragility", 0.5))
        mu = o.get("friction", cls.slot("friction", 0.5))
        w = o.get("grasp_width_m", cls.slot("typical_grasp_width_m", 0.05))
        rng = random.Random(seed)
        mu_eff = mu * (1 + rng.uniform(-0.1, 0.1))
        f_req = m * 9.81 * (1 + 2 * approach_speed) / (2 * mu_eff)
        f_crush = 5 + 95 * (1 - frag)
        clearance = open_width_m - w
        knock = max(0.0, approach_speed - 0.3) * max(0.0, 0.02 - clearance) * 100
        if clearance < 0.005:
            status = "miss"
        elif rng.random() < min(1.0, knock):
            status = "miss"
        elif force_N < f_req:
            status = "slip"
        elif force_N >= f_crush:
            status = "crush"
        else:
            status = "success"
        if f_crush > f_req:
            mid, half = (f_req + f_crush) / 2, (f_crush - f_req) / 2
            quality = math.exp(-((force_N - mid) / half) ** 2)
        else:
            quality = 0.0
        if status == "miss":
            quality *= 0.1
        return dict(status=status, quality=quality, required_force_N=f_req, crush_force_N=f_crush,
                    clearance_m=clearance)


def measured_table(labels, seed: int = 0, ontology=None) -> list[dict]:
    """A ToyWorld table for any object names, as a camera would measure it: each object gets a
    name (cup_1), a distance from the robot (0.15 to 0.60 m) and a grasp width. Widths and masses
    come from the household ontology's typical values when the object is known there, otherwise
    the width is drawn at random (20 to 80 mm) and the mass is left unknown. The numbers are
    simulated measurements, different for each seed."""
    import random
    from consa.robotics.household import household_ontology
    onto = ontology or household_ontology()
    rng, out, count = random.Random(seed), [], {}
    for lab in labels:
        lab = str(lab).strip().lower()
        count[lab] = count.get(lab, 0) + 1
        o = dict(name=f"{lab.replace(' ', '_')}_{count[lab]}", label=lab, distance_m=round(rng.uniform(0.15, 0.60), 2))
        known = lab in onto
        w = onto[lab].slot("typical_grasp_width_m") if known else None
        o["grasp_width_m"] = round(w * rng.uniform(0.9, 1.1), 3) if w else round(rng.uniform(0.02, 0.08), 3)
        m = onto[lab].slot("typical_mass_kg") if known else None
        if m:
            o["mass_kg"] = round(m * rng.uniform(0.85, 1.15), 3)
        out.append(o)
    return out
