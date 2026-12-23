"""Feasibility and repair rules of the reference architecture.

Context passed to the rules: facts (working memory), frames {name: frame Idea},
robot (robot frame Idea). Every refusal is explained by the rules that fired.
"""
from __future__ import annotations

from consa.representation.ontology.ontology import Ontology
from consa.representation.rules.production import make_rule, rule


def _decided(ctx):
    return [f[1] for f in ctx["facts"] if f[0] == "decided"]


@rule("R1_payload", "IF decided(o) AND mass(o) > payload(robot) THEN cannot_lift(o)")
def R1_payload(ctx):
    out = set()
    for n in _decided(ctx):
        o = ctx["frames"][n]
        m, p = o.slot("mass_kg", o.slot("typical_mass_kg")), ctx["robot"].slot("payload_kg")
        if m is not None and p is not None and m > p:
            out.add(("cannot_lift", n, f"{m:.2f} kg > {p:.2f} kg payload"))
    return out


@rule("R2_gripper", "IF decided(o) AND narrowest_grasp(o) > gripper_opening(robot) THEN cannot_grasp(o)")
def R2_gripper(ctx):
    out = set()
    for n in _decided(ctx):
        w, g = ctx["frames"][n].slot("grasp_width_m"), ctx["robot"].slot("gripper_max_opening_m")
        if w is not None and g is not None and w > g:
            out.add(("cannot_grasp", n, f"{1000 * w:.0f} mm > {1000 * g:.0f} mm opening"))
    return out


@rule("R3_reach", "IF decided(o) AND distance(o) > reach(robot) THEN out_of_reach(o)")
def R3_reach(ctx):
    out = set()
    for n in _decided(ctx):
        d, r = ctx["frames"][n].slot("distance_m"), ctx["robot"].slot("reach_m")
        if d is not None and r is not None and d > r:
            out.add(("out_of_reach", n, f"{d:.2f} m > {r:.2f} m reach"))
    return out


@rule("R4_absent", "IF decided(o) AND NOT perceived(o) THEN not_in_workspace(o)")
def R4_absent(ctx):
    seen = {f[1] for f in ctx["facts"] if f[0] == "perceived"}
    return {("not_in_workspace", n, "not seen by the robot's camera") for n in _decided(ctx) if n not in seen}


@rule("R5_infeasible",
      "IF cannot_lift(o) OR cannot_grasp(o) OR out_of_reach(o) OR not_in_workspace(o) THEN infeasible(o)")
def R5_infeasible(ctx):
    return {("infeasible", f[1], f[0] + ": " + f[2]) for f in ctx["facts"]
            if f[0] in ("cannot_lift", "cannot_grasp", "out_of_reach", "not_in_workspace")}


RETRYABLE = ("grasp_failed", "dropped", "slipped", "unreachable")


@rule("R6_retry", "IF attempted(o) AND failed(o, grasp_failed|dropped|slipped) AND attempts(o) < 2 THEN replan_grasp(o)")
def R6_retry(ctx):
    n = {}
    for f in ctx["facts"]:
        if f[0] == "attempted":
            n[f[1]] = n.get(f[1], 0) + 1
    return {("replan_grasp", f[1], f"{f[2]} on attempt {n.get(f[1], 0)}") for f in ctx["facts"]
            if f[0] == "failed" and f[2] in RETRYABLE and n.get(f[1], 0) < 2}


FEASIBILITY_RULES = [R1_payload, R2_gripper, R3_reach, R4_absent, R5_infeasible]
REPAIR_RULES = [R6_retry]


def household_rule(onto: Ontology, cls_name: str, reason: str, name: str = "R7_household"):
    """A rule added at run time, without retraining: never hand over objects of
    this class (any class of the ontology, e.g. 'electronic device')."""
    target = onto[cls_name]

    def fn(ctx):
        return {("infeasible", n, f"household rule: no {cls_name} ({reason})")
                for n in _decided(ctx) if ctx["frames"][n].is_a(target)}
    return make_rule(name, fn, f"IF decided(o) AND is_a(o, {cls_name}) THEN infeasible(o)")
