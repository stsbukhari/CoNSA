"""E04 · Add a safety rule                                 level 2 (Apply) · 2 points · tutorial T05

Goal: a feasibility rule R8_margin that keeps a safety margin: an object farther away than a
given fraction of the robot's reach is infeasible, so the agent moves on to the next object.
The fraction is a setting (a careful household may want 0.6, another 0.9), so write a function
`make_margin_rule(fraction)` that returns the rule for that fraction.

A rule is a function of a context `ctx` that returns a set of new facts:
  ctx["facts"]   working memory: tuples such as ("decided", "<object name>")
  ctx["frames"]  {object name: frame}; frame.slot("distance_m")
  ctx["robot"]   the robot frame; robot.slot("reach_m")
Return facts of the form ("infeasible", object name, "a short reason").
Look at R3_reach in src/consa/robotics/rules.py first. Wrap your function with make_rule and
name the rule "R8_margin". The checker draws a fraction, a robot and distances each time it runs
and passes your rule as ReferenceAgent(..., extra_rules=[make_margin_rule(fraction)]).

Check your work:  python exercises/check.py e04
"""
from consa.representation.rules.production import make_rule


def make_margin_rule(fraction):
    """The rule R8_margin: IF decided(o) AND distance(o) > fraction * reach(robot) THEN infeasible(o)."""
    def margin_fn(ctx):
        out = set()
        reach = ctx["robot"].slot("reach_m")
        for f in ctx["facts"]:
            if f[0] != "decided":
                continue
            d = ctx["frames"][f[1]].slot("distance_m")
            if d is not None and reach is not None and d > fraction * reach:
                out.add(("infeasible", f[1], f"safety margin: {d:.2f} m > {fraction:.0%} of {reach:.2f} m reach"))
        return out
    return make_rule("R8_margin", margin_fn,
                     f"IF decided(o) AND distance(o) > {fraction} * reach(robot) THEN infeasible(o)")
