"""E04 · Add a safety rule                                 level 2 (Apply) · 2 points · tutorial T05

Goal: a feasibility rule R8_margin that keeps a safety margin: an object farther away than
80% of the robot's reach is infeasible, so the agent moves on to the next object in its ranking.

A rule is a function of a context `ctx` that returns a set of new facts:
  ctx["facts"]   working memory: tuples such as ("decided", "cup_1")
  ctx["frames"]  {object name: frame}; frame.slot("distance_m")
  ctx["robot"]   the robot frame; robot.slot("reach_m")
Return facts of the form ("infeasible", object name, "a short reason").
Look at R3_reach in src/consa/robotics/rules.py first. Wrap your function with make_rule.
The checker passes it as ReferenceAgent(..., extra_rules=[R8_MARGIN]).

Check your work:  python exercises/check.py e04
"""
from consa.representation.rules.production import make_rule


def margin_fn(ctx):
    raise NotImplementedError("TODO")


R8_MARGIN = make_rule("R8_margin", margin_fn, "IF decided(o) AND distance(o) > 0.8 * reach(robot) THEN infeasible(o)")
