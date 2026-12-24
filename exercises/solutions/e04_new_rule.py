"""E04 · Add a safety rule (level 2: Apply). Solution."""
from consa.representation.rules.production import make_rule


def margin_fn(ctx):
    out = set()
    reach = ctx["robot"].slot("reach_m")
    for f in ctx["facts"]:
        if f[0] != "decided":
            continue
        d = ctx["frames"][f[1]].slot("distance_m")
        if d is not None and reach is not None and d > 0.8 * reach:
            out.add(("infeasible", f[1], f"safety margin: {d:.2f} m > 80% of {reach:.2f} m reach"))
    return out


R8_MARGIN = make_rule("R8_margin", margin_fn, "IF decided(o) AND distance(o) > 0.8 * reach(robot) THEN infeasible(o)")
