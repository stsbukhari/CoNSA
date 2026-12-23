"""Inspection helpers for a CycleMind: codelet trace and timing tables."""
from __future__ import annotations

from collections import defaultdict


def trace_table(mind) -> str:
    rows = [f"{'stage':<11} {'codelet':<24} {'act':>5}  ran"]
    rows += [f"{s:<11} {c:<24} {a:>5.2f}  {'yes' if r else 'no'}" for s, c, a, r in mind.trace]
    return "\n".join(rows)


def timing_by_codelet(mind) -> dict[str, float]:
    """Mean seconds per step, by codelet."""
    tot, n = defaultdict(float), defaultdict(int)
    for _, c, t in mind.timing:
        tot[c] += t
        n[c] += 1
    return {c: tot[c] / n[c] for c in tot}
