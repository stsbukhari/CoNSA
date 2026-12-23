"""Attention by feature maps (after CST's attention package: FeatMapCodelet,
BottomUpFM, TopDownFM, CombFeatMapCodelet).

Each candidate (an object, a region) has features. A bottom-up map scores how
much a candidate stands out from the others on each feature (distance from the
mean, in standard deviations); a top-down map scores how well it matches the
current goal's desired feature values. The combined salience is a weighted sum,
and the winner gets the focus. Inhibition of return lowers a recently attended
candidate's salience for a few cycles, so attention moves on.
"""
from __future__ import annotations

import math

from consa.core.entities.consa_codelet import ConsaCodelet


def bottom_up(features: dict[str, dict[str, float]]) -> dict[str, float]:
    """features: {candidate: {feature: value}} -> {candidate: saliency in [0, 1]}."""
    names = list(features)
    if not names:
        return {}
    keys = sorted({k for f in features.values() for k in f})
    sal = {n: 0.0 for n in names}
    for k in keys:
        vals = [features[n].get(k, 0.0) for n in names]
        mu = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals)) or 1.0
        for n, v in zip(names, vals):
            sal[n] += abs(v - mu) / sd
    top = max(sal.values()) or 1.0
    return {n: s / top for n, s in sal.items()}


def top_down(features: dict[str, dict[str, float]], desired: dict[str, float]) -> dict[str, float]:
    """Similarity to the desired feature values: exp(-squared distance)."""
    out = {}
    for n, f in features.items():
        d2 = sum((f.get(k, 0.0) - v) ** 2 for k, v in desired.items())
        out[n] = math.exp(-d2)
    return out


def combine(maps: list[dict[str, float]], weights: list[float]) -> dict[str, float]:
    keys = set().union(*maps) if maps else set()
    return {k: sum(w * m.get(k, 0.0) for m, w in zip(maps, weights)) for k in keys}


class AttentionCodelet(ConsaCodelet):
    """Reads 'features' ({candidate: {feature: value}}) and optional 'desired'
    (goal feature values); writes 'salience' and 'focus'."""
    reads, writes = ("features", "desired"), ("salience", "focus")

    def __init__(self, mind, w_bottom_up: float = 0.5, w_top_down: float = 0.5, inhibition: int = 0,
                 inhibition_factor: float = 0.2):
        super().__init__(mind)
        self.wb, self.wt = w_bottom_up, w_top_down
        self.inhibition, self.factor = inhibition, inhibition_factor
        self.recent: list[str] = []

    def calculate_activation(self):
        self.activation = 1.0 if self.get("features") else 0.0

    def proc(self):
        f, desired = self.get("features"), self.get("desired")
        maps, ws = [bottom_up(f)], [self.wb]
        if desired:
            maps.append(top_down(f, desired))
            ws.append(self.wt)
        sal = combine(maps, ws)
        for n in self.recent:                       # inhibition of return
            if n in sal:
                sal[n] *= self.factor
        focus = max(sorted(sal), key=lambda n: sal[n]) if sal else None
        if self.inhibition and focus is not None:
            self.recent = (self.recent + [focus])[-self.inhibition:]
        self.put("salience", sal)
        self.put("focus", focus)
