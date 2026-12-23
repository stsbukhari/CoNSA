"""Spatial memory: where things were last seen, and when.

Keeps, per object, its last observed position (x, y[, z]) and the cycle it was
seen. Queries: where is X, what is near a point, what has not been seen for a
while (so the agent can look again). Positions older than `max_age` cycles are
reported as stale rather than silently trusted.
"""
from __future__ import annotations

import math
from typing import Sequence


class SpatialMemory:
    def __init__(self, max_age: int = 50):
        self.max_age = max_age
        self.places: dict[str, tuple[tuple[float, ...], int, str | None]] = {}
        self.now = 0

    def observe(self, name: str, position: Sequence[float], label: str | None = None) -> None:
        self.places[name] = (tuple(float(v) for v in position), self.now, label)

    def tick(self, n: int = 1) -> None:
        self.now += n

    def where(self, name: str) -> tuple[tuple[float, ...], bool] | None:
        """(position, fresh) or None if never seen."""
        if name not in self.places:
            return None
        pos, t, _ = self.places[name]
        return pos, (self.now - t) <= self.max_age

    def near(self, point: Sequence[float], radius: float, label: str | None = None) -> list[str]:
        out = []
        for n, (pos, _, lab) in self.places.items():
            if label is not None and lab != label:
                continue
            if math.dist(pos[:len(point)], tuple(point)) <= radius:
                out.append(n)
        return sorted(out, key=lambda n: math.dist(self.places[n][0][:len(point)], tuple(point)))

    def stale(self) -> list[str]:
        return [n for n, (_, t, _) in self.places.items() if self.now - t > self.max_age]
