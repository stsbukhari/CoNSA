"""Motivation: drives, motivational codelets and goals (after CST's motivational package).

A Drive is a need with a level in [0, 1] (how unsatisfied it is), a priority
and an urgency threshold. Its activation = clip(level x priority + emotional
distortion); when the activation reaches the urgency threshold the drive is
urgent. A MotivationalCodelet computes a drive's level from sensors each
cycle; a GoalCodelet turns the most active drive into a Goal Idea that other
codelets (planners, behaviour networks) can pursue.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from consa.core.entities.consa_codelet import ConsaCodelet
from consa.representation.idea.idea import POSSIBILITY, Idea


def clip(x: float) -> float:
    return 0.0 if x < 0 else 1.0 if x > 1 else float(x)


@dataclass
class Drive:
    name: str
    level: float = 0.0
    priority: float = 1.0
    urgency_threshold: float = 0.8
    emotional_distortion: float = 0.0
    goal: str | None = None                      # what satisfies the drive

    @property
    def activation(self) -> float:
        return clip(self.level * self.priority + self.emotional_distortion)

    @property
    def urgent(self) -> bool:
        return self.activation >= self.urgency_threshold


class MotivationalCodelet(ConsaCodelet):
    """Updates one drive from the sensors: level = fn(sensor values).
    The codelet's activation is the drive's activation, so the global workspace
    favours the most pressing need."""

    def __init__(self, mind, drive: Drive, sensors: tuple[str, ...], fn: Callable[..., float],
                 drives_memory: str = "drives"):
        self.reads = tuple(sensors)
        self.writes = (drives_memory,)
        super().__init__(mind, name=f"Motivation[{drive.name}]")
        self.drive, self.fn, self.drives_memory = drive, fn, drives_memory

    def calculate_activation(self):
        self.drive.level = clip(self.fn(*[self.get(s) for s in self.reads]))
        self.activation = self.drive.activation

    def proc(self):
        d = dict(self.get(self.drives_memory, {}))
        d[self.drive.name] = self.drive
        self.put(self.drives_memory, d)


@dataclass
class Goal:
    name: str
    drive: str
    importance: float
    satisfied: bool = False
    data: dict = field(default_factory=dict)

    def idea(self) -> Idea:
        g = Idea(self.name, self.importance, "Goal", POSSIBILITY)
        g.set("drive", self.drive).set("satisfied", self.satisfied)
        return g


class GoalCodelet(ConsaCodelet):
    """Selects the goal of the most active drive (urgent drives first)."""
    reads, writes = ("drives",), ("goal",)

    def calculate_activation(self):
        ds = list((self.get("drives") or {}).values())
        self.activation = max((d.activation for d in ds), default=0.0)

    def proc(self):
        ds = list(self.get("drives").values())
        best = max(ds, key=lambda d: (d.urgent, d.activation))
        self.put("goal", Goal(best.goal or f"satisfy {best.name}", best.name, best.activation))
