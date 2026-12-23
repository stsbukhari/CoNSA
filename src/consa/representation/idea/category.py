"""Category and Habit values for Ideas (after CST's Category and Habit).

An Idea whose value is a Category answers ``membership(x)`` in [0, 1]; an Idea
whose value is a Habit answers ``exec(x)``. These two hooks let classifiers,
neural models and rules live in the same representation as plain facts.
"""
from __future__ import annotations

from typing import Any, Callable

from consa.representation.idea.idea import LAW, Idea


class TaxonomicCategory:
    """Crisp class membership: 1 if the Idea is_a this class, else 0."""

    def __init__(self):
        self.idea: Idea | None = None

    def membership(self, idea: Idea) -> float:
        return 1.0 if self.idea is not None and idea.is_a(self.idea) else 0.0


class FunctionCategory:
    """Graded membership computed by any function (e.g. a classifier's probability)."""

    def __init__(self, fn: Callable[[Idea], float]):
        self.fn = fn

    def membership(self, idea: Idea) -> float:
        return float(self.fn(idea))


class Habit:
    """A procedure: exec(x) returns whatever fn returns."""

    def __init__(self, fn: Callable[[Any], Any], text: str = ""):
        self.fn, self.text = fn, text

    def exec(self, x: Any = None) -> Any:
        return self.fn(x)


def category(name: str, fn: Callable[[Idea], float]) -> Idea:
    return Idea(name, FunctionCategory(fn), "AbstractObject", LAW)


def habit(name: str, fn: Callable[[Any], Any], text: str = "", category: str = "Action") -> Idea:
    return Idea(name, Habit(fn, text), category, LAW)
