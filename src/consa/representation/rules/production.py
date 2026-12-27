"""Production rules as Ideas, with forward chaining to a fixed point.

Working memory is a set of fact tuples, e.g. ``("decided", "<object name>")``. A rule
is an Action Idea of scope 2 (a law) whose value is a :class:`Rule`: given the
working memory and any context (frames, a robot frame, ...), it returns new
facts. :func:`forward_chain` fires every rule until nothing new appears and
logs ``(rule name, fact)`` for each derived fact, so the explanation of a
conclusion is the chain of rule firings.

    @rule("R1_heavy", "IF decided(o) AND mass(o) > payload THEN cannot_lift(o)")
    def r1(ctx):
        return {("cannot_lift", f[1]) for f in ctx["facts"]
                if f[0] == "decided" and ctx["frames"][f[1]].slot("mass_kg") > ctx["payload"]}

    robot = robot_frame(household_ontology(), "mybuddy")
    facts, firings = forward_chain({("decided", name)}, [r1], frames=frames,
                                   payload=robot.slot("payload_kg"))   # the limit comes from the robot
"""
from __future__ import annotations

from typing import Any, Callable, Iterable

from consa.representation.idea.idea import LAW, Idea

Fact = tuple


class Rule:
    """Habit value of a rule Idea: exec(ctx) -> set of new facts."""

    def __init__(self, name: str, fn: Callable[[dict], Iterable[Fact]], text: str = ""):
        self.name, self.fn, self.text = name, fn, text

    def exec(self, ctx: dict) -> set:
        return set(self.fn(ctx) or ())


def rule(name: str, text: str = "") -> Callable[[Callable], Idea]:
    """Decorator: turn a function ctx -> facts into a rule Idea."""
    def deco(fn: Callable) -> Idea:
        return Idea(name, Rule(name, fn, text), "Action", LAW)
    return deco


def make_rule(name: str, fn: Callable, text: str = "") -> Idea:
    return Idea(name, Rule(name, fn, text), "Action", LAW)


def forward_chain(facts: Iterable[Fact], rules: Iterable[Idea], max_iter: int = 20,
                  **context: Any) -> tuple[set, list]:
    """Fire rules to a fixed point. Returns (facts, firings); firings lists
    (rule name, fact) for every new fact, in the order derived."""
    facts, firings, rules = set(facts), [], list(rules)
    for _ in range(max_iter):
        new: set = set()
        for r in rules:
            for f in r.exec(dict(context, facts=facts)):
                if f not in facts and f not in new:
                    new.add(f)
                    firings.append((r.name, f))
        if not new:
            break
        facts |= new
    return facts, firings


def explain(firings: list, about: Any = None) -> str:
    """Human-readable chain of firings (optionally only facts mentioning `about`)."""
    rows = [(r, f) for r, f in firings if about is None or about in f]
    return "; ".join(f"{r}: {' '.join(map(str, f))}" for r, f in rows)
