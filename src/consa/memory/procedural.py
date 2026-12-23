"""Procedural memory: stored skills as Action Ideas.

A skill is an Action Idea of scope 2 (a law: how to do something) whose
children are its ordered steps; a step may link to the motor action it performs.
Skills are defined in code (or loaded by a function you supply).
"""
from __future__ import annotations

from typing import Iterable

from consa.representation.idea.idea import LAW, Idea


def skill(name: str, steps: Iterable[tuple[str, str | None]]) -> Idea:
    """steps: (step name, motor action name or None), in order."""
    s = Idea(name, None, "Action", LAW)
    for k, (step, prim) in enumerate(steps):
        st = Idea(step, k, "Action", LAW)
        if prim:
            st.link("performs", Idea(prim, None, "Action", LAW))
        s.add(st)
    return s


def skill_idea(row: dict) -> Idea:
    """From a dict(skill=..., steps=[(step, action), ...])."""
    return skill(row["skill"], row["steps"])


class ProceduralMemory:
    """Skills indexed by the concept they act on. An optional loader
    ``loader(concept) -> [dict(skill=..., steps=[...]), ...]`` supplies skills
    from elsewhere when none are defined locally."""

    def __init__(self, loader=None):
        self.loader = loader
        self.local: dict[str, list[Idea]] = {}

    def add(self, concept: str, s: Idea) -> None:
        self.local.setdefault(concept, []).append(s)

    def skills_for(self, concept: str) -> list[Idea]:
        if concept in self.local:
            return list(self.local[concept])
        if self.loader is None:
            return []
        return [skill_idea(r) for r in self.loader(concept)]
