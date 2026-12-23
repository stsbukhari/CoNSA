"""Sowa conceptual graphs as Ideas.

A conceptual graph is a Configuration Idea whose children are concept nodes
``[Type: referent]`` (AbstractObject Ideas, scope 1); relations are Link
children from one concept to another. It prints in Sowa's linear form and
converts to (head, relation, tail) triples for graph embeddings.

    g = ConceptualGraph("situation")
    user, req = g.concept("Person", "user"), g.concept("Request", "I am thirsty")
    g.relate(req, "agnt", user)
    print(g.linear_form())     # [Request: "I am thirsty"] -> (agnt) -> [Person: user]
"""
from __future__ import annotations

from typing import Any

from consa.representation.idea.idea import EXISTENCE, Idea

QUOTED_TYPES = {"Request", "Utterance", "Statement"}


class ConceptualGraph:
    def __init__(self, name: str = "situation", idea: Idea | None = None):
        self.idea = idea if idea is not None else Idea(name, None, "Configuration", EXISTENCE)

    # ------------------------------------------------------------------ build
    def concept(self, ctype: str, referent: Any = None) -> Idea:
        c = Idea(ctype, referent, "AbstractObject", EXISTENCE)
        self.idea.add(c)
        return c

    def relate(self, head: Idea, relation: str, tail: Idea, weight: float = 1.0) -> "ConceptualGraph":
        head.link(relation, tail, weight)
        return self

    # ------------------------------------------------------------------ query
    @property
    def concepts(self) -> list[Idea]:
        return [c for c in self.idea.l if c.category != "Link"]

    def find(self, ctype: str, referent: Any = None) -> list[Idea]:
        return [c for c in self.concepts if c.name == ctype and (referent is None or c.value == referent)]

    def relations(self) -> list[tuple[Idea, str, Idea]]:
        return [(c, lk.name, lk.value) for c in self.concepts for lk in c.links()]

    def triples(self) -> list[tuple[str, str, str]]:
        """(head label, relation, tail label) triples, labels as 'Type:referent'."""
        return [(self.label(h, False), r, self.label(t, False)) for h, r, t in self.relations()]

    # ------------------------------------------------------------------ print
    @staticmethod
    def label(c: Idea, sowa: bool = True) -> str:
        if not sowa:
            return f"{c.name}:{c.value}"
        if c.value is None:
            return f"[{c.name}]"
        return f'[{c.name}: "{c.value}"]' if c.name in QUOTED_TYPES else f"[{c.name}: {c.value}]"

    def linear_form(self) -> str:
        """Sowa's linear form, one relation per line."""
        return "\n".join(f"{self.label(h)} -> ({r}) -> {self.label(t)}" for h, r, t in self.relations())

    def __len__(self) -> int:
        return len(self.concepts)
