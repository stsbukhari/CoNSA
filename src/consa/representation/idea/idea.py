"""Idea: CoNSA's structured knowledge unit.

Modelled on the Idea of the Cognitive Systems Toolkit (CST, Gudwin et al.,
UNICAMP), written from scratch in Python. An Idea is a named node with a value,
a category, a scope and a list of child Ideas, so one structure carries every
representation CoNSA uses:

  scope 0  possibility   something that could hold (a hypothesis, a plan step)
  scope 1  existence     something that holds now (a perceived cup, a fact)
  scope 2  law           something general (a class in the ontology, a rule)

  category      used for
  AbstractObject  objects, robots, people (scope 1) and their classes (scope 2)
  Property        frame slots: mass, width, affordance, position
  Link            a relation to another Idea (semantic-network edge, is_a)
  Episode         one interaction in episodic memory
  Action          an action or a production rule (scope 2)
  Goal            the request to be satisfied
  Configuration   a whole situation: the conceptual graph of one request

A Category-valued Idea (value has membership()/instance()) is a class; a
Habit-valued Idea (value has exec()) is a procedure such as a rule.
"""
from __future__ import annotations

import itertools
import json

_ids = itertools.count(1)

CATEGORIES = ("AbstractObject", "Property", "Link", "Episode", "Action", "Goal", "Configuration")
POSSIBILITY, EXISTENCE, LAW = 0, 1, 2


class Idea:
    __slots__ = ("id", "name", "value", "category", "scope", "belief", "l")

    def __init__(self, name, value=None, category="Property", scope=1, belief=1.0):
        self.id = next(_ids)
        self.name = name
        self.value = value
        self.category = category
        self.scope = scope
        self.belief = belief
        self.l = []

    # ------------------------------------------------------------------ build
    def add(self, idea):
        self.l.append(idea)
        return self

    def link(self, relation, target, weight=1.0):
        """Semantic-network or conceptual-graph edge: a Link child pointing at target."""
        self.l.append(Idea(relation, target, "Link", 2 if target.scope == 2 else 1, weight))
        return self

    def set(self, slot, value, belief=1.0):
        """Fill (or overwrite) a frame slot."""
        for c in self.l:
            if c.category == "Property" and c.name == slot:
                c.value, c.belief = value, belief
                return self
        self.l.append(Idea(slot, value, "Property", 1, belief))
        return self

    # ------------------------------------------------------------------ query
    def get(self, path):
        """Child by dotted name path, e.g. 'gripper.max_opening'."""
        node = self
        for part in path.split("."):
            node = next((c for c in node.l if c.name == part), None)
            if node is None:
                return None
        return node

    def children(self, category=None):
        return [c for c in self.l if category is None or c.category == category]

    def links(self, relation=None):
        return [c for c in self.l if c.category == "Link" and (relation is None or c.name == relation)]

    def slot(self, name, default=None):
        """Frame slot lookup with inheritance along is_a links (the frame's own
        value wins over a class default)."""
        seen, node = set(), self
        while node is not None and node.id not in seen:
            seen.add(node.id)
            for c in node.l:
                if c.category == "Property" and c.name == name:
                    return c.value
            parents = node.links("is_a")
            node = parents[0].value if parents else None
        return default

    def is_a(self, cls):
        """Taxonomic subsumption: True if cls is this Idea or one of its ancestors."""
        seen, stack = set(), [self]
        while stack:
            n = stack.pop()
            if n is cls:
                return True
            if n.id in seen:
                continue
            seen.add(n.id)
            stack.extend(lk.value for lk in n.links("is_a"))
        return False

    # Category / Habit protocol (as in CST)
    def is_category(self):
        return hasattr(self.value, "membership")

    def is_habit(self):
        return hasattr(self.value, "exec")

    def membership(self, idea):
        return self.value.membership(idea) if self.is_category() else 0.0

    def exec(self, idea=None):
        return self.value.exec(idea) if self.is_habit() else None

    # ------------------------------------------------------------------ print
    def __repr__(self):
        return f"Idea({self.name!r}, {self.category}, scope={self.scope})"

    def to_text(self, depth=0, max_depth=3):
        pad = "   " * depth
        if self.category == "Link":
            tgt = self.value.name if isinstance(self.value, Idea) else self.value
            return f"{pad}-{self.name}-> {tgt}" + (f" ({self.belief:.2f})" if self.belief != 1.0 else "")
        v = "" if self.value is None or isinstance(self.value, Idea) or self.is_habit() else f": {self.value}"
        out = [f"{pad}{'*' if self.category != 'Property' else '-'} {self.name}{v}  [{self.category}/{self.scope}]"]
        if depth < max_depth:
            out += [c.to_text(depth + 1, max_depth) for c in self.l]
        return "\n".join(out)

    def to_dict(self, depth=0, max_depth=4):
        v = self.value.name if isinstance(self.value, Idea) else (None if self.is_habit() else self.value)
        d = dict(name=self.name, category=self.category, scope=self.scope, belief=self.belief, value=v)
        if depth < max_depth and self.l:
            d["l"] = [c.to_dict(depth + 1, max_depth) for c in self.l]
        return d

    def to_json(self):
        return json.dumps(self.to_dict(), default=str)
