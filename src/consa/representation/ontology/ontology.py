"""Frame ontology as Ideas.

Classes are scope-2 (law) AbstractObject Ideas with a TaxonomicCategory value,
joined by ``is_a`` links. Each class carries default slots. An instance frame
is a scope-1 Idea with ``is_a`` to its class; its own slots override the
defaults, which are inherited through :meth:`Idea.slot` as in Minsky frames.

    onto = Ontology()
    parent = onto.cls(parent_name, **default_slots)       # e.g. read from data/household.json
    onto.cls(child_name, parent, **own_slots)
    f = onto.frame(child_name, f"{child_name}_1", mass_kg=measured_mass)
    f.slot(name)       # its own value if it has one, otherwise inherited from child_name, then parent
"""
from __future__ import annotations

from typing import Any

from consa.representation.idea.category import TaxonomicCategory
from consa.representation.idea.idea import EXISTENCE, LAW, Idea


class Ontology:
    def __init__(self, root: str = "thing"):
        self.classes: dict[str, Idea] = {}
        self.root = self.cls(root)

    def cls(self, name: str, parent: Idea | str | None = None, **slots: Any) -> Idea:
        """Define (or extend) a class. parent defaults to the root class."""
        if name in self.classes:
            c = self.classes[name]
        else:
            cat = TaxonomicCategory()
            c = Idea(name, cat, "AbstractObject", LAW)
            cat.idea = c
            self.classes[name] = c
            if parent is None and getattr(self, "root", None) is not None:
                parent = self.root
            if parent is not None:
                c.link("is_a", self[parent] if isinstance(parent, str) else parent)
        for k, v in slots.items():
            c.set(k, v)
        return c

    def __getitem__(self, name: str) -> Idea:
        try:
            return self.classes[name]
        except KeyError:
            from consa.errors import UnknownNameError
            raise UnknownNameError("ontology class", name, self.classes) from None

    def __contains__(self, name: str) -> bool:
        return name in self.classes

    def frame(self, cls_name: str, name: str | None = None, **measured: Any) -> Idea:
        """Instance frame; measured slots (None values are skipped) override defaults."""
        f = Idea(name or cls_name, None, "AbstractObject", EXISTENCE)
        f.link("is_a", self[cls_name])
        for k, v in measured.items():
            if v is not None:
                f.set(k, v)
        return f

    def parent(self, name: str) -> Idea | None:
        lk = self[name].links("is_a")
        return lk[0].value if lk else None

    def ancestors(self, name: str) -> list[str]:
        out, p = [], self.parent(name)
        while p is not None:
            out.append(p.name)
            p = self.parent(p.name)
        return out

    def subclasses(self, name: str) -> list[str]:
        target = self[name]
        return [n for n, c in self.classes.items() if c is not target and c.is_a(target)]

    def classify(self, idea: Idea) -> list[str]:
        """Every class the Idea belongs to (membership 1)."""
        return [n for n, c in self.classes.items() if c.membership(idea) >= 1.0]
