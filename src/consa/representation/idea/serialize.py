"""Lossless JSON persistence of Idea graphs.

Ideas can share children and link to each other (cycles included), so they are
written as a node table with references: {"nodes": [...], "roots": [...]}.
Values must be JSON-serialisable or Ideas; Category and Habit values (code)
are not stored: a node records the class name of such a value under "code",
and the caller re-attaches behaviour after loading (``restore`` hook).
"""
from __future__ import annotations

import json
from typing import Any, Callable, Iterable

from consa.representation.idea.idea import Idea


def _is_json(v: Any) -> bool:
    try:
        json.dumps(v)
        return True
    except (TypeError, ValueError):
        return False


def dump_ideas(roots: Iterable[Idea]) -> dict:
    roots = list(roots)
    index: dict[int, int] = {}
    order: list[Idea] = []
    stack = list(reversed(roots))
    while stack:                                  # collect every reachable Idea once
        n = stack.pop()
        if n.id in index:
            continue
        index[n.id] = len(order)
        order.append(n)
        kids = list(n.l) + ([n.value] if isinstance(n.value, Idea) else [])
        stack.extend(reversed(kids))
    nodes = []
    for n in order:
        d = dict(name=n.name, category=n.category, scope=n.scope, belief=n.belief,
                 children=[index[c.id] for c in n.l])
        if isinstance(n.value, Idea):
            d["ref"] = index[n.value.id]
        elif n.value is None or _is_json(n.value):
            d["value"] = n.value
        else:
            d["code"] = type(n.value).__name__
        nodes.append(d)
    return {"format": "consa-ideas/1", "nodes": nodes, "roots": [index[r.id] for r in roots]}


def load_ideas(data: dict, restore: Callable[[Idea, str], None] | None = None) -> list[Idea]:
    if data.get("format") != "consa-ideas/1":
        raise ValueError("not a consa-ideas/1 document")
    ideas = [Idea(d["name"], d.get("value"), d["category"], d["scope"], d["belief"]) for d in data["nodes"]]
    for i, d in zip(ideas, data["nodes"]):
        i.l = [ideas[k] for k in d["children"]]
        if "ref" in d:
            i.value = ideas[d["ref"]]
    if restore is not None:
        for i, d in zip(ideas, data["nodes"]):
            if "code" in d:
                restore(i, d["code"])
    return [ideas[k] for k in data["roots"]]


def save(path: str, roots: Iterable[Idea]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dump_ideas(roots), f, ensure_ascii=False, indent=1)


def load(path: str, restore: Callable[[Idea, str], None] | None = None) -> list[Idea]:
    with open(path, encoding="utf-8") as f:
        return load_ideas(json.load(f), restore)
