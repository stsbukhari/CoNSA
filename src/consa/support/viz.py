"""Diagrams and exports of a mind (CST has the MindViewer GUI; CoNSA writes
text diagrams that render on GitHub and in papers).

to_mermaid(mind): flowchart of stages, codelets and the memories they read/write.
to_dot(mind):     the same as Graphviz DOT.
trace_rows(mind): the codelet trace as dicts (for CSV / pandas).
"""
from __future__ import annotations

import re


def _id(s: str) -> str:
    return re.sub(r"\W", "_", s)


def _edges(mind):
    for stage, c in mind.codelets:
        for r in getattr(c, "reads", ()):
            yield r, c.name, "read"
        for w in getattr(c, "writes", ()):
            yield c.name, w, "write"


def to_mermaid(mind) -> str:
    lines = ["flowchart LR"]
    for s in mind.stages:
        lines.append(f'  subgraph {_id("stage_" + s)}["{s}"]')
        for c in mind.in_stage(s):
            lines.append(f'    {_id(c.name)}["{c.name}"]')
        lines.append("  end")
    mems = sorted({e[0] for e in _edges(mind) if e[2] == "read"} | {e[1] for e in _edges(mind) if e[2] == "write"})
    for m in mems:
        lines.append(f'  {_id("m_" + m)}[("{m}")]')
    for a, b, kind in _edges(mind):
        if kind == "read":
            lines.append(f"  {_id('m_' + a)} --> {_id(b)}")
        else:
            lines.append(f"  {_id(a)} --> {_id('m_' + b)}")
    return "\n".join(lines)


def to_dot(mind) -> str:
    lines = ["digraph mind {", "  rankdir=LR;"]
    for i, s in enumerate(mind.stages):
        lines.append(f'  subgraph cluster_{i} {{ label="{s}";')
        for c in mind.in_stage(s):
            lines.append(f'    "{c.name}" [shape=box];')
        lines.append("  }")
    for a, b, kind in _edges(mind):
        if kind == "read":
            lines.append(f'  "mem:{a}" [shape=cylinder, label="{a}"]; "mem:{a}" -> "{b}";')
        else:
            lines.append(f'  "mem:{b}" [shape=cylinder, label="{b}"]; "{a}" -> "mem:{b}";')
    lines.append("}")
    return "\n".join(lines)


def trace_rows(mind) -> list[dict]:
    t = [dict(cycle=None, stage=s, codelet=c, activation=a, ran=r) for s, c, a, r in mind.trace]
    times = list(mind.timing)
    for row, (_, _, sec) in zip(t, times):
        row["seconds"] = sec
    return t
