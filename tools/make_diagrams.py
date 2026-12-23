"""Draws the diagrams in docs/images from the code itself, so they stay true to it.

    python tools/make_diagrams.py

consa_layers          the toolkit's packages, from CST-Python up to your own agent
reference_architecture the reference agent: Bloom stages, codelets, memory systems
information_flow      what each codelet of the reference agent reads and writes, stage by stage
                      (taken from the codelets' own `reads` and `writes`)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "docs", "images")
sys.path.insert(0, os.path.join(ROOT, "demo", "work", "fig"))
from style import F, INK, MID, arrow, box, canvas  # noqa: E402

os.makedirs(OUT, exist_ok=True)


def save(fig, name):
    for ext in ("svg", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200 if ext == "png" else None)


# ------------------------------------------------------------------ 1. package layers
def layers():
    fig, ax = canvas(7.2, 4.05)
    L, R = 0.02, 0.98
    rows = [
        ("Your agent", "your codelets  ·  your memories  ·  your world (simulator, robot or ToyWorld)", "#ffffff", True),
        ("Reference architecture  (consa.robotics)",
         "ReferenceAgent  ·  ten codelets in six Bloom stages  ·  household ontology  ·  feasibility and repair rules  ·  "
         "SemanticReasoner  ·  ToyWorld  ·  request generator", F["codelet"], False),
        None,
        ("CoNSA core  (consa.core, consa.consciousness)",
         "ConsaCodelet (named reads and writes)  ·  CycleMind (stages in a fixed order, trace, notes)\n"
         "MemoryContainer (CST's 7 policies)  ·  global workspace (spotlight, MAX policy)  ·  clear errors", F["new"], False),
        ("CST-Python 0.3.0  (LGPL-3.0, used as a library)", "Mind  ·  MemoryObject  ·  Codelet  ·  codelet groups", F["cst"], False),
    ]
    h = 0.075
    y = 4.05 / 7.2 - 0.05 - h
    for r in rows:
        if r is None:          # the row of modules
            mods = [("Knowledge\nrepresentation", "Idea, ontology,\nsemantic network,\nconceptual graphs,\nrules"),
                    ("Memory", "episodic, working,\nspatial, procedural"),
                    ("Motivation", "drives, goals,\nemotion, mood"),
                    ("Behaviour and\nattention", "Maes network,\nfeature maps"),
                    ("Learning", "Q-learning, gated\nupdates, Counting-\nLearner"),
                    ("Language", "LLM deliberation,\ncitation tests,\nTinyLLM")]
            n, gap = len(mods), 0.008
            w = (R - L - (n - 1) * gap) / n
            for i, (t, s) in enumerate(mods):
                x = L + i * (w + gap)
                box(ax, x, y - 0.06, w, 0.135, "", fc=F["mem"])
                ax.text(x + w / 2, y + 0.045, t, ha="center", va="center", fontsize=7, weight="bold", color=INK, linespacing=1.1)
                ax.text(x + w / 2, y - 0.012, s, ha="center", va="center", fontsize=6, color=INK, linespacing=1.15)
            y -= 0.075 + 0.06 + 0.012
            continue
        title, sub, fc, dashed = r
        box(ax, L, y, R - L, h, "", fc=fc, ls=(0, (4, 2)) if dashed else "-")
        ax.text(0.5, y + h * 0.66, title, ha="center", va="center", fontsize=8, weight="bold", color=INK)
        ax.text(0.5, y + h * 0.28, sub, ha="center", va="center", fontsize=6.2, color=INK, linespacing=1.2)
        y -= h + 0.012
    ax.text(L, 4.05 / 7.2 - 0.03, "CoNSA (Python 3.10+): each layer uses only the layers below it", fontsize=7.4, weight="bold", color=INK)
    ax.text(L, 0.012, "Optional extras: [neo4j] large semantic networks  ·  [llm] tiny language model (torch)  ·  "
            "[tutorials] Jupyter notebooks", fontsize=6.3, color=MID)
    save(fig, "consa_layers")


# ------------------------------------------------------------------ 2. information flow
def information_flow():
    from consa.robotics import codelets as C
    from consa.robotics.agent import ReferenceAgent
    from consa.robotics.mini_kb import mini_kb
    agent = ReferenceAgent(net=mini_kb(), llm=lambda p: "{}", learn=True)
    mind = agent.build()
    stages = [(s, [c for c in mind.in_stage(s)]) for s in mind.stages]
    mems = [m for m in C.MEMORIES if m != "workspace"]
    fig, ax = canvas(7.4, 5.2)
    Hc = 5.2 / 7.4
    L, R = 0.12, 0.985
    ncol = len(stages)
    gap = 0.008
    cw = (R - L - (ncol - 1) * gap) / ncol
    top = Hc - 0.07
    # codelets by stage (columns)
    cod_x = {}
    for i, (st, cods) in enumerate(stages):
        x = L + i * (cw + gap)
        box(ax, x, top - 0.035, cw, 0.032, f"{i + 1}  {st.capitalize()}", fc=F["stage"], ec=F["stage"], color="white", weight="bold", fs=7.2)
        for j, c in enumerate(cods):
            cx = x + (j + 0.5) * cw / len(cods)
            cod_x[c.name] = cx
            ax.text(cx, top - 0.05, c.name.replace("Codelet", ""), rotation=90, ha="center", va="top", fontsize=6.4, color=INK)
    # memory rows
    y0, dy = top - 0.17, (top - 0.17 - 0.06) / (len(mems) - 1)
    mem_y = {}
    for k, m in enumerate(mems):
        y = y0 - k * dy
        mem_y[m] = y
        ax.plot([L - 0.005, R], [y, y], color="#d0d6dd", lw=0.6, zorder=0)
        ax.text(L - 0.012, y, m, ha="right", va="center", fontsize=6.8, color=INK)
    # marks: read = blue hollow circle, write = orange filled square, both = both
    for st, cods in stages:
        for c in cods:
            x = cod_x[c.name]
            ys = [mem_y[m] for m in set(c.reads) | set(c.writes) if m in mem_y]
            if ys:
                ax.plot([x, x], [min(ys), max(ys)], color="#9aa7b4", lw=0.8, zorder=1)
            for m in c.reads:
                if m in mem_y:
                    ax.plot(x - 0.007, mem_y[m], "o", ms=4.2, mfc="white", mec="#2f6db5", mew=1.1, zorder=3)
            for m in c.writes:
                if m in mem_y:
                    ax.plot(x + 0.007, mem_y[m], "s", ms=4.2, mfc="#e07020", mec="#e07020", zorder=3)
    ax.plot(L + 0.01, 0.022, "o", ms=4.2, mfc="white", mec="#2f6db5", mew=1.1)
    ax.text(L + 0.022, 0.022, "reads", va="center", fontsize=6.6)
    ax.plot(L + 0.09, 0.022, "s", ms=4.2, mfc="#e07020", mec="#e07020")
    ax.text(L + 0.102, 0.022, "writes", va="center", fontsize=6.6)
    ax.text(L + 0.17, 0.022, "Time runs left to right, one cycle per request. Codelets never call each other:\n"
            "they meet only in memory objects. Deliberation and Learning run only when a language model is plugged in.",
            va="center", fontsize=6.2, color=MID, linespacing=1.2)
    ax.text(0.015, Hc - 0.02, "Reference agent: what each codelet reads and writes, stage by stage "
            "(drawn from the codelets' own reads and writes)", fontsize=7.6, weight="bold", color=INK, va="top")
    save(fig, "information_flow")


# ------------------------------------------------------------------ 3. reference architecture (the demo's figure)
def reference_architecture():
    ns = {}
    import style
    src = open(os.path.join(ROOT, "demo", "work", "fig", "arch_fig1_reference_architecture.py")).read()
    _save = style.save
    style.save = lambda fig, path: None
    exec(compile(src, "arch_fig1", "exec"), ns)
    style.save = _save
    save(ns["fig"], "reference_architecture")


if __name__ == "__main__":
    layers()
    information_flow()
    reference_architecture()
    print("wrote", sorted(os.listdir(OUT)))
