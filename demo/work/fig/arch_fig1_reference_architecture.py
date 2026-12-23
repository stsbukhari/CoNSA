from style import *
Wi, Hi = 7.16, 4.6
fig, ax = canvas(Wi, Hi); Hc = Hi / Wi
L = 0.015; R = 0.985
# --- tier 1: environment
ty = Hc - 0.085
n = 6; gap = 0.01; cw = (R - L - (n - 1) * gap) / n
colx = lambda i: L + i * (cw + gap)
box(ax, L, ty, R - L, 0.075, "", fc="#f6f6f6", ec=MID, ls=(0, (4, 2)))
box(ax, colx(0) + 0.006, ty + 0.01, cw - 0.012, 0.036, "top RGB-D camera\n+ instance masks", fc="white", fs=6.5)
box(ax, colx(1) + 0.006, ty + 0.01, cw - 0.012, 0.036, "person:\nrequest text", fc="white", fs=6.5)
box(ax, colx(2) + 0.006, ty + 0.01, cw - 0.012, 0.036, "arm + parallel-jaw\ngripper", fc="white", fs=6.5)
ax.text(colx(3) + 0.004, ty + 0.054, "Environment (simulation)", fontsize=7.4, weight="bold", color=INK, va="center")
ax.text(colx(3) + 0.004, ty + 0.026, "MuJoCo arm models of UR5, myBuddy 280\nand Baxter (approximate), table and\nhousehold objects with random size, mass, friction", fontsize=6.3, color=INK, va="center", linespacing=1.2)
# --- tier 2: cycle
stages = [("Remember", [("Perception", 0)]), ("Understand", [("ContextGraph", 0), ("Reasoner", 0), ("Deliberation", 1), ("EpisodicRecall", 1)]),
          ("Apply", [("Rule", 0), ("Execution", 1)]), ("Analyze", [("Monitor", 1)]), ("Evaluate", [("Episode", 0)]), ("Create", [("Learning", 1)])]
cx0 = L
sy = ty - 0.085
centers = {}; colbot = []
ax.text(colx(4) + 0.006, (ty + sy + 0.035) / 2, "Cognitive cycle: one per request;\nstages follow Bloom's revised taxonomy,\nbuilding on Bukhari and Qazi (2021)", fontsize=6.6, weight="bold", color=INK, va="center", linespacing=1.2)
for i, (st, cods) in enumerate(stages):
    x = cx0 + i * (cw + gap)
    box(ax, x, sy, cw, 0.034, f"{i+1}  {st}", fc=F["stage"], ec=F["stage"], color="white", weight="bold", fs=7.6)
    if i < n - 1: arrow(ax, (x + cw, sy + 0.017), (x + cw + gap, sy + 0.017), ms=5)
    y = sy - 0.006
    for nm, cond in cods:
        y -= 0.03
        box(ax, x + 0.006, y, cw - 0.012, 0.026, nm, fc=F["cond"] if cond else F["codelet"], ls=(0, (3, 2)) if cond else "-", fs=6.8)
        centers[nm] = (x + cw / 2, y)
    colbot.append(y)
cyc_bottom = sy - 0.006 - 4 * 0.03
# workspace
wy = cyc_bottom - 0.05
BR = 0.935
box(ax, L, wy, BR - L, 0.032, "Stage-winner record (CycleMind): after each stage, notes the codelet with the highest activation (after CST's MAX policy). No codelet reads it.", fc=F["ws"], ec=MID, fs=6.4)
for i in range(n):
    x = cx0 + i * (cw + gap) + cw / 2
    arrow(ax, (x, colbot[i] - 0.001), (x, wy + 0.033), ls=(0, (1.5, 1.5)), lw=0.7, color=MID, ms=4)
# environment links (straight)
for i, lab, up in ((0, "frames, depth,\nmasks", False), (1, "request text", False), (2, "grasp, lift,\nhand over", True)):
    x = colx(i) + cw / 2
    if up: arrow(ax, (x, sy + 0.035), (x, ty - 0.001), lw=0.9, ms=6, z=4)
    else: arrow(ax, (x, ty + 0.009), (x, sy + 0.035), lw=0.9, ms=6)
    ax.text(x + 0.008, (ty + sy + 0.044) / 2 + 0.004, lab, fontsize=6.0, color=INK, va="center", linespacing=1.1)
arrow(ax, (colx(3) + 0.03, sy + 0.035), (colx(2) + cw - 0.012, ty + 0.009), lw=0.9, ms=6, ls=(0, (3, 2)), z=4)
ax.text(colx(3) + 0.036, (ty + sy + 0.044) / 2 + 0.004, "one retry\n(Monitor)", fontsize=6.0, color=INK, va="center", linespacing=1.1)
# --- tier 3: memory systems
my = wy - 0.035 - 0.105
ax.text(L, my + 0.112, "Memory systems (memory objects in CycleMind)", fontsize=7.2, weight="bold", color=INK)
mems = [("Sensory", "request\npercepts\n(object frames)"), ("Working", "situation (CG), evidence,\nranking, decision,\nfacts, rule firings"),
        ("Semantic", "semantic network\n(ConceptNet style)\nframe ontology"), ("Procedural", "production rules\n(feasibility and\nrepair rules)"),
        ("Episodic", "Episode Ideas\n(private to the home)"), ("Motor", "robot frame (payload,\nreach, gripper span)\nlast outcome")]
mw = cw
for i, (nm, txt) in enumerate(mems):
    x = cx0 + i * (cw + gap)
    box(ax, x, my, mw, 0.1, "", fc=F["mem"])
    ax.text(x + mw / 2, my + 0.085, nm, ha="center", va="center", fontsize=7.2, weight="bold", color=INK)
    ax.text(x + mw / 2, my + 0.038, txt, ha="center", va="center", fontsize=6.1, color=INK, linespacing=1.2)
MX = 0.96
ax.plot([colx(0) + 0.006, MX], [cyc_bottom - 0.006, cyc_bottom - 0.006], color=INK, lw=1.0)
for i in range(n): ax.plot([colx(i) + cw / 2 - 0.035, colx(i) + cw / 2 - 0.035], [cyc_bottom - 0.006, colbot[i] - 0.001], color=INK, lw=1.0)
arrow(ax, (MX, cyc_bottom - 0.006), (MX, my + 0.1 + 0.002), lw=1.2, ms=7, style="<|-|>")
ax.text(MX - 0.008, (my + 0.1 + wy) / 2 - 0.004, "codelets read and write memory objects", fontsize=6.4, va="center", ha="right", color=INK)
# --- tier 4: core
cy = my - 0.075
box(ax, L, cy, 0.47, 0.055, "", fc=F["cst"])
ax.text(L + 0.235, cy + 0.04, "From CST-Python 0.3.0 (LGPL-3.0, used as a library)", ha="center", fontsize=6.8, weight="bold", color=INK, va="center")
ax.text(L + 0.235, cy + 0.016, "Mind  \u00b7  MemoryObject  \u00b7  Codelet", ha="center", fontsize=6.8, color=INK, va="center")
box(ax, 0.515, cy, R - 0.515, 0.055, "", fc=F["new"])
ax.text((0.515 + R) / 2, cy + 0.04, "Core added by CoNSA (Python)", ha="center", fontsize=6.8, weight="bold", color=INK, va="center")
ax.text((0.515 + R) / 2, cy + 0.016, "ConsaCodelet  \u00b7  CycleMind  \u00b7  Idea  \u00b7  stage-winner record", ha="center", fontsize=6.8, color=INK, va="center")
# legend (bottom row)
lx, ly = L, cy - 0.025
box(ax, lx, ly - 0.007, 0.025, 0.014, "", fc=F["codelet"], r=0.003); ax.text(lx + 0.03, ly, "codelet runs every cycle", fontsize=6.2, va="center")
box(ax, lx + 0.2, ly - 0.007, 0.025, 0.014, "", fc=F["cond"], ls=(0, (3, 2)), r=0.003); ax.text(lx + 0.23, ly, "runs only when its condition holds", fontsize=6.2, va="center")
ax.set_ylim(cy - 0.042, Hc)
fig.set_size_inches(Wi, Wi * (Hc - cy + 0.042))
save(fig, "out/arch_fig1_reference_architecture")
