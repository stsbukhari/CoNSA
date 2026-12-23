import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "svg.fonttype": "none", "pdf.fonttype": 42})
INK = "#1f2a36"; MID = "#5b6b7c"
# fills chosen to stay distinct in grayscale (lightness 96/88/78/66 %)
F = {"stage": "#2f4b66", "codelet": "#dfe9f3", "cond": "#ffffff", "mem": "#f1e6d3", "cst": "#e3e3e3", "new": "#cfe3d4", "ws": "#efefef"}
def box(ax, x, y, w, h, text, fc="#ffffff", ec=INK, ls="-", lw=0.9, fs=8, color=INK, weight="normal", r=0.012, ha="center", va="center", z=2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, ls=ls, lw=lw, zorder=z)
    ax.add_patch(p)
    tx = x + w / 2 if ha == "center" else x + 0.008
    ax.text(tx, y + h / 2, text, ha=ha, va=va, fontsize=fs, color=color, weight=weight, zorder=z + 1, linespacing=1.25)
    return p
def arrow(ax, p1, p2, ls="-", lw=0.9, color=INK, style="-|>", ms=7, cs="arc3,rad=0", z=1):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=ms, lw=lw, ls=ls, color=color, connectionstyle=cs, zorder=z, shrinkA=0, shrinkB=0))
def canvas(w_in, h_in):
    fig = plt.figure(figsize=(w_in, h_in)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, h_in / w_in); ax.axis("off")
    return fig, ax
def save(fig, path):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=300 if ext == "png" else None)
