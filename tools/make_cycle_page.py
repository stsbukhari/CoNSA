"""Builds the clickable Bloom-cycle guide from the code itself:

  docs/bloom_cycle.html          open in a browser: click a stage to see its codelets, what they
                                 read and write, the source file and a cell you can run
  docs/bloom_cycle.md            the same content as a GitHub page
  tutorials/T11_explore_the_cycle.ipynb   one runnable cell per stage

The codelet names, docstrings, memories and source lines are read from consa.robotics, so the
guide cannot drift from the code (tests/test_cycle_page.py checks that the files are current).

    python tools/make_cycle_page.py          # rebuild
    python tools/make_cycle_page.py --check  # exit 1 if a file is out of date
"""
from __future__ import annotations

import inspect
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from consa.cycle.bloom import BLOOM_STAGES, STAGE_ROLE  # noqa: E402
from consa.robotics import codelets as C  # noqa: E402

# Which reference-agent codelet sits in which stage (as in ReferenceAgent.build).
STAGE_CODELETS = {
    "remember": ["PerceptionCodelet"],
    "understand": ["ContextGraphCodelet", "ReasonerCodelet", "DeliberationCodelet", "EpisodicRecallCodelet"],
    "apply": ["RuleCodelet", "ExecutionCodelet"],
    "analyze": ["MonitorCodelet"],
    "evaluate": ["EpisodeCodelet"],
    "create": ["LearningCodelet"],
}

# Plain-language account of each stage in CoNSA (written for this guide).
STAGE_TEXT = {
    "remember": "The robot looks at the table. Each object it sees becomes a frame (an Idea with slots such as "
                "label, distance and grasp width), and simple facts such as perceived(cup_1) go into working memory. "
                "Nothing is decided yet: this stage only brings what is there into memory.",
    "understand": "The robot works out what the request means here and now. It builds a conceptual graph of the "
                  "situation (who asked, what, when, what is on the table), collects knowledge paths from the "
                  "semantic network, and a reasoner scores every object and 'none'. If the scores are close, a "
                  "language model may deliberate; if this exact situation happened before, episodic recall may "
                  "follow the past choice.",
    "apply": "The robot checks the choice against its body and then acts. Feasibility rules refuse an object that "
             "is too heavy, too wide or too far, and the next object in the ranking is tried. Then the arm grasps "
             "and hands over the chosen object.",
    "analyze": "Only when the attempt failed. Repair rules look at what went wrong (slipped, dropped, grasp failed) "
               "and allow one more try with a new grasp. If the attempt succeeded, nothing runs here.",
    "evaluate": "The robot compares its choice with what the person wanted (the feedback) and stores the whole "
                "situation as an episode in episodic memory, so it can recall it next time.",
    "create": "Optional, and off by default. With a learner attached, each piece of feedback becomes a training "
              "example; when enough have been collected, the learner updates itself, but only if a held-out "
              "check does not get worse.",
}

TUTORIAL = {"remember": "T03", "understand": "T04", "apply": "T05", "analyze": "T05", "evaluate": "T06",
            "create": "T09"}

EXAMPLE = '''request, time, objects = "I am thirsty", "evening", ["cup", "bottle", "book", "apple"]
robot, wanted = "ur5", "cup"'''

INPUTS = '''from consa.support import ask_text, ask_list, ask_choice
request = ask_text("Your request", example="I am thirsty")
time = ask_text("Time of day", example="evening")
objects = ask_list("Objects on the table", example="cup, bottle, book, apple")
robot = ask_choice("Robot", ["ur5", "mybuddy", "baxter"], example="ur5")
wanted = ask_choice("Which object do you really want?", objects, example=objects[0])'''

SETUP = '''from consa.robotics import ReferenceAgent, ToyWorld, measured_table
from consa.robotics.ask import knowledge
from consa.learning import CountingLearner

net, about = knowledge()                      # ConceptNet if you built it (T4), otherwise mini_kb
table = measured_table(objects, seed=0)       # simulated camera measurements of your objects
for o in table:                               # scripted failure (no physics here): the first grasp
    if o["label"] == wanted:                  # of the wanted object slips, so Analyze has work to do
        o["fail"] = ["slipped"]
learner = CountingLearner(every=1)            # learns after every request (for the demo)
agent = ReferenceAgent(robot=robot, net=net, llm=learner, llm_gate=0.0, learn=True)
result = agent.handle(dict(utterance=request, time=time, wanted=wanted), ToyWorld(table))
mind = agent.last_mind
print("knowledge:", about)
print("decided:", result["decided"], "| outcome:", result["outcome"], "| attempts:", result["attempts"])'''

PAGE_SETUP = EXAMPLE + "\n\n" + SETUP

CELL = {
    "remember": '''print(mind.read("candidates"))                      # what the camera found
print(mind.read("percepts")[table[0]["name"]].to_text())   # the frame of one object
print(sorted(f for f in mind.read("facts") if f[0] == "perceived"))''',
    "understand": '''print(mind.read("situation").linear_form())         # the conceptual graph
for line in mind.read("evidence")[:4]:              # knowledge paths from the semantic network
    print(line)
print(mind.read("ranking"))                         # the reasoner's scores''',
    "apply": '''print(result["explanation"])                        # which rules fired, and why
print(mind.read("decision"))                        # the object that passed the rules''',
    "analyze": '''print(mind.read("outcome"))                         # status and number of attempts
print([f for f in mind.read("firings") if f[0].startswith("R6")])   # the repair rule''',
    "evaluate": '''episodes = mind.read("episodic")
print(len(episodes), "episode(s) stored")
result2 = agent.handle(dict(utterance=request, time=time, wanted=wanted), ToyWorld(table))
print("second time decided by:", result2["decided_by"])''',
    "create": '''print(mind.read("learning"))                        # the update, kept or rolled back
print(result["stages"]["create"])''',
}


def codelet_info(name):
    cls = getattr(C, name)
    src = os.path.relpath(inspect.getsourcefile(cls), ROOT).replace(os.sep, "/")
    line = inspect.getsourcelines(cls)[1]
    doc = " ".join((inspect.getdoc(cls) or "").split())
    doc = doc.split(": ", 1)[1] if ": " in doc[:14] else doc       # drop the "Stage:" prefix
    doc = doc[:1].upper() + doc[1:]
    return dict(name=name, doc=doc, reads=list(cls.reads), writes=list(cls.writes), src=src, line=line)


def data():
    return [dict(stage=s, role=STAGE_ROLE[s], text=STAGE_TEXT[s], tutorial=TUTORIAL[s], cell=CELL[s],
                 codelets=[codelet_info(n) for n in STAGE_CODELETS[s]]) for s in BLOOM_STAGES]


# ------------------------------------------------------------------------------------- markdown
def make_md(D):
    out = ["# The Bloom cycle, stage by stage", "",
           "<!-- built by tools/make_cycle_page.py from the code; do not edit by hand -->", "",
           "Every request to CoNSA's reference agent passes once through six stages, named after the levels "
           "of Bloom's revised taxonomy (Anderson and Krathwohl, 2001), building on the Bloom-based cognitive "
           "cycle of Bukhari and Qazi (2021). Each stage is a group of codelets in a `CycleMind`. After each "
           "stage the workspace records which codelet won.", "",
           "For a clickable version, open [`bloom_cycle.html`](bloom_cycle.html) in your browser. To run every "
           "stage yourself, open [`T11_explore_the_cycle.ipynb`](../tutorials/T11_explore_the_cycle.ipynb). "
           "Words in **bold** are in the [glossary](glossary.md).", "",
           " → ".join(f"[{d['stage'].capitalize()}](#{i + 1}-{d['stage']})" for i, d in enumerate(D)), "",
           "All examples below use this run. In the notebook you type the request, objects and robot; "
           "the page shows the example answers:",
           "", "```python", EXAMPLE, "", SETUP, "```", ""]
    for i, d in enumerate(D):
        out += [f"## {i + 1}. {d['stage'].capitalize()}", "", f"*{d['role']}*", "", d["text"], "",
                "| Codelet | What it does | Reads | Writes |", "| --- | --- | --- | --- |"]
        for c in d["codelets"]:
            out.append(f"| [`{c['name']}`](../{c['src']}#L{c['line']}) | {c['doc']} | "
                       f"{', '.join(c['reads'])} | {', '.join(c['writes'])} |")
        out += ["", "Try it (after the setup above):", "", "```python", d["cell"], "```", "",
                f"Learn more: tutorial {d['tutorial']}.", ""]
    return "\n".join(out)


# ----------------------------------------------------------------------------------------- html
def make_html(D):
    n = len(D)
    import math
    cx, cy, R = 260, 230, 165
    nodes = []
    for i, d in enumerate(D):
        a = -math.pi / 2 + 2 * math.pi * i / n
        x, y = cx + R * math.cos(a), cy + R * math.sin(a)
        nodes.append(f'<g class="node" data-i="{i}" tabindex="0" role="button" aria-label="{d["stage"]}">'
                     f'<circle cx="{x:.0f}" cy="{y:.0f}" r="52"/>'
                     f'<text x="{x:.0f}" y="{y - 4:.0f}">{i + 1}</text>'
                     f'<text class="nm" x="{x:.0f}" y="{y + 16:.0f}">{d["stage"].capitalize()}</text></g>')
    arrows = []
    for i in range(n):
        a0 = -math.pi / 2 + 2 * math.pi * (i + 0.5) / n
        x, y = cx + R * math.cos(a0), cy + R * math.sin(a0)
        rot = math.degrees(a0) + 90
        arrows.append(f'<path class="arr" d="M -7 -6 L 5 0 L -7 6 z" transform="translate({x:.0f},{y:.0f}) rotate({rot:.0f})"/>')
    svg = (f'<svg viewBox="0 0 520 460" role="img" aria-label="Bloom cycle">'
           f'<circle class="ring" cx="{cx}" cy="{cy}" r="{R}"/>' + "".join(arrows) + "".join(nodes) +
           f'<text class="mid" x="{cx}" y="{cy - 6}">one request,</text>'
           f'<text class="mid" x="{cx}" y="{cy + 14}">one cycle</text></svg>')
    payload = json.dumps(D)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>CoNSA: the Bloom cycle, stage by stage</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<!-- built by tools/make_cycle_page.py from the code; do not edit by hand -->
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;color:#1f2a36;background:#f6f7f9}}
header{{padding:18px 28px;background:#1f3b5c;color:#fff}} header h1{{margin:0;font-size:22px}}
header p{{margin:6px 0 0;opacity:.85;font-size:14px}}
main{{display:flex;gap:24px;padding:20px 28px;flex-wrap:wrap}}
#cycle{{flex:0 0 520px;max-width:100%}} #panel{{flex:1;min-width:320px;background:#fff;border-radius:10px;padding:18px 22px;box-shadow:0 1px 3px #0002}}
.ring{{fill:none;stroke:#9fb3c8;stroke-width:3}} .arr{{fill:#9fb3c8}}
.node{{outline:none}} .node circle{{fill:#fff;stroke:#2f5d8a;stroke-width:3;cursor:pointer}} .node text{{text-anchor:middle;font-size:20px;font-weight:700;fill:#2f5d8a;pointer-events:none}}
.node .nm{{font-size:14px;font-weight:600}} .node:hover circle,.node:focus circle{{fill:#e8f0f8}}
.node.on circle{{fill:#2f5d8a}} .node.on text{{fill:#fff}} .mid{{text-anchor:middle;font-size:15px;fill:#6b7c8f}}
h2{{margin:0 0 2px}} .role{{color:#6b7c8f;font-style:italic;margin:0 0 10px}}
table{{border-collapse:collapse;width:100%;font-size:14px;margin:10px 0}} th,td{{border-bottom:1px solid #e3e8ee;padding:6px;text-align:left;vertical-align:top}}
code,pre{{font-family:ui-monospace,Consolas,monospace;font-size:13px}} pre{{background:#0f1b2a;color:#e6edf3;padding:12px;border-radius:8px;overflow:auto}}
.tag{{display:inline-block;background:#e8f0f8;border-radius:4px;padding:0 5px;margin:1px}}
button{{font:inherit;font-size:13px;border:1px solid #2f5d8a;background:#fff;color:#2f5d8a;border-radius:6px;padding:3px 10px;cursor:pointer}}
details{{margin-top:12px}} a{{color:#2f5d8a}}
</style></head><body>
<header><h1>The Bloom cycle, stage by stage</h1>
<p>Click a stage. Each request passes once through all six; each stage is a group of codelets in a CycleMind
(Bloom's revised taxonomy, building on Bukhari and Qazi, 2021).</p></header>
<main><div id="cycle">{svg}
<details><summary>Setup used by every "try it" cell</summary><pre id="setup"></pre><button data-copy="setup">Copy</button></details>
<p>Run all of it in <a href="../tutorials/T11_explore_the_cycle.ipynb">tutorial T11</a>. Terms are explained in the <a href="glossary.md">glossary</a>.</p>
</div><section id="panel" aria-live="polite"></section></main>
<script>
const D = {payload};
const SETUP = {json.dumps(PAGE_SETUP)};
const esc = s => s.replace(/[&<>]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;"}})[c]);
document.getElementById("setup").textContent = SETUP;
function show(i) {{
  const d = D[i];
  document.querySelectorAll(".node").forEach(n => n.classList.toggle("on", +n.dataset.i === i));
  const rows = d.codelets.map(c => `<tr><td><a href="../${{c.src}}#L${{c.line}}"><code>${{c.name}}</code></a><br><small>${{c.src}}:${{c.line}}</small></td>
    <td>${{esc(c.doc)}}</td><td>${{c.reads.map(r => `<span class=tag>${{r}}</span>`).join(" ")}}</td>
    <td>${{c.writes.map(r => `<span class=tag>${{r}}</span>`).join(" ")}}</td></tr>`).join("");
  document.getElementById("panel").innerHTML = `<h2>${{i + 1}}. ${{d.stage[0].toUpperCase() + d.stage.slice(1)}}</h2>
    <p class=role>${{esc(d.role)}}</p><p>${{esc(d.text)}}</p>
    <table><tr><th>Codelet</th><th>What it does</th><th>Reads</th><th>Writes</th></tr>${{rows}}</table>
    <p><b>Try it</b> (after the setup):</p><pre id="cell">${{esc(d.cell)}}</pre><button data-copy="cell">Copy</button>
    <p>Learn more: tutorial ${{d.tutorial}}.
    ${{i > 0 ? `<button onclick="show(${{i - 1}})">← ${{D[i - 1].stage}}</button>` : ""}}
    ${{i < D.length - 1 ? `<button onclick="show(${{i + 1}})">${{D[i + 1].stage}} →</button>` : ""}}</p>`;
}}
document.querySelectorAll(".node").forEach(n => {{
  n.addEventListener("click", () => show(+n.dataset.i));
  n.addEventListener("keydown", e => {{ if (e.key === "Enter" || e.key === " ") show(+n.dataset.i); }});
}});
document.addEventListener("click", e => {{
  const id = e.target.dataset && e.target.dataset.copy;
  if (id && navigator.clipboard) navigator.clipboard.writeText(document.getElementById(id).textContent);
}});
show(0);
</script></body></html>
"""


# ------------------------------------------------------------------------------------- notebook
def make_nb(D):
    import nbformat as nbf
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    n.cells.append(md("# T11 · Explore the cycle, stage by stage\n\n"
                      "**Goal:** see what each of the six Bloom stages does in one real request, by reading the "
                      "memories each stage wrote.\n\n**Time:** 20 minutes. **Before:** T2 and T8.\n\n"
                      "The same content, clickable: `docs/bloom_cycle.html`."))
    n.cells.append(md("## Your inputs\nType your own request, objects and robot, and the object you really "
                      "want (press Enter to keep the example)."))
    n.cells.append(code(INPUTS))
    n.cells.append(md("## Setup\nThe camera measurements are simulated. The first grasp of the object you want "
                      "is scripted to slip, because this toy world has no physics and Analyze needs a failure "
                      "to repair."))
    n.cells.append(code(SETUP))
    for i, d in enumerate(D):
        names = ", ".join(f"`{c['name']}`" for c in d["codelets"])
        n.cells.append(md(f"## {i + 1}. {d['stage'].capitalize()}\n*{d['role']}*\n\n{d['text']}\n\n"
                          f"Codelets: {names}."))
        n.cells.append(code(d["cell"]))
    n.cells.append(md("## Your turn\nRun the notebook again with another request and robot (try myBuddy, whose "
                      "reach is only 0.28 m). Which stage changes most? Then try the graded exercises in `exercises/`."))
    for c in n.cells:
        c.pop("id", None)
    n.nbformat_minor = 4
    return nbf.writes(n)


def outputs():
    D = data()
    return {os.path.join(ROOT, "docs", "bloom_cycle.md"): make_md(D) + "\n",
            os.path.join(ROOT, "docs", "bloom_cycle.html"): make_html(D),
            os.path.join(ROOT, "tutorials", "T11_explore_the_cycle.ipynb"): make_nb(D) + "\n"}


def main():
    check = "--check" in sys.argv
    stale = []
    for path, text in outputs().items():
        old = open(path, encoding="utf-8").read() if os.path.exists(path) else None
        if old != text:
            stale.append(os.path.relpath(path, ROOT))
            if not check:
                with open(path, "w", encoding="utf-8", newline="\n") as f:
                    f.write(text)
    if check:
        print("out of date: " + ", ".join(stale) if stale else "all current")
        return 1 if stale else 0
    print("wrote " + ", ".join(stale) if stale else "nothing to change")
    return 0


if __name__ == "__main__":
    sys.exit(main())
