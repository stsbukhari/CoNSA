"""Builds tutorials T0-T10. Usage: python tools/build_tutorials.py tutorials  (edit here, then rebuild)."""
import nbformat as nbf
import os, sys

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)


def nb(fname, cells):
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for kind, src in cells:
        src = src.strip("\n")
        n.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    nbf.write(n, os.path.join(OUT, fname))


M, C = "md", "code"

nb("T00_install_and_check.ipynb", [
(M, """# T0 · Install and check CoNSA

**Goal:** have CoNSA working on your own laptop (Windows, macOS or Linux), with no database, GPU or robot.

**Time:** 15 minutes.

## 1. Install Python
Install Python 3.10 or newer from python.org (on Windows tick *Add python.exe to PATH*), or use Anaconda.

## 2. Install CoNSA
Open a terminal (Windows: *Anaconda Prompt* or *Command Prompt*) and run **one** of these:

```
pip install "consa[tutorials] @ git+https://github.com/stsbukhari/CoNSA.git"   # if you have access to the repository
pip install "CoNSA.zip[tutorials]"                                             # from the zip file your teacher gave you
```

The `[tutorials]` part also installs Jupyter, so you can open these notebooks.

## 3. Check it
In the terminal run `python -m consa check`. The next cell does the same from inside this notebook."""),
(C, """from consa.__main__ import check
check()"""),
(M, """You should see `[ok]` lines and *CoNSA is ready*. Lines with `[--]` are optional extras you do not need yet.

## 4. See a whole robot mind run once
The demo runs CoNSA's reference agent on a toy table. For each request it prints the six stages of its
cognitive cycle, named after **Bloom's revised taxonomy**: Remember, Understand, Apply, Analyze, Evaluate, Create.
You will build each part yourself in the following tutorials."""),
(C, """from consa.__main__ import demo
demo()"""),
(M, """## If something goes wrong
| Message | What to do |
| --- | --- |
| `No module named consa` | The notebook uses a different Python than the one you installed into. In the terminal run `python -m pip install ...` with the same `python` that starts Jupyter. |
| `cst_python missing` | `pip install cst_python` |
| `CoNSA needs Python 3.10 or newer` | Install a newer Python. |

**Next:** T1, your first codelet."""),
])

nb("T01_first_codelet.ipynb", [
(M, """# T1 · Your first codelet and memory

**Goal:** understand the two building blocks of every CoNSA (and CST) mind: **memory objects** and **codelets**.

- A **memory object** is a named box that holds one piece of information.
- A **codelet** is a small piece of code that reads some memory objects and writes others. Codelets never call each other: they talk only through memory.
- A **mind** (`CycleMind`) holds the memories and the codelets.

**Time:** 30 minutes."""),
(C, """from consa import ConsaCodelet, CycleMind

mind = CycleMind(["temperature", "feeling"])   # two memory objects
mind.write("temperature", 14)
print(mind.read("temperature"), mind.read("feeling"))   # an empty memory reads as None"""),
(M, """## A codelet
A codelet is a class. `reads` and `writes` name its memories; `proc()` does the work.
Inside a codelet use `self.get(name)` to read and `self.put(name, value)` to write."""),
(C, """class FeelCold(ConsaCodelet):
    reads = ("temperature",)
    writes = ("feeling",)

    def proc(self):
        t = self.get("temperature")
        self.put("feeling", "cold" if t < 18 else "fine")

mind.add(FeelCold(mind), "feel")   # every codelet belongs to a stage; here a stage called "feel"
mind.cycle()                       # run every stage once
print(mind.read("feeling"))"""),
(M, """## Change the world, run again"""),
(C, """mind.write("temperature", 25)
mind.cycle()
print(mind.read("feeling"))"""),
(M, """## Two codelets in a chain
The second codelet reads what the first one wrote. Because codelets only share memories, you can replace one without touching the other."""),
(C, """class Act(ConsaCodelet):
    reads, writes = ("feeling",), ("action",)

    def proc(self):
        self.put("action", "close the window" if self.get("feeling") == "cold" else "do nothing")

mind.add(Act(mind), "act")
for t in (12, 22):
    mind.write("temperature", t)
    mind.cycle()
    print(t, "->", mind.read("feeling"), "->", mind.read("action"))"""),
(M, """## Exercises
1. Add a codelet `FeelHot` that writes `"hot"` above 28 °C. Where must it go so that `Act` sees it?
2. Make `Act` say `"open the window"` when it is hot.
3. What happens if you forget `proc()`? Try it: CoNSA tells you what is missing.

**Glossary:** memory object, codelet, mind, stage (see `docs/glossary.md`). **Next:** T2, the cognitive cycle."""),
])

nb("T02_cognitive_cycle.ipynb", [
(M, """# T2 · The cognitive cycle: stages, activation, threshold, workspace

**Goal:** see how a CoNSA mind decides *which* codelets run, *in what order*, and what wins the **global workspace**.

- **Stages** run in a fixed order, each codelet once per cycle. This makes every run repeatable.
- Each codelet has an **activation** in [0, 1] (how relevant it is now) and a **threshold**. It runs only if activation ≥ threshold. This is CST's codelet contract.
- After each stage, the codelet with the highest activation wins the **spotlight** and its output is broadcast into the `workspace` memory. A broadcast matters only for codelets that read `workspace`."""),
(C, """from consa import ConsaCodelet, CycleMind
from consa.support import trace_table

class Hunger(ConsaCodelet):
    reads, writes = ("hours_since_meal",), ("hunger",)
    def proc(self):
        self.put("hunger", min(1.0, self.get("hours_since_meal") / 6))

class Eat(ConsaCodelet):
    reads, writes = ("hunger",), ("action",)
    def calculate_activation(self):          # how relevant am I now?
        self.activation = self.get("hunger", 0.0)
    def proc(self):
        self.put("action", "eat")

mind = CycleMind(["hours_since_meal", "hunger", "action"], stages=["sense", "act"])
mind.add(Hunger(mind), "sense")
mind.add(Eat(mind, threshold=0.5), "act")    # runs only when hunger >= 0.5

for h in (1, 4):
    mind.write("action", None)
    mind.write("hours_since_meal", h)
    mind.cycle()
    print(f"{h} h -> hunger {mind.read('hunger'):.2f}, action {mind.read('action')}")
print()
print(trace_table(mind))"""),
(M, """The **trace** records every codelet's activation and whether it ran. CoNSA uses it for explanations and for switching modules off in experiments.

## Repeatability
CST runs every codelet on its own thread, so the order changes from run to run. CoNSA's `CycleMind` runs stages in order, so two runs give the same trace."""),
(C, """def run():
    m = CycleMind(["hours_since_meal", "hunger", "action"], stages=["sense", "act"])
    m.add(Hunger(m), "sense"); m.add(Eat(m, threshold=0.5), "act")
    for h in range(8):
        m.write("hours_since_meal", h); m.cycle()
    return m.trace
print("identical runs:", run() == run())"""),
(M, """## The global workspace
`mind.workspace()` lists the winner of each stage. A codelet that reads `workspace` can react to whatever won, e.g. stop everything when an alarm wins."""),
(C, """class Alarm(ConsaCodelet):
    reads, writes = ("smoke",), ("alarm",)
    def calculate_activation(self):
        self.activation = 0.95 if self.get("smoke") else 0.0
    def proc(self):
        self.put("alarm", "fire!")

class Listener(ConsaCodelet):
    reads, writes = ("workspace",), ("reaction",)
    def proc(self):
        ws = self.get("workspace", [])
        self.put("reaction", "evacuate" if ws and ws[-1]["codelet"] == "Alarm" else "carry on")

m = CycleMind(["smoke", "alarm", "reaction"], stages=["sense", "react"])
m.add(Alarm(m), "sense"); m.add(Listener(m), "react")
for smoke in (False, True):
    m.write("smoke", smoke); m.cycle()
    print("smoke" if smoke else "clear", "->", m.read("reaction"))"""),
(M, """## Stages on a slower clock
`mind.add(codelet, "sleep", every=5)` runs a stage only every fifth cycle, e.g. for consolidating memories (like a robot's "sleep").

## Exercises
1. Lower `Eat`'s threshold to 0.2. After how many hours does it eat now?
2. Add a `Sleep` stage with `every=3` that counts how often it ran. Run 10 cycles.
3. Draw your mind: `from consa.support import to_mermaid; print(to_mermaid(mind))` and paste it into a Mermaid viewer.

**Next:** T3, knowledge as Ideas and frames."""),
])

nb("T03_ideas_and_frames.ipynb", [
(M, """# T3 · Ideas, frames and inheritance

**Goal:** represent knowledge as **Ideas** and organise it in a **frame ontology** (classes with default slots, inherited along `is_a` links, after Minsky).

An Idea has a name, a value, a category and a **scope**: 0 = possibility, 1 = existence (something that is, like *this* cup), 2 = law (something general, like the class *cup*)."""),
(C, """from consa.representation.idea import Idea
cup = Idea("cup_1", None, "AbstractObject", 1)
cup.set("colour", "white").set("mass_kg", 0.21)
print(cup.to_text())
print(cup.slot("mass_kg"))"""),
(M, """## A small ontology
Classes carry defaults. An instance (a **frame**) inherits what it does not say itself."""),
(C, """from consa.representation.ontology import Ontology
onto = Ontology()
onto.cls("container", affordance="drinkable", fragile=True)
onto.cls("cup", "container", typical_mass_kg=0.2)
onto.cls("bottle", "container", fragile=False, typical_mass_kg=0.5)

b = onto.frame("bottle", "bottle_1", mass_kg=0.48)
c = onto.frame("cup", "cup_1")
print("bottle fragile:", b.slot("fragile"), "| cup fragile:", c.slot("fragile"))
print("bottle affordance (inherited):", b.slot("affordance"))
print("cup ancestors:", onto.ancestors("cup"))"""),
(M, """## The household ontology
CoNSA comes with 17 household object classes and three robot classes (UR5, myBuddy 280, Baxter). The physical values are illustrative, chosen for teaching and simulation."""),
(C, """from consa.robotics import household_ontology, robot_frame
H = household_ontology()
print(H.subclasses("container"))
print("banana fragility:", H["banana"].slot("fragility"), "friction:", H["banana"].slot("friction"))
r = robot_frame(H, "mybuddy")
print("myBuddy payload:", r.slot("payload_kg"), "kg, reach:", r.slot("reach_m"), "m")"""),
(M, """## Saving knowledge
Ideas can be saved to JSON and loaded again, links and shared parts included."""),
(C, """from consa.representation.idea import dump_ideas, load_ideas
data = dump_ideas([b])
b2 = load_ideas(data)[0]
print(b2.slot("mass_kg"), b2.links("is_a")[0].value.name)"""),
(M, """## Exercises
1. Add a class `mug` under `cup` that is not fragile. Check what a mug frame inherits.
2. Try `H["mugg"]`. Read the error message.
3. Which household classes can myBuddy lift according to their typical mass?

**Next:** T4, semantic networks and conceptual graphs."""),
])

nb("T04_semantic_network_and_conceptual_graphs.ipynb", [
(M, """# T4 · Semantic networks and conceptual graphs

**Goal:** use two classical knowledge representations:
- a **semantic network** (general knowledge: *drink is used for a cup*), like ConceptNet or WordNet;
- a **conceptual graph** (Sowa) that describes *this* situation: who asked what, when, and what is on the table.

CoNSA can keep a large semantic network in Neo4j, but here we use a tiny built-in one."""),
(C, """from consa.robotics.mini_kb import mini_kb
net = mini_kb()
for p in net.paths("thirsty", "cup"):
    print(net.path_text(p))"""),
(M, """Paths of one or two steps connect a word in the request to an object. The reasoner uses their weights; you can also build your own network:"""),
(C, """from consa.representation.semantic import InMemorySemanticNetwork
mine = InMemorySemanticNetwork([("cold", "CausesDesire", "warmth", 2.0), ("warmth", "UsedFor", "blanket", 1.5)])
print([mine.path_text(p) for p in mine.paths("cold", "blanket")])"""),
(M, """## How much does the robot know?
`mini_kb` is a teaching network of 41 hand-written edges. It knows only the words of these examples, so for most of your own sentences it finds **no path** and the robot abstains. That is not the reasoner failing: it has nothing to reason with. Check any word yourself:"""),
(C, """for word in ("thirsty", "paint", "sticky", "kettle"):
    print(f"{word:8} in mini_kb: {net.has(word)}")"""),
(M, """For your own words, build the full English **ConceptNet** once (about 480 MB download, a few minutes, CC BY-SA 4.0) in a terminal:

```
python -m consa conceptnet
```

Then load it here and ask again. It has about 1.1 million concepts, so most everyday words are in it."""),
(C, """import os
from consa.representation.semantic.conceptnet import DEFAULT, load_conceptnet
if os.path.exists(DEFAULT):
    big = load_conceptnet()
    for p in big.paths("paint", "brush")[:5]:
        print(big.path_text(p))
else:
    print("Not built yet: run  python -m consa conceptnet  in a terminal, then run this cell again.")"""),
(M, """## A conceptual graph of one request"""),
(C, """from consa.representation.conceptualgraph import ConceptualGraph
g = ConceptualGraph("situation")
user, req = g.concept("Person", "user"), g.concept("Request", "I am cold")
t, table = g.concept("Time", "night"), g.concept("Table", "workspace")
g.relate(req, "agnt", user).relate(req, "tme", t)
g.relate(g.concept("blanket", "blanket_1"), "loc", table)
print(g.linear_form())
print(g.triples())"""),
(M, """The **linear form** is readable by people; the **triples** can be fed to a graph neural network.

## Exercises
1. Add edges so that `"I am cold"` also reaches `cup` through `tea`.
2. Add the previous request `"I am tired"` to the graph with relation `succ`.
3. Why does CoNSA keep the large network outside Ideas, but build the conceptual graph as Ideas?

**Next:** T5, production rules."""),
])

nb("T05_rules_and_explanations.ipynb", [
(M, """# T5 · Production rules and explanations

**Goal:** write IF–THEN **production rules**, run them by **forward chaining**, and read the **explanation**: the chain of rules that fired.

Working memory is a set of **facts** (tuples) such as `("decided", "book_1")`."""),
(C, """from consa.representation.rules import rule, forward_chain, explain

@rule("R1_heavy", "IF decided(o) AND mass(o) > payload THEN cannot_lift(o)")
def heavy(ctx):
    return {("cannot_lift", f[1]) for f in ctx["facts"]
            if f[0] == "decided" and ctx["mass"][f[1]] > ctx["payload"]}

@rule("R2_refuse", "IF cannot_lift(o) THEN refuse(o)")
def refuse(ctx):
    return {("refuse", f[1]) for f in ctx["facts"] if f[0] == "cannot_lift"}

facts, firings = forward_chain({("decided", "book_1")}, [heavy, refuse],
                               mass={"book_1": 0.30}, payload=0.25)
print(sorted(facts))
print(explain(firings))"""),
(M, """## The robot's own rules
CoNSA's reference architecture checks every decision against the robot's body: payload, gripper opening, reach, and whether the object was seen."""),
(C, """from consa.robotics import household_ontology, robot_frame
from consa.robotics.rules import FEASIBILITY_RULES, household_rule
H = household_ontology()
frames = {"book_1": H.frame("book", "book_1", grasp_width_m=0.03, distance_m=0.2),
          "cup_1": H.frame("cup", "cup_1", grasp_width_m=0.07, distance_m=0.4)}
seen = {("perceived", n) for n in frames}
for robot in ("mybuddy", "ur5"):
    for n in frames:
        f, fired = forward_chain(seen | {("decided", n)}, FEASIBILITY_RULES, frames=frames, robot=robot_frame(H, robot))
        print(f"{robot:8} {n}: {explain(fired) or 'feasible'}")"""),
(M, """## Rules added at run time
A household can add a rule without retraining anything:"""),
(C, """no_glass = household_rule(H, "container", "a toddler lives here")
f, fired = forward_chain(seen | {("decided", "cup_1")}, FEASIBILITY_RULES + [no_glass], frames=frames, robot=robot_frame(H, "ur5"))
print(explain(fired))"""),
(M, """Here the explanation is honest because the rules **made** the decision.

## Exercises
1. Write a rule `R8_fragile_far`: refuse fragile objects farther than 0.3 m.
2. Use `household_rule` to forbid electronic devices.
3. Why is an explanation made of rule firings more trustworthy than a language model's stated reason? (Hint: T9.)

**Next:** T6, memories."""),
])

nb("T06_memories.ipynb", [
(M, """# T6 · Memories: episodic, working and spatial

**Goal:** use three memory systems a cognitive robot needs.
- **Episodic memory**: specific past events (*last evening she wanted the cup*).
- **Working memory**: a few items relevant now, which fade unless used.
- **Spatial memory**: where things were last seen, and whether that is still fresh."""),
(C, """from consa.memory import EpisodicMemory, slot_match
mem = EpisodicMemory()
mem.store("ep1", utterance="I am thirsty", time="evening", wanted="cup")
mem.store("ep2", utterance="I am thirsty", time="morning", wanted="bottle")
match = slot_match({"utterance": 0.6, "time": 0.4}, casefold=["utterance"])
score, e = mem.recall({"utterance": "i am thirsty", "time": "evening"}, match)
print(e.name, score, e.slot("wanted"))"""),
(C, """from consa.memory import WorkingMemory
wm = WorkingMemory(capacity=3, decay=0.5)
for k in ["cup", "book", "phone", "apple"]:
    wm.put(k, f"seen {k}")
print("kept:", list(wm.items))           # the weakest item was dropped
wm.tick(); wm.get("book"); wm.tick(); wm.tick()
print("after decay:", {k: round(wm.activation(k), 2) for k in wm.items})"""),
(C, """from consa.memory import SpatialMemory
sm = SpatialMemory(max_age=2)
sm.observe("cup_1", (0.2, 0.1), "cup"); sm.observe("book_1", (0.5, 0.4), "book")
print(sm.near((0, 0), 0.3))
sm.tick(3)
print(sm.where("cup_1"), "stale:", sm.stale())"""),
(M, """## Saving episodes"""),
(C, """import tempfile, os
path = os.path.join(tempfile.gettempdir(), "episodes.json")
mem.save(path)
print(len(EpisodicMemory.load(path)), "episodes reloaded")"""),
(M, """## Exercises
1. Change the match weights so time matters more than words. When does recall change its answer?
2. Give working memory a capacity of 7 and add 10 items. Which survive?
3. Build a codelet that writes every perceived object into spatial memory.

**Next:** T7, motivation, attention and action selection."""),
])

nb("T07_motivation_attention_behavior.ipynb", [
(M, """# T7 · Motivation, attention and a behaviour network

**Goal:** give an agent **needs** (drives), a way to choose what to look at (**attention**) and a way to choose actions towards a goal (a **behaviour network**, Maes 1989). These follow CST's motivational, attention and behaviour packages."""),
(C, """from consa import CycleMind
from consa.motivational import Drive, MotivationalCodelet, GoalCodelet
mind = CycleMind(["battery", "drives", "goal"], stages=["motivate", "decide"])
energy = Drive("energy", urgency_threshold=0.7, goal="recharge")
social = Drive("social", priority=0.5, goal="greet someone")
mind.add(MotivationalCodelet(mind, energy, ("battery",), lambda b: 1 - b), "motivate")
mind.add(MotivationalCodelet(mind, social, ("battery",), lambda b: 0.6), "motivate")
mind.add(GoalCodelet(mind), "decide")
for b in (0.9, 0.2):
    mind.write("battery", b); mind.cycle()
    print(f"battery {b}: goal = {mind.read('goal').name}, energy urgent = {energy.urgent}")"""),
(M, """## Attention
Bottom-up: what stands out. Top-down: what matches the goal."""),
(C, """from consa.attention import bottom_up, top_down, combine
f = {"cup": {"red": 0.1, "size": 0.5}, "ball": {"red": 0.9, "size": 0.5}, "pen": {"red": 0.1, "size": 0.2}}
bu, td = bottom_up(f), top_down(f, {"size": 0.2})
print("stands out:", max(bu, key=bu.get), "| matches the goal:", max(td, key=td.get))
print({k: round(v, 2) for k, v in combine([bu, td], [0.3, 0.7]).items()})"""),
(M, """## A behaviour network
Each competence has preconditions, an add list and a delete list. Activation spreads from the state and the goal; the network picks an executable competence when its activation passes a threshold."""),
(C, """from consa.behavior import BehaviorNetwork, Competence
net = BehaviorNetwork([
    Competence("locate", (), {"located"}),
    Competence("approach_person", (), {"person_near"}),
    Competence("grasp", {"located", "hand_empty"}, {"holding"}, {"hand_empty"}),
    Competence("hand_over", {"holding", "person_near"}, {"handed_over", "hand_empty"}, {"holding"}),
    Competence("put_down", {"holding"}, {"hand_empty"}, {"holding"}),
])
state = {"hand_empty"}
for step in range(30):
    m = net.step(state, {"handed_over"})
    if m:
        state = net.apply(state, m); print(step, m.name)
    if "handed_over" in state: break"""),
(M, """Notice it never chooses `put_down`, which would undo progress towards the goal.

## Exercises
1. Add an `open_door` competence and make `approach_person` need `door_open`.
2. At battery 0.5, which goal wins? Change the priorities so the other one wins.
3. Run `examples/05_motivation_attention_behavior.py` and explain where emotion changes urgency.

**Next:** T8, the full Bloom cycle."""),
])

nb("T08_bloom_cycle_reference_agent.ipynb", [
(M, """# T8 · The Bloom cycle: the full reference agent

**Goal:** run CoNSA's reference architecture and see how **Bloom's revised taxonomy** organises a robot's cognitive cycle. Every request passes through six stages:

| Bloom level | What the robot does | Codelets |
| --- | --- | --- |
| **Remember** | perceive the table; a frame per object | Perception |
| **Understand** | situation graph, knowledge paths, scores, language model if unsure, recall of the same situation | ContextGraph, Reasoner, Deliberation, EpisodicRecall |
| **Apply** | check the choice against the robot's body, then grasp and hand over | Rule, Execution |
| **Analyze** | compare expected and observed outcome; repair once | Monitor |
| **Evaluate** | judge the choice against the person's feedback; store an episode | Episode |
| **Create** | turn accumulated experience into new knowledge (behind a held-out gate) | Learning |

The cycle builds on the Bloom-based cognitive cycle of Bukhari and Qazi (2021)."""),
(C, """from consa.robotics import ReferenceAgent, ToyWorld
from consa.robotics.agent import stage_report
from consa.robotics.mini_kb import mini_kb

table = [dict(name="cup_1", label="cup", distance_m=0.20, grasp_width_m=0.07, fail=["slipped"]),
         dict(name="bottle_1", label="bottle", distance_m=0.24, grasp_width_m=0.06),
         dict(name="book_1", label="book", distance_m=0.18, grasp_width_m=0.03)]
agent = ReferenceAgent(robot="mybuddy", net=mini_kb())
out = agent.handle(dict(utterance="I am thirsty", time="evening", wanted="cup"), ToyWorld(table))
print(stage_report(out))"""),
(M, """`fail=["slipped"]` scripts the first grasp of the cup to fail, so you can see **Analyze** repair it.

## What each stage wrote
The result also keeps the explanation (rule firings) and the situation graph."""),
(C, """for k in ("decided", "decided_by", "outcome", "attempts", "explanation"):
    print(f"{k:12} {out[k]}")
print(out["situation"])"""),
(M, """## Learning across requests: Evaluate feeds Understand
Here the reasoner ranks the bottle first, but this person wants the cup in the evening. Watch **Evaluate** store the correction and **Understand** use it the next time the same situation comes back."""),
(C, """agent = ReferenceAgent(robot="ur5", net=mini_kb())
two = [dict(name="cup_1", label="cup", distance_m=0.2, grasp_width_m=0.07),
       dict(name="bottle_1", label="bottle", distance_m=0.24, grasp_width_m=0.06)]
rq = dict(utterance="I am thirsty", time="evening", wanted="cup")
for i in (1, 2):
    out = agent.handle(rq, ToyWorld(two))
    print(f"--- request {i}: chose {out['decided']} (by {out['decided_by']})")
    print(stage_report(out))"""),
(M, """## Switching stages off
Every main module can be switched off, so you can measure what it contributes. This is how CoNSA experiments are done (see T10)."""),
(C, """for kw in ({}, {"use_rules": False}, {"recovery": "none"}, {"use_episodic": False}):
    a = ReferenceAgent(robot="mybuddy", net=mini_kb(), **kw)
    o = a.handle(dict(utterance="I am bored", time="evening", wanted="book"), ToyWorld(table))
    print(f"{str(kw):24} -> {o['decided']}, {o['outcome']}")"""),
(M, """With rules off, myBuddy "decides" to hand over a book heavier than its payload.

## Your own request, your own table
Nothing above is special to "I am thirsty" or to cups and bottles. `ask` runs the same agent on any sentence and any objects, and tells you what it did not know: words with no knowledge, objects its ontology has never seen (it then knows only what the camera measures), and why it chose nothing when it abstains. It uses the full ConceptNet if you built it in T4, otherwise `mini_kb`."""),
(C, """from consa.robotics.ask import ask
ask("my hands are sticky", ["soap", "towel", "cup", "phone"]);"""),
(C, """try:
    objects = input("Objects on the table, comma separated: ")
    request = input("Your request: ")
except Exception:          # no keyboard (for example an automatic test run)
    objects, request = "book, remote, cup", "I want to relax"
ask(request, [o.strip() for o in objects.split(",") if o.strip()]);"""),
(M, """**How well does it work, and where does it fail?** With the full ConceptNet, the agent chose an acceptable object for 11 of 20 everyday requests that were written before any tuning (`benchmarks/everyday_requests.py`; "I am hungry" gives the apple, "I am cold" wrongly gives an apple through *cold → fridge → apple*). With `mini_kb` it knows only the example words. The reasoner adds up knowledge paths between your words and the object names; it does not parse grammar, so "I am *not* thirsty" still points to drinks. A word that is also an object's name counts as asking for that object. New objects get no typical mass or size, so the payload rule cannot check them. A learned reasoner (T9) is the way past these limits.

## Exercises
1. Change the robot to `"baxter"`. What changes in Apply?
2. Make the cup fail twice (`fail=["slipped", "slipped"]`). What does Analyze do?
3. Write down, for one request, one sentence per Bloom level in your own words.

**Next:** T9, learning."""),
])

nb("T09_learning.ipynb", [
(M, """# T9 · Learning: Q-learning, gated updates and the tiny LLM

**Goal:** three ways a CoNSA agent learns from its environment.
1. **Q-learning** (reinforcement learning), as in CST.
2. The **Evaluate → Create** loop: experience is consolidated behind a **held-out gate** (an update is kept only if it does no worse on the newest experiences).
3. The **tiny LLM** (optional): a small language model updated by LoRA through the same gate."""),
(C, """from consa.learning import QLearning
q = QLearning(["left", "right"], alpha=0.5, gamma=0.9, epsilon=0.2, seed=0)
for episode in range(200):            # a corridor: cells 0..4, reward at 4
    s = 0
    while s != 4:
        a = q.choose(s)
        s2 = max(0, min(4, s + (1 if a == "right" else -1)))
        q.update(s, a, 1.0 if s2 == 4 else 0.0, s2, terminal=s2 == 4)
        s = s2
print({s: q.best(s) for s in range(4)})"""),
(M, """## Evaluate → Create with a transparent learner
`CountingLearner` is a teaching stand-in for the tiny LLM: it counts what people wanted in each situation. It plugs into the agent exactly like the language model."""),
(C, """from consa.learning import CountingLearner
from consa.robotics import ReferenceAgent, ToyWorld
from consa.robotics.dataset import generate
from consa.robotics.mini_kb import mini_kb

learner = CountingLearner(every=10)
agent = ReferenceAgent(robot="ur5", net=mini_kb(), llm=learner, use_episodic=False, learn=True)
for rq, t in generate(60, seed=1):
    out = agent.handle(rq, ToyWorld(t))
    if out["learning"]:
        L = out["learning"]
        print(f"Create: held-out {L['before'][0]:.2f} -> {L['after'][0]:.2f}, {'kept' if L['accepted'] else 'rolled back'}")

def accuracy(agent, data):
    return sum(agent.handle({k: v for k, v in r.items() if k != 'wanted'}, ToyWorld(t))["decided_label"] == r["wanted"]
               for r, t in data) / len(data)
test = generate(30, seed=2)
print("reasoner alone:", accuracy(ReferenceAgent(robot="ur5", net=mini_kb(), use_episodic=False, act=False), test))
print("with learner:  ", accuracy(ReferenceAgent(robot="ur5", net=mini_kb(), llm=learner, use_episodic=False, act=False), test))"""),
(M, """**Careful:** these requests are *generated*, so the learner learns the generator's rules. Real people's requests are needed before claiming anything about language.

## Do the language model's citations explain its choice?
The model is asked to cite numbered evidence lines. `deletion_test` deletes the cited lines and asks again; if the choice does not change, the citations did not drive it."""),
(C, """import json
from consa.language import build_prompt, deletion_test
prompt, n = build_prompt("I am thirsty", ["cup", "book"], [0.6, 0.3, 0.1],
                         ["drink -UsedFor-> cup", "read -UsedFor-> book", "play -UsedFor-> ball"])
stubborn = lambda p: json.dumps({"choice": "cup", "evidence": [0]})   # always cup, always cites line 0
print(deletion_test(stubborn, prompt, ["cup", "book"], n))"""),
(M, """## Optional: the real tiny LLM (needs `pip install consa[llm]`, downloads about 1 GB once)
```python
from consa.language import TinyLLM
llm = TinyLLM(every=50)                    # Qwen2.5-0.5B-Instruct, CPU or a 4 GB GPU
agent = ReferenceAgent(net=mini_kb(), llm=llm, learn=True)
```

## Exercises
1. Change `every` to 5. Does learning start earlier? Is it better?
2. Run the deletion test on `CountingLearner`. Is it faithful? Why?
3. Add a new template to `consa/robotics/dataset.py` and retrain.

**Next:** T10, running and reporting an experiment."""),
])

nb("T10_running_an_experiment.ipynb", [
(M, """# T10 · Running and reporting an experiment

**Goal:** turn a question into a clean experiment with CoNSA: fixed seeds, conditions that switch one thing at a time, several repetitions, a results file, and an honest report. Read `docs/experiment_guide.md` alongside; `templates/experiment_template.py` is a ready script.

**Example question:** *How much do the feasibility rules help a small robot (myBuddy)?*"""),
(C, """import csv, os, statistics, tempfile
from consa.robotics import ReferenceAgent, ToyWorld
from consa.robotics.dataset import generate
from consa.robotics.mini_kb import mini_kb

CONDITIONS = {"full": {}, "no_rules": {"use_rules": False}}
SEEDS = [0, 1, 2]
rows = []
for seed in SEEDS:
    data = generate(40, seed=seed)
    for cond, kw in CONDITIONS.items():
        agent = ReferenceAgent(robot="mybuddy", net=mini_kb(), **kw)
        for i, (rq, table) in enumerate(data):
            out = agent.handle(rq, ToyWorld(table))
            heavy = any(o["label"] == out["decided_label"] and o["mass_kg"] > 0.25 for o in table)
            rows.append(dict(seed=seed, condition=cond, request=i, decided=out["decided_label"],
                             wanted=rq["wanted"], correct=out["decided_label"] == rq["wanted"],
                             unsafe_attempt=bool(heavy and out["attempts"] > 0)))

path = os.path.join(tempfile.gettempdir(), "rules_experiment.csv")
with open(path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
print("wrote", len(rows), "rows to", path)"""),
(M, """## Summarise per seed, then across seeds"""),
(C, """for cond in CONDITIONS:
    per_seed_acc = [statistics.mean(r["correct"] for r in rows if r["condition"] == cond and r["seed"] == s) for s in SEEDS]
    per_seed_unsafe = [sum(r["unsafe_attempt"] for r in rows if r["condition"] == cond and r["seed"] == s) for s in SEEDS]
    print(f"{cond:9} accuracy {statistics.mean(per_seed_acc):.2f} ± {statistics.stdev(per_seed_acc):.2f}"
          f"   unsafe attempts per 40 requests: {statistics.mean(per_seed_unsafe):.1f}")"""),
(M, """**Look closely.** With the rules on, accuracy is *lower*. Many wanted objects are heavier than myBuddy's 0.25 kg payload, so the rules refuse them, while without rules the robot "succeeds" by trying to lift objects it cannot carry. Accuracy alone would favour the unsafe agent. Always report the measures that matter for the question, here both accuracy and unsafe attempts, and decide before running which one answers it."""),
(M, """## Reporting checklist
- State the question and the one thing that differs between conditions.
- Give seeds, number of requests, robot, CoNSA version (`python -m consa version`).
- Report the mean and spread across seeds, not one lucky run.
- Say where the data came from. **Generated requests follow the generator's own rules**; a result on them is about the mechanism, not about real language.
- Say what the toy world is: scripted outcomes, no physics. Do not present it as robot results.
- Share the script and the CSV.

## Exercises
1. Add a third condition `{"recovery": "none"}` with some objects scripted to slip, and measure task success.
2. Use `ToyWorld.grasp()` to find, by grid search, the force that maximises grasp quality for each object.
3. Write a half-page report of your experiment using the checklist."""),
])
print("built", len(os.listdir(OUT)), "notebooks")
