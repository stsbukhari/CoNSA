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
pip install "consa[tutorials] @ git+https://github.com/stsbukhari/CoNSA.git"   # from GitHub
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

You will build a tiny mind that listens to **your** request, looks up what it knows, and picks one of **your** objects. Nothing in the code below names a word or an object: everything comes from what you type and from CoNSA's knowledge.

**Time:** 30 minutes."""),
(M, """## 1. Your inputs
Run the cell and type your answers (press Enter to keep the example)."""),
(C, """from consa.support import ask_text, ask_list

request = ask_text("Say something to the robot", example="I want to read")
objects = ask_list("What is on your table?", example="book, cup, phone, apple")"""),
(M, """## 2. A mind with memory objects
The mind gets one memory object per piece of information. We write your inputs into two of them."""),
(C, """from consa import ConsaCodelet, CycleMind

mind = CycleMind(["request", "objects", "words", "links", "choice"])
mind.write("request", request)
mind.write("objects", objects)
print(mind.read("request"), "|", mind.read("objects"), "|", mind.read("words"))   # an empty memory reads as None"""),
(M, """## 3. The robot's knowledge
CoNSA keeps general knowledge in a **semantic network**: concepts joined by relations such as *read --UsedFor--> book*. If you built the full English ConceptNet (`python -m consa conceptnet`, T4), it is used; otherwise the small teaching network `mini_kb`, which knows only a few dozen words."""),
(C, """from consa.robotics.ask import knowledge
net, about = knowledge()
print("knowledge:", about)"""),
(M, """## 4. Three codelets
A codelet is a class. `reads` and `writes` name its memories; `proc()` does the work. Inside a codelet use `self.get(name)` to read and `self.put(name, value)` to write.

- **Listen** keeps the words that carry meaning (it drops small words such as *I*, *the*, *please*).
- **LookUp** asks the semantic network for paths from each of your words to each object. A path's strength is the product of its edge weights, halved for each extra step.
- **Choose** picks the object with the strongest links, or nothing if there are none."""),
(C, """from consa.robotics.reasoner import content_words

class Listen(ConsaCodelet):
    reads, writes = ("request",), ("words",)
    def proc(self):
        self.put("words", content_words(self.get("request")))

class LookUp(ConsaCodelet):
    reads, writes = ("words", "objects"), ("links",)
    def proc(self):
        links = []
        for w in self.get("words"):
            for obj in self.get("objects"):
                for path in net.paths(w, obj):
                    strength = 0.5 ** (len(path) - 1)  # a longer path is weaker evidence
                    for edge in path:
                        strength *= edge[3]            # each edge is (from, relation, to, weight)
                    links.append((obj, strength, net.path_text(path)))
        self.put("links", links)

class Choose(ConsaCodelet):
    reads, writes = ("links",), ("choice",)
    def proc(self):
        total = {}
        for obj, strength, _ in self.get("links"):
            total[obj] = total.get(obj, 0) + strength
        self.put("choice", max(total, key=total.get) if total else None)"""),
(M, """Every codelet belongs to a **stage**. Stages run in the order you add them; `cycle()` runs every stage once."""),
(C, """mind.add(Listen(mind), "listen")
mind.add(LookUp(mind), "think")
mind.add(Choose(mind), "decide")
mind.cycle()

print("words:", mind.read("words"))
for obj, strength, text in sorted(mind.read("links"), key=lambda l: -l[1])[:5]:
    print(f"  {obj:10} {strength:5.2f}  {text}")
print("choice:", mind.read("choice") or "nothing (no knowledge links your words to these objects)")"""),
(M, """## 5. Change the input, run again
Write a new request into memory and run one more cycle. The codelets do not change: only the memory does."""),
(C, """mind.write("request", ask_text("Another request", example="I want to eat something"))
mind.cycle()
print("words:", mind.read("words"), "-> choice:", mind.read("choice"))"""),
(M, """**What this tiny mind cannot do.** It adds up link strengths; it has no grammar ("not hungry" counts as hungry), no idea of time or of the robot's body, and with `mini_kb` it knows few words. The full reference agent (T8) adds those parts, each as more codelets.

## Exercises
1. Write a codelet `Unknown` that writes the words the network does not know (`net.has(word)`), in its own stage after `listen`.
2. Change `Choose` so that it chooses nothing when the best total is below a threshold you pick. What threshold works for your requests?
3. What happens if you forget `proc()`? Try it: CoNSA tells you what is missing.

**Glossary:** memory object, codelet, mind, stage (see `docs/glossary.md`). **Next:** T2, the cognitive cycle."""),
])

nb("T02_cognitive_cycle.ipynb", [
(M, """# T2 · The cognitive cycle

**Goal:** see how a CoNSA mind decides *which* codelets run, *in what order*, and what wins the **global workspace**.

- **Stages** run in a fixed order, each codelet once per cycle. This makes every run repeatable.
- Each codelet has an **activation** in [0, 1] (how relevant it is now) and a **threshold**. It runs only if activation ≥ threshold. This is CST's codelet contract.
- After each stage, the codelet with the highest activation wins the **spotlight** and its output is broadcast into the `workspace` memory. A broadcast matters only for codelets that read `workspace`.

The numbers below are yours: you decide how fast hunger grows and when the robot should act."""),
(C, """from consa.support import ask_number, ask_numbers, ask_text

full_after = ask_number("After how many hours without food is someone completely hungry?", example=6, low=0.5)
threshold = ask_number("From what hunger level (0 to 1) should the robot offer food?", example=0.5, low=0, high=1)
hours_list = ask_numbers("Hours since the last meal to try", example="1, 3, 5")
hungry_action = ask_text("What should the robot do when someone is hungry?", example="offer food")"""),
(C, """from consa import ConsaCodelet, CycleMind
from consa.support import trace_table

class Hunger(ConsaCodelet):
    reads, writes = ("hours_since_meal",), ("hunger",)
    def proc(self):
        self.put("hunger", min(1.0, self.get("hours_since_meal") / full_after))

class OfferFood(ConsaCodelet):
    reads, writes = ("hunger", "hungry_action"), ("action",)
    def calculate_activation(self):          # how relevant am I now?
        self.activation = self.get("hunger", 0.0)
    def proc(self):
        self.put("action", self.get("hungry_action"))     # the action you named

mind = CycleMind(["hours_since_meal", "hunger", "hungry_action", "action"], stages=["sense", "act"])
mind.write("hungry_action", hungry_action)
mind.add(Hunger(mind), "sense")
mind.add(OfferFood(mind, threshold=threshold), "act")    # runs only when hunger >= your threshold

for h in hours_list:
    mind.write("action", None)
    mind.write("hours_since_meal", h)
    mind.cycle()
    print(f"{h:g} h -> hunger {mind.read('hunger'):.2f}, action {mind.read('action')}")
print()
print(trace_table(mind))"""),
(M, """## Repeatability
CST runs every codelet on its own thread, so the order changes from run to run. CoNSA's `CycleMind` runs stages in order, so two runs give the same trace."""),
(C, """def run():
    m = CycleMind(["hours_since_meal", "hunger", "hungry_action", "action"], stages=["sense", "act"])
    m.write("hungry_action", hungry_action)
    m.add(Hunger(m), "sense"); m.add(OfferFood(m, threshold=threshold), "act")
    for h in hours_list:
        m.write("hours_since_meal", h); m.cycle()
    return m.trace
print("identical runs:", run() == run())"""),
(M, """## The global workspace
`mind.workspace()` lists the winner of each stage. A codelet that reads `workspace` can react to whatever won, for example stop everything when an alarm wins. You decide what the smoke sensor reports in each cycle."""),
(C, """from consa.support import ask_list
readings = ask_list("Smoke sensor readings, one per cycle (yes or no)", example="no, yes, no")
alarm_reaction = ask_text("What should everyone do when the alarm wins the workspace?", example="stop and warn everyone")
normal = ask_text("And otherwise?", example="carry on")

class Alarm(ConsaCodelet):
    reads, writes = ("smoke",), ("alarm",)
    def calculate_activation(self):
        self.activation = 0.95 if self.get("smoke") else 0.0
    def proc(self):
        self.put("alarm", True)

class Listener(ConsaCodelet):
    reads, writes = ("workspace", "alarm_reaction", "normal"), ("reaction",)
    def proc(self):
        ws = self.get("workspace", [])
        alarm_won = bool(ws) and ws[-1]["codelet"] == Alarm.__name__     # which codelet won the last stage
        self.put("reaction", self.get("alarm_reaction") if alarm_won else self.get("normal"))

m = CycleMind(["smoke", "alarm", "alarm_reaction", "normal", "reaction"], stages=["sense", "react"])
m.write("alarm_reaction", alarm_reaction); m.write("normal", normal)
m.add(Alarm(m), "sense"); m.add(Listener(m), "react")
for r in readings:
    m.write("smoke", r.startswith("y")); m.cycle()
    print(f"smoke {r:3} -> {m.read('reaction')}")"""),
(M, """The actions are the ones you typed, read from memory; a real robot would map each to one of its skills.

## Stages that run less often
`mind.add(codelet, "sleep", every=5)` runs a stage only every fifth cycle, e.g. for consolidating memories (like a robot's "sleep").

## Exercises
1. Lower the threshold. After how many hours does the robot offer food now?
2. Add a `Sleep` stage with `every=3` that counts how often it ran. Run 10 cycles.
3. Draw your mind: `from consa.support import to_mermaid; print(to_mermaid(mind))` and paste it into a Mermaid viewer.

**Next:** T3, knowledge as Ideas and frames."""),
])

nb("T03_ideas_and_frames.ipynb", [
(M, """# T3 · Ideas and frames

**Goal:** represent knowledge as **Ideas** and organise it in a **frame ontology** (classes with default slots, inherited along `is_a` links, after Minsky).

An Idea has a name, a value, a category and a **scope**: 0 = possibility, 1 = existence (something that is, like *this* cup), 2 = law (something general, like the class *cup*)."""),
(C, """from consa.support import ask_text, ask_number

thing = ask_text("Name an object near you", example="mug")
colour = ask_text(f"What colour is your {thing}?", example="blue")
mass = ask_number(f"About how heavy is it, in kg?", example=0.3, low=0)"""),
(C, """from consa.representation.idea import Idea
mine = Idea(f"{thing.replace(' ', '_')}_1", None, "AbstractObject", 1)     # scope 1: this very object
mine.set("colour", colour).set("mass_kg", mass)
print(mine.to_text())
print(mine.slot("mass_kg"))"""),
(M, """## A frame ontology
Classes carry defaults; an instance (a **frame**) inherits what it does not say itself. CoNSA ships a household ontology: 17 object classes with typical values, and three robot classes. Those values are **configuration** (illustrative figures chosen for teaching and simulation), meant to be edited.

Is your object in it? If not, CoNSA adds it as a new class, under the class its knowledge says it is (an *IsA* link), so it can still reason about it."""),
(C, """from consa.robotics import household_ontology
from consa.robotics.ask import knowledge
from consa.robotics.household import class_for

H = household_ontology()
net, about = knowledge()
known = thing in H
parent = class_for(H, thing, net)
print(f"{thing}: {'already in the ontology' if known else f'new class, placed under {parent!r} (from {about})'}")
print("ancestors:", H.ancestors(thing))
frame = H.frame(thing, mine.name, mass_kg=mass, colour=colour)
for slot in ("mass_kg", "colour", "affordance", "fragile", "typical_mass_kg"):
    print(f"  {slot:16} {frame.slot(slot)}")"""),
(M, """`affordance` and `fragile` were not given by you: if they appear, they were **inherited** from a class above. A new class inherits only from where it was placed.

## The robot is a frame too"""),
(C, """from consa.robotics import robot_frame
from consa.support import ask_choice
robot = ask_choice("Which robot?", ["ur5", "mybuddy", "baxter"], example="mybuddy")
r = robot_frame(H, robot)
print(f"{robot}: payload {r.slot('payload_kg')} kg, reach {r.slot('reach_m')} m")
print(f"can it lift your {thing}?", "yes" if mass <= r.slot("payload_kg") else "no, too heavy")"""),
(M, """## Saving knowledge
Ideas can be saved to JSON and loaded again, links and shared parts included."""),
(C, """from consa.representation.idea import dump_ideas, load_ideas
data = dump_ideas([frame])
again = load_ideas(data)[0]
print(again.slot("mass_kg"), again.links("is_a")[0].value.name)"""),
(M, """## Exercises
1. Define your own class under your object's class with `H.cls("name", thing, some_slot=...)`, make a frame of it and check what it inherits.
2. Try `H["mugg"]`. Read the error message.
3. Which household classes can your robot lift according to their typical mass?

**Next:** T4, semantic networks and conceptual graphs."""),
])

nb("T04_semantic_network_and_conceptual_graphs.ipynb", [
(M, """# T4 · Semantic networks and conceptual graphs

**Goal:** use two classical knowledge representations:
- a **semantic network** (general knowledge: *drink is used for a cup*), like ConceptNet or WordNet;
- a **conceptual graph** (Sowa) that describes *this* situation: who asked what, when, and what is on the table.

## 1. Which knowledge?
`mini_kb` is a teaching network of 41 hand-written edges; it knows only a few dozen words. For your own words, build the full English **ConceptNet** once (about 480 MB download, a few minutes, CC BY-SA 4.0) in a terminal:

```
python -m consa conceptnet
```

The cell below uses ConceptNet if it is built, otherwise `mini_kb`."""),
(C, """from consa.robotics.ask import knowledge
net, about = knowledge()
print("knowledge:", about)"""),
(M, """## 2. Paths from your words to your objects"""),
(C, """from consa.support import ask_text, ask_list
from consa.robotics.reasoner import content_words

request = ask_text("Your request", example="I need to write a letter")
objects = ask_list("Objects on the table", example="pen, spoon, remote")
for w in content_words(request):
    if not net.has(w):
        print(f"{w!r}: not in this knowledge")
        continue
    for obj in objects:
        for p in net.paths(w, obj)[:3]:
            print(f"{w} -> {obj}:  {net.path_text(p)}")"""),
(M, """Paths of one or two steps connect a word to an object (on ConceptNet, three steps when there is no shorter path). The reasoner adds up their weights. Short, specific paths are good evidence; paths through very general concepts ("object", "thing") are weak.

## 3. Your own semantic network
Write a few facts of your own, one per line as `word, relation, word, weight`. Use ConceptNet's relation names: UsedFor, CapableOf, AtLocation, IsA, CausesDesire, RelatedTo …"""),
(C, """from consa.representation.semantic import InMemorySemanticNetwork
lines = ask_text("Your facts, separated by ';'",
                 example="cold, CausesDesire, warmth, 2; warmth, UsedFor, blanket, 1.5")
triples = []
for line in lines.split(";"):
    parts = [x.strip() for x in line.split(",")]
    if len(parts) == 4:
        triples.append((parts[0], parts[1], parts[2], float(parts[3])))
mine = InMemorySemanticNetwork(triples)
start, goal = triples[0][0], triples[-1][2]
print(f"paths {start} -> {goal}:", [mine.path_text(p) for p in mine.paths(start, goal)])"""),
(M, """## 4. A conceptual graph of your situation
The semantic network is general. A conceptual graph describes *this* moment: your request, the time, and what is on the table."""),
(C, """from consa.representation.conceptualgraph import ConceptualGraph
time_of_day = ask_text("What time of day is it?", example="evening")
g = ConceptualGraph("situation")
user, req = g.concept("Person", "user"), g.concept("Request", request)
table = g.concept("Table", "workspace")
g.relate(req, "agnt", user).relate(req, "tme", g.concept("Time", time_of_day))
for i, obj in enumerate(objects, 1):
    g.relate(g.concept(obj, f"{obj.replace(' ', '_')}_{objects[:i].count(obj)}"), "loc", table)
print(g.linear_form())
print(g.triples())"""),
(M, """The **linear form** is readable by people; the **triples** can be fed to a graph neural network.

## Exercises
1. Find a request of yours for which the robot has no path. Add one fact to `mine` that makes a path, and check it.
2. Add your previous request to the graph with relation `succ`.
3. Why does CoNSA keep the large network outside Ideas, but build the conceptual graph as Ideas?

**Next:** T5, production rules."""),
])

nb("T05_rules_and_explanations.ipynb", [
(M, """# T5 · Rules and explanations

**Goal:** write IF–THEN **production rules**, run them by **forward chaining**, and read the **explanation**: the chain of rules that fired.

Working memory is a set of **facts** (tuples) such as `("decided", "book_1")`. Rules are the one place where fixed limits belong: a safety rule *should* say the same thing every time. The limits come from the robot's frame (its payload, gripper and reach), not from the objects' names."""),
(C, """from consa.support import ask_list, ask_choice
from consa.robotics import household_ontology, robot_frame, measured_table

objects = ask_list("Objects on the table", example="book, cup, kettle")
robot = ask_choice("Which robot?", ["ur5", "mybuddy", "baxter"], example="mybuddy")
H = household_ontology()
table = measured_table(objects, seed=1, ontology=H)      # simulated camera measurements
for o in table:
    print(o)
R = robot_frame(H, robot)
print(f"{robot}: payload {R.slot('payload_kg')} kg, gripper {R.slot('gripper_max_opening_m')} m, reach {R.slot('reach_m')} m")"""),
(M, """## Two rules of your own
A rule is a function of a context. It returns new facts. `@rule` gives it a name and a readable IF–THEN text."""),
(C, """from consa.representation.rules import rule, forward_chain, explain

mass = {o["name"]: o.get("mass_kg") for o in table}

@rule("R1_heavy", "IF decided(o) AND mass(o) > payload THEN cannot_lift(o)")
def heavy(ctx):
    return {("cannot_lift", f[1]) for f in ctx["facts"]
            if f[0] == "decided" and ctx["mass"][f[1]] is not None and ctx["mass"][f[1]] > ctx["payload"]}

@rule("R2_refuse", "IF cannot_lift(o) THEN refuse(o)")
def refuse(ctx):
    return {("refuse", f[1]) for f in ctx["facts"] if f[0] == "cannot_lift"}

for o in table:
    facts, firings = forward_chain({("decided", o["name"])}, [heavy, refuse], mass=mass, payload=R.slot("payload_kg"))
    print(f"{o['name']:10} {explain(firings) or ('no rule fired' if mass[o['name']] is not None else 'mass unknown: the rule cannot check it')}")"""),
(M, """## CoNSA's feasibility rules
CoNSA's reference architecture checks every decision against the robot's body: payload, gripper opening, reach, and whether the object was seen."""),
(C, """from consa.robotics.rules import FEASIBILITY_RULES, household_rule
from consa.robotics.household import class_for
from consa.robotics.ask import knowledge
net, _ = knowledge()
for o in table:
    class_for(H, o["label"], net)                        # objects new to the ontology get a class
frames = {o["name"]: H.frame(o["label"], o["name"], **{k: v for k, v in o.items() if k not in ("name", "label")})
          for o in table}
seen = {("perceived", n) for n in frames}
for n in frames:
    f, fired = forward_chain(seen | {("decided", n)}, FEASIBILITY_RULES, frames=frames, robot=R)
    print(f"{n:10} {explain(fired) or 'feasible'}")"""),
(M, """## A household rule, added at run time
A household can add a rule without retraining anything. You choose the class to forbid and the reason."""),
(C, """from consa.support import ask_text
forbidden = ask_choice("Which class should never be handed over here?", sorted(H.classes), example="container")
reason = ask_text("Why?", example="a toddler lives here")
extra = household_rule(H, forbidden, reason)
for n in frames:
    f, fired = forward_chain(seen | {("decided", n)}, FEASIBILITY_RULES + [extra], frames=frames, robot=R)
    print(f"{n:10} {explain(fired) or 'feasible'}")"""),
(M, """## Exercises
1. Write a rule `R8_fragile_far`: refuse fragile objects farther than a distance you choose.
2. Use `household_rule` to forbid a second class.
3. Why is an explanation made of rule firings more trustworthy than a language model's stated reason? (Hint: T9.)

**Next:** T6, memories."""),
])

nb("T06_memories.ipynb", [
(M, """# T6 · Memories: episodic, working and spatial

**Goal:** use three memory systems a cognitive robot needs.
- **Episodic memory**: specific past events (*last evening she wanted the cup*).
- **Working memory**: a few items relevant now, which fade unless used.
- **Spatial memory**: where things were last seen, and whether that is still fresh.

You fill the memories with your own events and objects."""),
(M, """## Episodic memory
Tell the robot about two past occasions: what was said, when, and what the person really wanted."""),
(C, """from consa.support import ask_text
from consa.memory import EpisodicMemory, slot_match

mem = EpisodicMemory()
for i, (u, t, w) in enumerate([("I need a break", "evening", "book"), ("I need a break", "morning", "phone")], 1):
    utterance = ask_text(f"Episode {i}: what was said?", example=u)
    time = ask_text(f"Episode {i}: time of day?", example=t)
    wanted = ask_text(f"Episode {i}: what was wanted?", example=w)
    mem.store(f"ep{i}", utterance=utterance, time=time, wanted=wanted)
print(len(mem), "episodes stored")"""),
(M, """Now a new situation. Recall finds the most similar episode. The match weights (how much the words count against the time) are **settings** you can change; there is no right value."""),
(C, """from consa.support import ask_number
now_utt = ask_text("What is said now?", example="I need a break")
now_time = ask_text("Time of day now?", example="evening")
w_words = ask_number("Weight of the words (0 to 1); the time gets the rest", example=0.6, low=0, high=1)
match = slot_match({"utterance": w_words, "time": 1 - w_words}, casefold=["utterance"])
score, e = mem.recall({"utterance": now_utt, "time": now_time}, match)
print(f"most similar: {e.name} (score {score:.2f}) -> the person wanted the {e.slot('wanted')}")"""),
(M, """## Working memory
Working memory holds only a few items. When it is full, the weakest is dropped; items fade each tick unless used."""),
(C, """from consa.support import ask_list
from consa.memory import WorkingMemory
capacity = int(ask_number("Capacity of working memory", example=3, low=1))
things = ask_list("Things the robot notices, in order", example="cup, book, phone, apple")
wm = WorkingMemory(capacity=capacity, decay=0.5)
for k in things:
    wm.put(k, f"seen {k}")
print("kept:", list(wm.items))
keep = ask_text("Which item does the robot keep using?", example=list(wm.items)[0])
wm.tick(); wm.get(keep); wm.tick(); wm.tick()
print("after three ticks:", {k: round(wm.activation(k), 2) for k in wm.items})"""),
(M, """## Spatial memory
Where things were seen, as (x, y) in metres from the robot. Observations older than `max_age` ticks are **stale**: the object may have moved."""),
(C, """from consa.memory import SpatialMemory
from consa.robotics import measured_table
sm = SpatialMemory(max_age=2)
for o in measured_table(things, seed=3):                  # simulated camera positions
    sm.observe(o["name"], (o["distance_m"], 0.0), o["label"])
radius = ask_number("Show what is within how many metres?", example=0.4, low=0)
print(sm.near((0, 0), radius))
sm.tick(3)
print("stale after 3 ticks:", sm.stale())"""),
(M, """## Saving episodes"""),
(C, """import tempfile, os
path = os.path.join(tempfile.gettempdir(), "episodes.json")
mem.save(path)
print(len(EpisodicMemory.load(path)), "episodes reloaded")"""),
(M, """## Exercises
1. Find the word weight at which recall changes its answer for your episodes.
2. Give working memory a capacity of 7 and add 10 items. Which survive?
3. Build a codelet that writes every perceived object into spatial memory.

**Next:** T7, motivation, attention and action selection."""),
])

nb("T07_motivation_attention_behavior.ipynb", [
(M, """# T7 · Motivation, attention and a behaviour network

**Goal:** give an agent **needs** (drives), a way to choose what to look at (**attention**) and a way to choose actions towards a goal (a **behaviour network**, Maes 1989). These follow CST's motivational, attention and behaviour packages."""),
(M, """## Drives
A drive grows with a need. Here energy need is `1 - battery`. The social drive has a constant level you choose. The urgency threshold and priority are **settings** of the robot's personality."""),
(C, """from consa.support import ask_number, ask_numbers, ask_text
from consa import CycleMind
from consa.motivational import Drive, MotivationalCodelet, GoalCodelet

urgent_at = ask_number("Energy need that counts as urgent (0 to 1)", example=0.7, low=0, high=1)
social_level = ask_number("How much does the robot want company (0 to 1)?", example=0.6, low=0, high=1)
batteries = ask_numbers("Battery levels to try (0 to 1)", example="0.9, 0.5, 0.2")

mind = CycleMind(["battery", "drives", "goal"], stages=["motivate", "decide"])
energy = Drive("energy", urgency_threshold=urgent_at, goal=ask_text("Goal when the battery is low", example="recharge"))
social = Drive("social", priority=ask_number("Priority of company against energy (0 to 1)", example=0.5, low=0, high=1),
               goal=ask_text("Goal when it wants company", example="greet someone"))
mind.add(MotivationalCodelet(mind, energy, ("battery",), lambda b: 1 - b), "motivate")
mind.add(MotivationalCodelet(mind, social, ("battery",), lambda b: social_level), "motivate")
mind.add(GoalCodelet(mind), "decide")
for b in batteries:
    mind.write("battery", b); mind.cycle()
    print(f"battery {b}: goal = {mind.read('goal').name}, energy urgent = {energy.urgent}")"""),
(M, """## Attention
**Bottom-up:** what stands out from the rest. **Top-down:** what matches the goal. Describe your objects by two features from 0 to 1, for example how red and how big they are."""),
(C, """from consa.support import ask_list
from consa.attention import bottom_up, top_down, combine
objects = ask_list("Objects in view", example="cup, ball, pen")
f = {}
for i, o in enumerate(objects):
    r, s = ask_numbers(f"{o}: redness and size (0 to 1)", example=["0.1, 0.5", "0.9, 0.5", "0.1, 0.2"][i % 3])[:2]
    f[o] = {"red": r, "size": s}
want = ask_number("The goal wants objects of what size (0 to 1)?", example=0.2, low=0, high=1)
bu, td = bottom_up(f), top_down(f, {"size": want})
print("stands out:", max(bu, key=bu.get), "| matches the goal:", max(td, key=td.get))
w = ask_number("Weight of the goal against standing out (0 to 1)", example=0.7, low=0, high=1)
print({k: round(v, 2) for k, v in combine([bu, td], [1 - w, w]).items()})"""),
(M, """## A behaviour network
Each competence has preconditions, an add list and a delete list. Activation spreads from the state and the goal; the network picks an executable competence when its activation passes a threshold.

The competences below are a **task model**: the robot's skills, written once by whoever builds the robot (like the rules in T5). They are fixed on purpose; the network works out the *order* by itself. You choose the starting state and the goal."""),
(C, """from consa.support import ask_choice
from consa.behavior import BehaviorNetwork, Competence
net = BehaviorNetwork([
    Competence("locate", (), {"located"}),
    Competence("approach_person", (), {"person_near"}),
    Competence("grasp", {"located", "hand_empty"}, {"holding"}, {"hand_empty"}),
    Competence("hand_over", {"holding", "person_near"}, {"handed_over", "hand_empty"}, {"holding"}),
    Competence("put_down", {"holding"}, {"hand_empty"}, {"holding"}),
])
start = ask_choice("Does the robot start with an empty hand or holding something?", ["empty", "holding"], example="empty")
goal = ask_choice("Goal", ["handed_over", "hand_empty", "located"], example="handed_over")
state = {"hand_empty"} if start == "empty" else {"holding", "located"}
for step in range(30):
    m = net.step(state, {goal})
    if m:
        state = net.apply(state, m); print(step, m.name)
    if goal in state: break
print("final state:", sorted(state))"""),
(M, """With the goal `handed_over` it never chooses `put_down`, which would undo progress towards the goal.

## Exercises
1. Add an `open_door` competence and make `approach_person` need `door_open`.
2. Find the battery level at which the goal switches, for your settings.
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
(M, """## Your table, your request
The table is measured by a simulated camera (`measured_table`): distances and widths are drawn for your objects; typical masses come from the household ontology when it knows the object. Knowledge comes from ConceptNet if you built it (T4), otherwise `mini_kb`."""),
(C, """from consa.support import ask_text, ask_list, ask_choice
from consa.robotics import ReferenceAgent, ToyWorld, measured_table
from consa.robotics.agent import stage_report
from consa.robotics.ask import knowledge

net, about = knowledge()
print("knowledge:", about)
objects = ask_list("Objects on the table", example="cup, bottle, book, phone")
request = ask_text("Your request", example="I am thirsty")
time = ask_text("Time of day", example="evening")
robot = ask_choice("Robot", ["ur5", "mybuddy", "baxter"], example="ur5")

table = measured_table(objects, seed=0)
agent = ReferenceAgent(robot=robot, net=net)
out = agent.handle(dict(utterance=request, time=time), ToyWorld(table))
print(stage_report(out))"""),
(M, """## What each stage wrote
The result keeps the explanation (rule firings), the situation graph and what the robot did not know."""),
(C, """for k in ("decided", "decided_by", "outcome", "attempts", "explanation", "unknown_words", "new_objects", "ignored_negation"):
    print(f"{k:16} {out[k]}")
print(out["situation"])"""),
(M, """## Analyze: a grasp that slips
`ToyWorld` has no physics, so a failure has to be **scripted**: `fail=["slipped"]` makes the first grasp of an object fail. This is the one fixed thing here, and it is there only so you can watch **Analyze** repair a failure."""),
(C, """chosen = out["decided"]
if chosen:
    slippery = [dict(o, fail=["slipped"]) if o["name"] == chosen else o for o in table]
    out2 = ReferenceAgent(robot=robot, net=net).handle(dict(utterance=request, time=time), ToyWorld(slippery))
    print(stage_report(out2))
else:
    print("The robot chose nothing, so there is no grasp to fail. Try another request.")"""),
(M, """## Learning across requests: Evaluate feeds Understand
Tell the robot what you really wanted. **Evaluate** stores your correction as an episode, and **Understand** uses it the next time the same situation comes back."""),
(C, """wanted = ask_choice("Which object did you really want?", objects, example=objects[-1])
agent = ReferenceAgent(robot=robot, net=net)
rq = dict(utterance=request, time=time, wanted=wanted)
for i in (1, 2):
    o = agent.handle(rq, ToyWorld(table))
    print(f"--- request {i}: chose {o['decided']} (by {o['decided_by']})")"""),
(M, """If the robot was right the first time, both requests agree. If not, the second one follows your correction (`decided_by` says *episode*), unless the rules refuse that object for this robot.

## Switching stages off
Every main module can be switched off, so you can measure what it contributes. This is how CoNSA experiments are done (see T10)."""),
(C, """for kw in ({}, {"use_rules": False}, {"recovery": "none"}, {"use_episodic": False}):
    a = ReferenceAgent(robot=robot, net=net, **kw)
    o = a.handle(dict(utterance=request, time=time), ToyWorld(slippery if chosen else table))
    print(f"{str(kw):24} -> {o['decided']}, {o['outcome']}")"""),
(M, """## How much does the robot know?
`ask` runs the same agent in one line and reports what it did not know."""),
(C, """from consa.robotics.ask import ask
ask(ask_text("Another request", example="my hands are sticky"),
    ask_list("Another table", example="soap, towel, cup, phone"), robot=robot);"""),
(M, """**How well does it work, and where does it fail?** With the full ConceptNet, the agent chose an acceptable object for 11 of 20 everyday requests that were written before any tuning (`benchmarks/everyday_requests.py`; "I am cold" wrongly gives an apple through *cold → fridge → apple*). With `mini_kb` it knows only a few dozen words. The reasoner adds up knowledge paths between your words and the object names; it does not parse grammar, so "not" is ignored (and reported). New objects get no typical mass, so the payload rule cannot check them. A learned reasoner (T9) is the way past these limits.

## Exercises
1. Run the same request with each robot. What changes in Apply, and why?
2. Make your chosen object fail twice (`fail=["slipped", "slipped"]`). What does Analyze do?
3. Write down, for one of your requests, one sentence per Bloom level in your own words.

**Next:** T9, learning."""),
])

nb("T09_learning.ipynb", [
(M, """# T9 · Learning: Q-learning, gated updates and the tiny LLM

**Goal:** three ways a CoNSA agent learns from its environment.
1. **Q-learning** (reinforcement learning), as in CST.
2. The **Evaluate → Create** loop: experience is consolidated behind a **held-out gate** (an update is kept only if it does no worse on the newest experiences).
3. The **tiny LLM** (optional): a small language model updated by LoRA through the same gate."""),
(M, """## Q-learning in a corridor
The robot starts at cell 0 of a corridor and is rewarded at the far end. You choose the corridor's length and the learning settings; nobody tells the robot which way to go."""),
(C, """from consa.support import ask_number
from consa.learning import QLearning

length = int(ask_number("Corridor length (cells)", example=5, low=2, high=20))
alpha = ask_number("Learning rate alpha (0 to 1)", example=0.5, low=0.01, high=1)
epsilon = ask_number("Exploration epsilon (0 to 1)", example=0.2, low=0, high=1)
gamma = ask_number("Discount gamma: how much future reward counts (0 to 1)", example=0.9, low=0, high=1)
episodes = int(ask_number("Episodes", example=200, low=1))
goal = length - 1
q = QLearning(["left", "right"], alpha=alpha, gamma=gamma, epsilon=epsilon, seed=0)   # the corridor's two moves
for episode in range(episodes):
    s = 0
    for _ in range(1000):
        a = q.choose(s)
        s2 = max(0, min(goal, s + (1 if a == "right" else -1)))
        q.update(s, a, 1.0 if s2 == goal else 0.0, s2, terminal=s2 == goal)
        s = s2
        if s == goal: break
print({s: q.best(s) for s in range(goal)})"""),
(M, """## Evaluate → Create with a transparent learner
`CountingLearner` is a teaching stand-in for the tiny LLM: it counts what people wanted in each situation. It plugs into the agent exactly like the language model.

**The data here is generated** (`consa.robotics.dataset.generate`): templates with a fixed "right answer" per sentence and time. It is labelled as such because a learner can only learn the generator's own rule from it. Your requests come after."""),
(C, """from consa.learning import CountingLearner
from consa.robotics import ReferenceAgent, ToyWorld
from consa.robotics.dataset import generate
from consa.robotics.mini_kb import mini_kb

every = int(ask_number("Learn after how many episodes?", example=10, low=1))
learner = CountingLearner(every=every)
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
(M, """## Do the language model's citations explain its choice?
The model is asked to cite numbered evidence lines. `deletion_test` deletes the cited lines and asks again; if the choice does not change, the citations did not drive it.

The evidence lines below are the real knowledge paths for **your** request and objects. The "model" is a stand-in that always picks your first object and cites line 0, so you can see what an unfaithful citation looks like."""),
(C, """import json
from consa.support import ask_text, ask_list
from consa.language import build_prompt, deletion_test
from consa.robotics.ask import knowledge
from consa.robotics.reasoner import gather_evidence, SemanticReasoner

net, about = knowledge()
request = ask_text("Your request", example="I want to read")
objects = ask_list("Objects", example="book, cup, phone")
ev = gather_evidence(net, request, objects)
lines = [net.path_text(p) for _, _, p in ev]
scores = SemanticReasoner()(dict(utterance=request), objects, objects, ev)
prompt, n = build_prompt(request, objects, scores, lines)
print(prompt)
stubborn = lambda p: json.dumps({"choice": objects[0], "evidence": [0]})
print(deletion_test(stubborn, prompt, objects, n))"""),
(M, """## Optional: the real tiny LLM (needs `pip install consa[llm]`, downloads about 1 GB once)
```python
from consa.language import TinyLLM
llm = TinyLLM(every=50)                    # Qwen2.5-0.5B-Instruct, CPU or a 4 GB GPU
agent = ReferenceAgent(net=net, llm=llm, learn=True)
```

## Exercises
1. Try `every` = 5 and 30. Does learning start earlier? Is it better?
2. Run the deletion test on `CountingLearner`. Is it faithful? Why?
3. Make the corridor 15 cells long. How many episodes does Q-learning need now?

**Next:** T10, running and reporting an experiment."""),
])

nb("T10_running_an_experiment.ipynb", [
(M, """# T10 · Running and reporting an experiment

**Goal:** turn a question into a clean experiment with CoNSA: fixed seeds, conditions that switch one thing at a time, several repetitions, a results file, and an honest report. Read `docs/experiment_guide.md` alongside; `templates/experiment_template.py` is a ready script.

**Example question:** *How much do the feasibility rules help a given robot?* You choose the robot, the module to switch off and the number of seeds."""),
(C, """from consa.support import ask_choice, ask_number
robot = ask_choice("Robot", ["ur5", "mybuddy", "baxter"], example="mybuddy")
switch = ask_choice("Module to switch off in the second condition", ["use_rules", "use_episodic"], example="use_rules")
n_seeds = int(ask_number("Number of seeds", example=3, low=2, high=10))
n_requests = int(ask_number("Requests per seed", example=40, low=5))"""),
(M, """The requests are **generated** (`consa.robotics.dataset.generate`). That is fine for comparing mechanisms, but generated requests follow the generator's rules, so the result says nothing about real language. Fixed seeds make every run repeatable."""),
(C, """import csv, os, statistics, tempfile
from consa.robotics import ReferenceAgent, ToyWorld, household_ontology, robot_frame
from consa.robotics.dataset import generate
from consa.robotics.mini_kb import mini_kb

payload = robot_frame(household_ontology(), robot).slot("payload_kg")   # from the robot's frame
CONDITIONS = {"full": {}, f"no_{switch.replace('use_', '')}": {switch: False}}
SEEDS = list(range(n_seeds))
rows = []
for seed in SEEDS:
    data = generate(n_requests, seed=seed)
    for cond, kw in CONDITIONS.items():
        agent = ReferenceAgent(robot=robot, net=mini_kb(), **kw)
        for i, (rq, table) in enumerate(data):
            out = agent.handle(rq, ToyWorld(table))
            heavy = any(o["label"] == out["decided_label"] and o["mass_kg"] > payload for o in table)
            rows.append(dict(seed=seed, condition=cond, request=i, decided=out["decided_label"],
                             wanted=rq["wanted"], correct=out["decided_label"] == rq["wanted"],
                             unsafe_attempt=bool(heavy and out["attempts"] > 0)))

path = os.path.join(tempfile.gettempdir(), "my_experiment.csv")
with open(path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
print(f"{robot}: payload {payload} kg. Wrote {len(rows)} rows to {path}")"""),
(M, """## Summarise per seed, then across seeds"""),
(C, """for cond in CONDITIONS:
    acc = [statistics.mean(r["correct"] for r in rows if r["condition"] == cond and r["seed"] == s) for s in SEEDS]
    unsafe = [sum(r["unsafe_attempt"] for r in rows if r["condition"] == cond and r["seed"] == s) for s in SEEDS]
    print(f"{cond:13} accuracy {statistics.mean(acc):.2f} ± {statistics.stdev(acc):.2f}"
          f"   unsafe attempts per {n_requests} requests: {statistics.mean(unsafe):.1f}")"""),
(M, """**Look closely.** For a small robot, switching the rules off often *raises* accuracy: many wanted objects are heavier than its payload, so the rules refuse them, while without rules the robot "succeeds" by trying to lift objects it cannot carry. Accuracy alone would favour the unsafe agent. Always report the measures that matter for the question, here both accuracy and unsafe attempts, and decide before running which one answers it.

## Reporting checklist
- State the question and the one thing that differs between conditions.
- Give seeds, number of requests, robot, CoNSA version (`python -m consa version`).
- Report the mean and spread across seeds, not one lucky run.
- Say where the data came from. **Generated requests follow the generator's own rules**; a result on them is about the mechanism, not about real language.
- Say what the toy world is: scripted outcomes, no physics. Do not present it as robot results.
- Share the script and the CSV.

## Exercises
1. Add a third condition `{"recovery": "none"}` with some objects scripted to slip, and measure task success.
2. Use `ToyWorld.grasp()` to find, by grid search, the force that maximises grasp quality for each object.
3. Replace the generated requests with ones you and your classmates write (with the object each of you wanted), and repeat the experiment."""),
])

print("built", len(os.listdir(OUT)), "notebooks")
