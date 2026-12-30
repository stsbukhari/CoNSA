# CoNSA: Context-aware Neuro-Symbolic Architecture

![](https://img.shields.io/badge/python-3.10%2B-blue) ![](https://img.shields.io/badge/license-LGPL--3.0-green) ![](https://img.shields.io/badge/status-0.2.0%20(research%20preview)-orange)

CoNSA is a Python toolkit for building cognitive architectures, with a knowledge-representation
layer and a reference architecture for cognitive robots. It follows the design of the
[Cognitive Systems Toolkit (CST)](https://github.com/CST-Group/cst) from UNICAMP: cognitive
functions are small **codelets** that communicate only through **memory objects**, held by a
**mind**, with a **global workspace** that broadcasts the winning content (a broadcast only has an
effect on codelets that read the `workspace` memory). CoNSA runs on
[CST-Python](https://github.com/H-IAAC/CST-Python), the official Python port of CST, and adds
what a robot needs on top:

- a structured **Idea** representation (objects, classes, rules, episodes, situations) with
  frame-style inheritance, and CST's Category / Habit hooks;
- a **deterministic cognitive cycle** (`CycleMind`): codelets grouped into stages and run in a
  fixed order, with a trace of every activation, so experiments are repeatable;
- a **knowledge-representation layer** with five formalisms: semantic network (ConceptNet /
  WordNet, in memory or Neo4j), Sowa conceptual graphs, a frame ontology, production rules with
  forward chaining and explanations, and episodic memory, plus stored skills;
- **deliberation with a language model** (any local model, e.g. through Ollama) that is asked to
  cite numbered evidence lines; citations are checked for validity, and a deletion test checks
  whether they actually explain the choice (often they do not: see the note in
  [`docs/comparison.md`](docs/comparison.md)),
  and a **tiny LLM** (Qwen2.5-0.5B by default, fits a 4 GB GPU or a CPU) that **learns from the
  robot's own experience** through gated LoRA updates;
- a **reference architecture** for context-aware assistance whose cognitive cycle follows
  **Bloom's revised taxonomy** (Remember, Understand, Apply, Analyze, Evaluate, Create),
  building on the Bloom-based cognitive cycle of Bukhari and Qazi (2021);
- the parts of CST that CST-Python does not port yet, written for Python: **memory containers** with
  CST's seven policies, **drives, goals, appraisal, emotion and mood**, a **Maes behaviour network**,
  **attention by feature maps**, **Q-learning** and a read-only **REST view** of a running mind;
- **working memory** with capacity and decay, **spatial memory**, stages that run every k cycles
  (e.g. a **sleep / consolidation** stage), JSON **persistence** of knowledge graphs, and Mermaid /
  Graphviz **diagrams** of a mind.

![CoNSA's layers](docs/images/consa_layers.png)

The reference architecture, with its six Bloom stages, ten codelets and memory systems
([how information flows through it](docs/information_flow.md)):

![The reference architecture](docs/images/reference_architecture.png)

**Class demo:** [`demo/`](demo/README.md) runs the reference agent on simulated UR5, Baxter and
myBuddy 280 arms (MuJoCo), with a drawn person, two voices and a data-flow view on the diagram above.

See [`docs/comparison.md`](docs/comparison.md) for a feature-by-feature comparison with CST,
including a reproducibility benchmark and where CST remains stronger.

## Start here: new to CoNSA?

You need only Python 3.10+ on Windows, macOS or Linux. No database, GPU or robot.

1. Install (see [Installation](#installation); from a zip file works too). New to GitHub? Read
   [Using CoNSA from GitHub](docs/using_consa_from_github.md).
2. Check it: `python -m consa check`, then watch a whole robot mind: `python -m consa demo`.
3. Work through the tutorials in [`tutorials/`](tutorials), from one codelet to the full Bloom cycle with learning: Each tutorial asks you for your own request, objects and numbers (press Enter to keep the example).

| | Tutorial | You learn |
| --- | --- | --- |
| T0 | Install and check | install, `consa check`, the demo |
| T1 | First codelet | memory objects, codelets, a mind |
| T2 | The cognitive cycle | stages, activation and threshold, trace, global workspace |
| T3 | Ideas and frames | Ideas, scopes, frame ontology, inheritance, the household ontology |
| T4 | Semantic networks and conceptual graphs | knowledge paths, Sowa conceptual graphs |
| T5 | Rules and explanations | production rules, forward chaining, explanations, run-time rules |
| T6 | Memories | episodic, working and spatial memory |
| T7 | Motivation, attention, behaviour | drives and goals, attention maps, a Maes behaviour network |
| T8 | The Bloom cycle | the reference agent's six stages, by name, with what each did |
| T9 | Learning | Q-learning, gated Evaluate → Create learning, citation tests, the tiny LLM |
| T10 | Running an experiment | seeds, conditions, results CSV, honest reporting |
| T11 | Explore the cycle | what each Bloom stage wrote in one real request |

   Click through the six stages in the [Bloom-cycle guide](docs/bloom_cycle.md) (or open
   `docs/bloom_cycle.html` in a browser), then test yourself with the eight
   [graded exercises](exercises/README.md), which have a checker and model solutions.
   Try your own words and objects: `python -m consa ask`. For words beyond the examples, build the
   full English ConceptNet once with `python -m consa conceptnet` (CC BY-SA 4.0, made on your computer).
4. Watch the [class demo](demo/README.md), and see [how information flows](docs/information_flow.md) through one request.
   Lecture slides for a 14-week Computational Intelligence course built on CoNSA are in [`course/`](course/README.md).
5. Look words up in the [glossary](docs/glossary.md). To run your own study, follow the
   [experiment guide](docs/experiment_guide.md) and start from
   [`templates/experiment_template.py`](templates/experiment_template.py).

## Installation

Python 3.10 or newer.

```bash
pip install git+https://github.com/stsbukhari/CoNSA.git          # core (depends only on cst_python)
pip install "consa[neo4j] @ git+https://github.com/stsbukhari/CoNSA.git"   # + Neo4j backend
pip install "consa[llm] @ git+https://github.com/stsbukhari/CoNSA.git"     # + tiny LLM (torch, transformers, peft)
```

**From a zip file** (e.g. `CoNSA.zip` from your teacher, or *Code → Download ZIP* on GitHub):

```bash
pip install "CoNSA.zip[tutorials]"           # straight from the zip
# or unzip it, open a terminal in the folder that holds pyproject.toml, and run
pip install -e ".[tutorials]"
```

**On Windows**, run these in *Anaconda Prompt* or *Command Prompt*. If `pip` is not found, use
`py -m pip install ...`. The `[tutorials]` extra adds Jupyter for the notebooks. The repository is
public, so the `git+https` lines need no GitHub account; the zip works offline.

From a clone:

```bash
git clone https://github.com/stsbukhari/CoNSA.git
cd CoNSA
pip install -e ".[tests,tutorials]"
pytest -q                                 # also runs every tutorial notebook
```

## Quick start

A codelet in CoNSA is a CST codelet with named memories. Codelets never call each other: they
read and write memories. This tiny mind listens to your request, looks up what CoNSA knows, and
picks one of your objects. No word, object or answer is written in the code; they come from what
you type and from the knowledge network:

```python
from consa import ConsaCodelet, CycleMind
from consa.robotics.ask import knowledge
from consa.robotics.reasoner import content_words

net, about = knowledge()                     # full ConceptNet if built, otherwise the small mini_kb

class Listen(ConsaCodelet):                  # keeps the words that carry meaning
    reads, writes = ("request",), ("words",)
    def proc(self):
        self.put("words", content_words(self.get("request")))

class Choose(ConsaCodelet):                  # the object with the strongest knowledge paths
    reads, writes = ("words", "objects"), ("choice",)
    def proc(self):
        score = {o: sum(len(net.paths(w, o)) for w in self.get("words")) for o in self.get("objects")}
        best = max(score, key=score.get)
        self.put("choice", best if score[best] > 0 else None)

mind = CycleMind(["request", "objects", "words", "choice"], stages=["listen", "decide"])
mind.add(Listen(mind), "listen")
mind.add(Choose(mind), "decide")
mind.write("request", input("Your request: "))
mind.write("objects", [o.strip() for o in input("Objects on the table: ").split(",")])
mind.cycle()
print(about, "->", mind.read("words"), "->", mind.read("choice"))
```

The memory names (`request`, `objects`, ...) are fixed because they are how the codelets find each
other, like variable names. Tutorial T1 builds this mind step by step.

The reference architecture on your own request and objects (no simulator, no GPU):

```python
from consa.robotics import ReferenceAgent, ToyWorld, measured_table
from consa.robotics.agent import stage_report
from consa.robotics.ask import knowledge

objects = [o.strip() for o in input("Objects on the table: ").split(",")]
request = input("Your request: ")
net, about = knowledge()                     # full ConceptNet if built, otherwise the small mini_kb
agent = ReferenceAgent(robot="mybuddy", net=net)
out = agent.handle(dict(utterance=request), ToyWorld(measured_table(objects)))
print(out["decided"], out["explanation"])    # the choice, and the rules that refused other objects
print(stage_report(out))                     # what each Bloom stage did
```

Or in one line: `python -m consa ask`.

More in [`examples/`](examples):

| Example | Shows |
| --- | --- |
| `01_codelets_and_memories.py` | Memory objects, codelets, activation and threshold, the cycle, the workspace |
| `02_ideas_frames_rules.py` | Ideas, frame inheritance, production rules and their explanations, a rule added at run time |
| `03_conceptual_graph_and_episodes.py` | Sowa conceptual graphs, semantic-network paths, episodic recall |
| `04_reference_agent.py` | The full reference architecture: rules, repair, recall, LLM deliberation (`--ollama` for a real local model) |
| `05_motivation_attention_behavior.py` | Drives and goals, attention, a behaviour network, emotion and mood, a sleep stage every 5 cycles |
| `06_learning_through_the_bloom_stages.py` | A wrong choice corrected through the six stages (with a stage report), then a learner improving across 60 requests behind a held-out gate |

## Repository structure

The package layout mirrors CST's (`br.unicamp.cst.*`), so CST users find things where they expect them.

```
src/consa/
├── core/entities/          Codelet, MemoryObject, Mind (from cst_python); ConsaCodelet, CycleMind,
│                           MemoryContainer (CST's 7 policies)
├── consciousness/          SpotlightBroadcastController: global workspace, MAX policy
├── motivational/           Drives, goals, appraisal, emotion and mood (PAD)
├── behavior/               Maes behaviour network
├── attention/              Bottom-up and top-down feature maps, inhibition of return
├── representation/
│   ├── idea/               Idea, scopes, Category and Habit values, JSON persistence
│   ├── semantic/           Semantic network: in memory, CSR pickle, Neo4j
│   ├── conceptualgraph/    Sowa conceptual graphs
│   ├── ontology/           Frame ontology with inheritance
│   └── rules/              Production rules, forward chaining, explanations
├── memory/                 Episodic, procedural (skills), working and spatial memory
├── cycle/                  Bloom's revised taxonomy as a cognitive cycle
├── language/               LLM deliberation, citation validity and deletion tests, TinyLLM
├── learning/               Experience buffer, held-out gated updates, Q-learning
├── io/                     Read-only REST view of a running mind
├── robotics/               Reference architecture: codelets, ReferenceAgent, household ontology,
│                           feasibility and repair rules, ToyWorld, SemanticReasoner
└── support/                Trace and timing tables, Mermaid / Graphviz diagrams
examples/  tutorials/  course/  templates/  demo/  tests/  docs/  benchmarks/  tools/
```

| CST (Java) | CoNSA (Python) |
| --- | --- |
| `core.entities.Codelet`, `MemoryObject`, `Mind`, `CodeRack`, `RawMemory` | used from `cst_python`; `ConsaCodelet`, `CycleMind` in `consa.core.entities` |
| `core.entities.MemoryContainer` | `consa.core.entities.MemoryContainer` (not in cst_python 0.3.0) |
| `consciousness.SpotlightBroadcastController` | `consa.consciousness.SpotlightBroadcastController` |
| `representation.idea.Idea`, `Category`, `Habit` | `consa.representation.idea` |
| `memory.EpisodicMemory`, `WorkingStorage` | `consa.memory.EpisodicMemory`, `WorkingMemory` |
| `motivational.*` | `consa.motivational` |
| `behavior.bn` | `consa.behavior` |
| `attention.*` | `consa.attention` |
| `learning.QLearning` | `consa.learning.QLearning` |
| `io.rest.RESTServer` | `consa.io.serve` (read-only) |

See [`docs/cst_mapping.md`](docs/cst_mapping.md) for the details.

## Documentation

- [`docs/using_consa_from_github.md`](docs/using_consa_from_github.md): access, clone or zip, install, update, your own project
- [`docs/architecture.md`](docs/architecture.md): the core (memory objects, Ideas, codelets, cycle, workspace)
- [`docs/information_flow.md`](docs/information_flow.md): one request through the six Bloom stages, codelet by codelet
- [`demo/README.md`](demo/README.md): the class demo: requirements, installation, running, options, troubleshooting
- [`docs/knowledge_representation.md`](docs/knowledge_representation.md): the five formalisms and how they meet in Ideas
- [`docs/reference_architecture.md`](docs/reference_architecture.md): the ten codelets and the Bloom cycle
- [`docs/building_an_agent.md`](docs/building_an_agent.md): writing your own codelets and agents
- [`docs/cst_mapping.md`](docs/cst_mapping.md): CST to CoNSA, entity by entity
- [`docs/comparison.md`](docs/comparison.md): CoNSA against CST, with a benchmark
- [`docs/glossary.md`](docs/glossary.md): every term used in CoNSA, in plain words
- [`docs/experiment_guide.md`](docs/experiment_guide.md): planning, running and reporting an experiment

## Plugging in a robot, a reasoner or a language model

- **World**: anything with `objects()`, `perceive(name)` and `attempt(name, replan)`
  (`consa.robotics.world.World`). The CoNSA experiments use MuJoCo models of the UR5,
  myBuddy 280 and Baxter; `ToyWorld` is a scripted stand-in for teaching and tests.
- **Reasoner**: any callable `(request, candidates, labels, evidence) -> scores` with one score per
  candidate plus "none". `SemanticReasoner` is a transparent baseline; a graph neural network fits
  the same slot.
- **Language model**: any callable `prompt -> text`. Use `consa.language.openai_compatible()` for
  Ollama (`ollama pull qwen2.5:3b`) or `consa.language.TinyLLM()` for an in-process model that learns.
- **Semantic network**: `InMemorySemanticNetwork(triples)`, `CSRSemanticNetwork(path)` or
  `Neo4jSemanticNetwork(uri)` (password from the `NEO4J_PASSWORD` environment variable).

## Citing

If you use CoNSA, please cite it as given in [`CITATION.cff`](CITATION.cff) (GitHub's *Cite this repository* button).

## License

CoNSA is released under the GNU Lesser General Public License v3.0 or later
([`COPYING.LESSER`](COPYING.LESSER), [`COPYING`](COPYING)), the same licence as CST and
CST-Python. See [`NOTICE.md`](NOTICE.md) for third-party acknowledgements.
