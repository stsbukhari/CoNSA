# CoNSA compared with CST

This page lists what each toolkit offers, so claims about CoNSA can be checked. Every "yes" for
CoNSA points to code and a test in this repository. CST entries come from its public repository
(https://github.com/CST-Group/cst, version 1.6.x) and from CST-Python 0.3.0.

## Feature matrix

| Capability | CST (Java) | CST-Python 0.3.0 | CoNSA 0.2 | CoNSA evidence |
| --- | --- | --- | --- | --- |
| Codelets, memory objects, mind | yes | yes | yes, on CST-Python | `core/entities`, `tests/test_core.py` |
| Memory containers with selection policies | yes (7 policies) | no (`NotImplementedError`) | yes, CST's 7 policies | `core/entities/memory_container.py`, `test_container_policies` |
| Global workspace (spotlight broadcast) | yes | no | mechanism yes, pluggable policy; the reference agent does not read it, so not counted as an advantage | `consciousness/`, `test_workspace_max_policy`, `test_workspace_broadcast_reaches_a_reader` |
| Reproducible execution order | no: one thread per codelet | no: one thread per codelet | yes: staged synchronous cycle; threaded mode kept | `benchmarks/determinism_and_overhead.py`, `test_cycle_mind_runs_are_reproducible` |
| Stages that run every k cycles (e.g. sleep) | no | no | yes (`add(..., every=k)`) | `test_stage_every_k_cycles_and_run_until` |
| Structured knowledge unit (Idea) | yes | no | yes, with frame inheritance | `representation/idea`, `test_representation.py` |
| Lossless persistence of knowledge graphs | memory storage (Redis) | memory storage (Redis) | yes: JSON, shared nodes and cycles kept | `representation/idea/serialize.py`, `test_idea_graph_roundtrip...` |
| Semantic network (ConceptNet/WordNet) | no | no | yes: in memory, CSR, Neo4j | `representation/semantic` |
| Conceptual graphs (Sowa) | no | no | yes | `representation/conceptualgraph` |
| Frame ontology with inheritance | partly (Idea categories) | no | yes | `representation/ontology` |
| Production rules with explanations | no | no | yes, forward chaining + firing log | `representation/rules` |
| Episodic memory | yes | no | yes, with recall and save/load | `memory/episodic.py` |
| Working memory with capacity and decay | `WorkingStorage` (no decay) | no | yes | `memory/working.py`, `test_working_memory...` |
| Spatial memory | no | no | yes, with staleness | `memory/spatial.py`, `test_spatial_memory` |
| Procedural memory (skills) | no | no | yes, skills defined in code | `memory/procedural.py`, `test_procedural_memory` |
| Drives, goals | yes | no | yes | `motivational/drive.py`, `test_drives_goals_emotion_mood` |
| Appraisal, emotion, mood | yes | no | yes (PAD), feeds back into drive urgency | `motivational/emotion.py` |
| Behaviour network (Maes) | yes (threaded) | no | yes (synchronous, deterministic) | `behavior/`, `test_behavior_network_*` |
| Attention by feature maps | yes | no | yes: bottom-up, top-down, inhibition of return | `attention/`, `test_attention_*` |
| Q-learning | yes | no | yes, seeded | `learning/qlearning.py`, `test_qlearning_learns_a_corridor` |
| Language model in the loop | no | no | yes; asked to cite evidence lines, citation validity checked, deletion test for faithfulness included (see note below: citations are not an advantage) | `language/deliberation.py`, `test_deletion_test_*` |
| Small LLM that learns from experience, with a held-out gate | no | no | yes (LoRA, rollback); see measured results below | `language/tiny_llm.py`, `tests/test_tiny_llm.py` |
| Cognitive cycle after a learning taxonomy | no | no | yes: every request passes through all six levels of Bloom's revised taxonomy, each a stage of codelets (builds on the Bloom-based cognitive cycle of Bukhari and Qazi, 2021) | `cycle/bloom.py` |
| Feasibility check of actions against the robot's body | no | no | yes (rules over frames) | `robotics/rules.py` |
| Outcome monitoring and repair | no | no | yes (repair rule, one re-planned retry) | `test_monitor_repairs_once` |
| Read-only REST view of a running mind | yes (`RESTServer`, plus REST memories) | REST memory classes | yes, read-only | `io/rest.py`, `test_rest_view_and_diagrams` |
| Mind diagrams | MindViewer (separate GUI) | no | Mermaid / Graphviz export | `support/viz.py` |
| Gymnasium integration | no | yes | no | |
| Tests and CI | yes | yes | 72 tests (every tutorial notebook included), CI on Python 3.10 to 3.13 (Linux) and 3.12 (Windows) | `.github/workflows` |

## Measured: reproducibility and overhead

`python benchmarks/determinism_and_overhead.py` builds a pipeline of 6 codelets, each reading the
previous memory and writing the next, and runs it 10 times in each execution model.

| Measure (10 runs) | CycleMind (CoNSA) | threaded Mind (cst_python) |
| --- | --- | --- |
| Distinct codelet execution orders | 1 | 10 |
| Output consistent with input after one cycle | 1.000 | n/a |
| Output consistent with input 2 ms after a change | | 0.059 |
| Output consistent with input 20 ms after a change | | 1.000 |
| Mean time per codelet step | 1.3 us | (timer-driven, 1 ms period) |

Machine: x86_64 cloud container, Python 3.13 (22 Dec 2026). Reading: both models compute the same
result once given time. The threaded model's order of execution differs on every run, so a run cannot
be replayed codelet by codelet; CycleMind's order is identical across runs and its result is ready
after one pass. The threaded model's strength is concurrency: slow codelets (perception, a language
model) do not block the others. CoNSA keeps it (`mind.start()`), but every result in the CoNSA papers
uses the synchronous cycle.

## Measured in the CoNSA experiments: the language model

These numbers come from the CoNSA experiment code (separate from this toolkit), run on simulated
households, and are reported in the CoNSA architecture paper.

- **Learning from experience (experiment A7).** After learning from household feedback, the tiny LLM's
  held-out accuracy rose from 11 % to 98 % on phrasings it had seen and from 9 % to 73 % on unseen
  phrasings (three simulated households, one seed). The prompt contained the reasoner's scores, so
  this does not show what the language model adds on its own.
- **Cited evidence does not explain the choice (experiment A4).** Of 112 answers in which the trained
  tiny LLM cited evidence lines, deleting the cited lines changed the choice in only 2, and deleting
  as many random lines changed none. The citations were valid in form and 96 % of them supported the
  chosen object, but the choice did not depend on them. CoNSA's explanations of *refusals* are
  different: they are the rule firings that actually decided the refusal.

## Where CST is stronger, and limits of CoNSA

- **Maturity.** CST has been developed and used since about 2016 by several research groups, with
  many published applications. CoNSA 0.2 is new and so far used by one group.
- **Breadth of CST.** CST also has ASBAC and GLAS behaviour and learning models, the OWRL language,
  distributed REST memory objects and containers, a profiler, and the MindViewer GUI. CoNSA has none of
  these except a read-only REST view and text diagrams.
- **Concurrency.** CST's threaded model suits real-time robots whose codelets run at different
  rates. CoNSA's synchronous cycle is best for experiments and replay. Its threaded mode is inherited
  from CST-Python but not yet tested here beyond start and stop.
- **Physical embodiment.** CoNSA has so far been evaluated only in simulation (UR5, myBuddy 280 and
  Baxter models in MuJoCo).
- **Speed.** CST runs on the JVM; for compute-heavy codelets written in pure Python, Java will be faster.
  CoNSA's heavy parts (graph networks, language models) run in PyTorch.
