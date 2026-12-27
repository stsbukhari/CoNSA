# Changelog

## Unreleased

- README quick start: a tiny mind that picks one of your objects from CoNSA's knowledge, replacing the
  thermostat; the actions in example 01 and tutorials T2 and T7 are the ones you type, read from memory.

- The repository is public: install and access instructions no longer ask for a GitHub account
  or an invitation.

- No fixed answers in the exercises: e01 to e08 take every value as an argument or memory (e02's
  hours and threshold, e03's word and object, e04's safety fraction), and `exercises/check.py` makes
  up new requests, tables, robots, settings and words on every run (`--seed N` repeats a run) and
  works out the expected answer from each case. Knowledge and settings moved out of the code into
  data files: `consa/robotics/data/household.json` (`household_ontology(path)`), `mini_kb.csv`
  (`mini_kb(path)`), `generated_requests.json` (`generate(templates=...)`), `words.json`; benchmark
  sets in `benchmarks/everyday_requests.json`. The examples, `python -m consa demo` and the README
  snippets take your own inputs; `python -m consa check` tests a generated request.

- Tutorials take their inputs from the student: every request, object, number and setting in T01 to
  T11 is typed in (`consa.support.ask_text`, `ask_list`, `ask_number`, `ask_choice`; the example
  answer is used when there is no keyboard, or with `CONSA_EXAMPLES=1`). T01 is rewritten: three
  codelets (Listen, LookUp, Choose) work out the answer from CoNSA's knowledge instead of a written
  rule. `measured_table()` gives simulated camera measurements for any objects. New objects get their
  class from direct IsA links, or from a general class reached at least twice in two steps
  (`consa.robotics.household.class_for`), so a sideways link in the undirected network no longer
  makes a towel a kind of ball. What stays fixed (task models, scripted failures in the toy world,
  graded exercise cases) is explained where it appears.

- Word lists audited: negation words are no longer searched as knowledge and the agent says it ignored
  them; STOPWORDS documented as editable configuration; the class demo can use the full ConceptNet
  (`--knowledge conceptnet`) and its README says the small knowledge file is fitted to its examples.

- Your own requests: `python -m consa ask` and `consa.robotics.ask.ask()`; `python -m consa conceptnet` builds
  the full English ConceptNet locally; objects unknown to the ontology are added (class from IsA links)
  instead of raising an error; unknown words are reported; three-step knowledge paths for a word with no
  shorter path (large networks only). `benchmarks/everyday_requests.py`: 11 of 20 on a held-out set.

- Learning: a clickable Bloom-cycle guide (`docs/bloom_cycle.html` and `.md`, built from the code by
  `tools/make_cycle_page.py`), tutorial T11, and eight graded exercises with a checker and model
  solutions (`exercises/`).

- Class demo: two multi-step skills (set the table, medicine tray) and five tabletop exercises
  (sort by category, sort by colour, match to sample, finished box, follow an order), each step one
  cycle of a CycleMind with Perceive, Rules, Execute and Monitor; `get_assets.py --tasks`.

- Class demo: new drawn people with loose, modest clothes (a separate tunic that falls from the chest,
  sleeves to the wrist, looser trousers); one more MakeHuman target is downloaded (CC0).

- Semantic networks: a word that names the object itself now counts as one direct mention.
  Before, it scored through two-hop loops over the object's own neighbours, so "watch" in
  "watch a movie" gave the watch extra evidence.
- Class demo knowledge file: added edges for cold, tired, sleepy, starving, homework, spills and movies.
  Tests check everyday requests, including abstaining when nothing on the table suits.

- The comparison page now compares CoNSA with CST only.

Class demo, diagrams and guides:

- `demo/`: the class demo, now running the repository's own `ReferenceAgent` on MuJoCo models of
  UR5, Baxter and myBuddy 280 (`work/sim/consa_world.py` makes the simulation a CoNSA world),
  with a drawn person, two synthetic voices, a conversation view and a data-flow view. Feedback
  is remembered across runs in episodic memory (`--memory keep`), so a repeated request shows
  Evaluate feeding Understand. Windows `.bat` launchers, `requirements.txt`, `check_env.py`.
- `demo/get_assets.py`: robot meshes, gripper, person and voices are downloaded from their
  original sources at pinned versions and checked against `assets_manifest.tsv`; none are stored
  in the repository.
- Diagrams in `docs/images` drawn from the code by `tools/make_diagrams.py`: package layers,
  reference architecture, and what each codelet reads and writes.
- `docs/information_flow.md` (one request through the six stages, with a Mermaid sequence
  diagram), `docs/using_consa_from_github.md`, `demo/README.md` (the demo guide).

For beginners and teaching:

- `tutorials/`: eleven notebooks, T0 (install and check) to T10 (running an experiment), from one
  codelet to the full Bloom cycle with learning. `tests/test_tutorials.py` runs them all.
- `python -m consa check | demo | version` (also the `consa` command): checks an installation and
  shows the reference agent's six Bloom stages.
- `stage_report(result)` and `result["stages"]`: what each Bloom stage did, in words. Every
  reference codelet sets `self.note`; `CycleMind.notes` collects them.
- Clearer errors: `consa.errors` (`ConsaError`, `CodeletError`, `UnknownNameError` with
  "Did you mean ...?"). `CycleMind.add` rejects a class or a codelet built for another mind;
  an exception inside a codelet names the codelet, stage and cycle; `ReferenceAgent.handle` and
  `ToyWorld` check their inputs.
- Teaching hooks: `ToyWorld.grasp(name, force_N, approach_speed, open_width_m, seed)`, an
  illustrative grasp model (success, slip, crush, miss, quality); fragility, friction and
  typical grasp width slots for all household classes; `robotics.dataset.generate()` and
  `features()` for requests and feature tables; `learning.CountingLearner`, a transparent learner
  with the tiny LLM's interface.
- `examples/06_learning_through_the_bloom_stages.py`.
- `docs/glossary.md`, `docs/experiment_guide.md`, `templates/experiment_template.py`.
- README: a "Start here" section and installation from a zip file and on Windows.
- Extras: `[tutorials]` (Jupyter, nbclient).

Other:

- `language.deletion_test` and `drop_lines`: a faithfulness test by deleting cited evidence lines,
  with a random-deletion control. The old `faithful` flag of `parse()` was only a validity check of
  the cited ids; it is now called `ids_valid` (`faithful` kept as an alias).
- Docs no longer describe cited evidence as an explanation of the LLM's choice; `docs/comparison.md`
  reports the experiments' A4 and A7 results.

## 0.2.0

Closes the gap to CST's Java packages that CST-Python does not port, and adds working and spatial memory.
The reference architecture's decisions are unchanged.

- `MemoryContainer` with CST's seven policies; codelets write their own member with an evaluation.
- `motivational`: drives, motivational and goal codelets, appraisal, emotion and mood (PAD), mood
  feeding drive urgency.
- `behavior`: synchronous Maes behaviour network and codelet.
- `attention`: bottom-up and top-down feature maps, inhibition of return.
- `learning.QLearning` with a codelet wrapper.
- `memory.WorkingMemory` (capacity, decay, rehearsal) and `memory.SpatialMemory`.
- `CycleMind`: stages that run every k cycles, `run(cycles, until)`, containers.
- JSON persistence of Idea graphs; `EpisodicMemory.save/load`.
- `io.serve`: read-only REST view of a mind; `support.to_mermaid/to_dot`.
- `benchmarks/determinism_and_overhead.py`; `docs/comparison.md`.

## 0.1.0

First version of the CoNSA toolkit as a stand-alone package.

- Core: `ConsaCodelet` (CST codelet with a synchronous `step()`), `CycleMind` (staged cognitive
  cycle over CST codelet groups, trace and timing), global workspace (`SpotlightBroadcastController`,
  MAX policy).
- Representation: `Idea` with scopes, slots and `is_a` inheritance; Category and Habit values;
  frame `Ontology`; production rules with forward chaining and explanations; Sowa conceptual
  graphs; semantic network backends (in memory, CSR pickle, Neo4j).
- Memory: episodic memory with recall, procedural memory (skills).
- Cycle: Bloom's revised taxonomy stages.
- Language and learning: evidence-cited deliberation prompt and parser, faithfulness scores,
  OpenAI-compatible client (Ollama), `TinyLLM` with gated LoRA consolidation, `ExperienceBuffer`
  and `gated_update`.
- Robotics: the reference architecture (ten codelets, `ReferenceAgent`), household ontology,
  feasibility and repair rules, `ToyWorld`, a symbolic `SemanticReasoner` baseline.
