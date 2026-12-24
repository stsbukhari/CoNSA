# Glossary

Plain-language meanings of the terms used in CoNSA, with where each lives in the code and the
tutorial that introduces it. To see the terms at work stage by stage, use the
[Bloom-cycle guide](bloom_cycle.md). Terms marked *(CST)* come from the Cognitive Systems Toolkit.

| Term | Meaning | In CoNSA | Tutorial |
| --- | --- | --- | --- |
| **Activation** *(CST)* | A number in [0, 1] saying how relevant a codelet is right now. | `codelet.activation`, set in `calculate_activation()` | T2 |
| **Affordance** | What an object lets you do with it (a cup is *drinkable*). | ontology slot `affordance` | T3 |
| **Abstain** | The agent decides to hand over nothing, because no object fits or none is feasible. | `out["decided"] is None` | T8 |
| **Behaviour network** | Maes's action-selection network: competences with preconditions and effects, chosen by spreading activation from the state and the goal. | `consa.behavior` | T7 |
| **Bloom's revised taxonomy** | Six levels of learning: Remember, Understand, Apply, Analyze, Evaluate, Create (Anderson and Krathwohl, 2001). CoNSA uses them as the stages of the robot's cognitive cycle, building on Bukhari and Qazi (2021). | `consa.cycle.BLOOM`, `ReferenceAgent` | T8 |
| **Broadcast** | The workspace makes the winning codelet's content available to every codelet that reads `workspace`. | `SpotlightBroadcastController` | T2 |
| **Codelet** *(CST)* | A small, independent piece of code that reads some memories and writes others. Codelets never call each other. | `ConsaCodelet` | T1 |
| **Cognitive cycle** | One pass through all stages of a mind: sense, think, act, learn. | `CycleMind.cycle()` | T2 |
| **Conceptual graph** | Sowa's graph of concepts and relations describing *one* situation (who asked what, when, what is on the table). | `consa.representation.conceptualgraph` | T4 |
| **Consolidation** | Turning collected experience into lasting knowledge, often in a slow "sleep" stage. | `gated_update`, stages with `every=k` | T2, T9 |
| **Deletion test** | Deletes the evidence lines a language model cited and asks again; if the choice does not change, the citations did not drive it. | `consa.language.deletion_test` | T9 |
| **Drive** *(CST)* | A need (energy, social contact) whose level rises and falls; an urgent drive proposes a goal. | `consa.motivational.Drive` | T7 |
| **Episode / episodic memory** | A stored specific event (request, time, what was chosen, what the person wanted). | `consa.memory.EpisodicMemory` | T6 |
| **Evidence line** | One numbered knowledge path shown to a language model, which it is asked to cite. | `build_prompt` | T9 |
| **Explanation** | The chain of rules that fired for a decision; honest because the rules made the decision. | `consa.representation.rules.explain` | T5 |
| **Feasibility rules** | Rules that check a choice against the robot's body: payload, gripper opening, reach, seen. | `consa.robotics.rules.FEASIBILITY_RULES` | T5 |
| **Forward chaining** | Running rules repeatedly on a set of facts until no new fact appears. | `forward_chain` | T5 |
| **Frame** | A structured description of one thing (slots and values) that inherits defaults from its class (Minsky). | `Ontology.frame()` | T3 |
| **Gate (held-out gate)** | A learning update is kept only if it does not do worse on the most recent experiences, which it was not trained on. | `consa.learning.gated_update` | T9 |
| **Global workspace** *(CST)* | Baars's idea: the most active content wins and is broadcast. CoNSA's reference agent records the winners but does not read them. | `mind.workspace()` | T2 |
| **Idea** *(CST)* | CST's general knowledge unit: a name, a value, a category, a scope and links to other Ideas. | `consa.representation.idea.Idea` | T3 |
| **Inheritance (is_a)** | A class or frame takes the slots of its parent unless it says otherwise. | `Ontology` | T3 |
| **Knowledge path** | A one- or two-step chain in the semantic network linking a request word to an object (*thirsty → drink → cup*). | `net.paths()` | T4 |
| **LoRA** | A cheap way to fine-tune a language model by training a few small extra matrices. | `TinyLLM` | T9 |
| **Memory object** *(CST)* | A named box holding one piece of information, shared by codelets. | `mind.read()`, `mind.write()` | T1 |
| **Memory container** *(CST)* | A memory that several codelets write into; a policy (max, min, random, ...) decides which value is read. | `MemoryContainer` | T2 |
| **Mind** *(CST)* | Holds the memories and the codelets. | `CycleMind` | T1 |
| **Ontology** | A set of classes arranged by `is_a`, with default slots. | `consa.representation.ontology.Ontology` | T3 |
| **PAD** | Pleasure, Arousal, Dominance: three numbers describing an emotion. | `consa.motivational.PAD` | T7 |
| **Production rule** | IF condition THEN conclusion. | `@rule` | T5 |
| **Q-learning** | Reinforcement learning of the value of each action in each state from rewards. | `consa.learning.QLearning` | T9 |
| **Reasoner** | Scores each object on the table for a request. `SemanticReasoner` uses knowledge-path weights; a GNN fits the same slot. | `consa.robotics.reasoner` | T8 |
| **Reference agent** | CoNSA's complete example architecture: ten codelets in six Bloom stages. | `ReferenceAgent` | T8 |
| **Repair** | After a failed grasp, re-plan and try once more. | `MonitorCodelet`, rule R6 | T8 |
| **Scope** *(CST)* | 0 = possibility, 1 = existence (*this* cup), 2 = law (the class *cup*). | `Idea.scope` | T3 |
| **Seed** | A number that fixes the random choices so a run can be repeated exactly. | `seed=` arguments | T10 |
| **Semantic network** | General knowledge as a graph of concepts and labelled edges (ConceptNet, WordNet). | `consa.representation.semantic` | T4 |
| **Spatial memory** | Where objects were last seen and whether that is still fresh. | `consa.memory.SpatialMemory` | T6 |
| **Stage** | A group of codelets that run together; stages run in a fixed order. | `CycleMind(stages=...)` | T2 |
| **Stage report** | A printout of the six Bloom stages with what each codelet did for one request. | `consa.robotics.agent.stage_report` | T8 |
| **Threshold** *(CST)* | A codelet runs only if its activation is at least its threshold. | `ConsaCodelet(mind, threshold=...)` | T2 |
| **Tiny LLM** | A small language model (Qwen2.5-0.5B) that runs on a CPU or a 4 GB GPU and learns from the robot's experience. | `consa.language.TinyLLM` | T9 |
| **ToyWorld** | A scripted table of objects for teaching and tests: no physics. Its `grasp()` model is illustrative. | `consa.robotics.ToyWorld` | T0, T8 |
| **Trace** | The record of every codelet's activation and whether it ran, per cycle. | `mind.trace`, `trace_table` | T2 |
| **Working memory** | A few items relevant now, which fade unless used. | `consa.memory.WorkingMemory` | T6 |
