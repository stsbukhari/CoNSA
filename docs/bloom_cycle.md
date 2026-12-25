# The Bloom cycle, stage by stage

<!-- built by tools/make_cycle_page.py from the code; do not edit by hand -->

Every request to CoNSA's reference agent passes once through six stages, named after the levels of Bloom's revised taxonomy (Anderson and Krathwohl, 2001), building on the Bloom-based cognitive cycle of Bukhari and Qazi (2021). Each stage is a group of codelets in a `CycleMind`. After each stage the workspace records which codelet won.

For a clickable version, open [`bloom_cycle.html`](bloom_cycle.html) in your browser. To run every stage yourself, open [`T11_explore_the_cycle.ipynb`](../tutorials/T11_explore_the_cycle.ipynb). Words in **bold** are in the [glossary](glossary.md).

[Remember](#1-remember) → [Understand](#2-understand) → [Apply](#3-apply) → [Analyze](#4-analyze) → [Evaluate](#5-evaluate) → [Create](#6-create)

All examples below use this run. In the notebook you type the request, objects and robot; the page shows the example answers:

```python
request, time, objects = "I am thirsty", "evening", ["cup", "bottle", "book", "apple"]
robot, wanted = "ur5", "cup"

from consa.robotics import ReferenceAgent, ToyWorld, measured_table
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
print("decided:", result["decided"], "| outcome:", result["outcome"], "| attempts:", result["attempts"])
```

## 1. Remember

*retrieve: perceive and recall what is relevant*

The robot looks at the table. Each object it sees becomes a frame (an Idea with slots such as label, distance and grasp width), and simple facts such as perceived(cup_1) go into working memory. Nothing is decided yet: this stage only brings what is there into memory.

| Codelet | What it does | Reads | Writes |
| --- | --- | --- | --- |
| [`PerceptionCodelet`](../src/consa/robotics/codelets.py#L42) | Perceive the table; one instance frame per visible object. | world | percepts, candidates, facts |

Try it (after the setup above):

```python
print(mind.read("candidates"))                      # what the camera found
print(mind.read("percepts")[table[0]["name"]].to_text())   # the frame of one object
print(sorted(f for f in mind.read("facts") if f[0] == "perceived"))
```

Learn more: tutorial T03.

## 2. Understand

*construct meaning: situation model, scoring, deliberation*

The robot works out what the request means here and now. It builds a conceptual graph of the situation (who asked, what, when, what is on the table), collects knowledge paths from the semantic network, and a reasoner scores every object and 'none'. If the scores are close, a language model may deliberate; if this exact situation happened before, episodic recall may follow the past choice.

| Codelet | What it does | Reads | Writes |
| --- | --- | --- | --- |
| [`ContextGraphCodelet`](../src/consa/robotics/codelets.py#L73) | The request as a Sowa conceptual graph, plus semantic-network evidence. | request, percepts, candidates | situation, evidence, unknown_words |
| [`ReasonerCodelet`](../src/consa/robotics/codelets.py#L111) | A reasoner (any callable) scores every candidate and 'none'. | request, candidates, percepts, evidence | ranking, decision |
| [`DeliberationCodelet`](../src/consa/robotics/codelets.py#L131) | A language model re-decides when the reasoner is unsure. Activation = 1 - margin between the top two options; with threshold t the model is consulted only when activation >= t (t = 0 asks every time). | ranking, evidence, request, candidates, percepts | decision, llm_info, llm_prompt |
| [`EpisodicRecallCodelet`](../src/consa/robotics/codelets.py#L177) | If a past episode matches this situation (same words, time and last hand-over) and the person then said which object they wanted, and that object is on the table, follow the episode. Activation = match score; threshold 1.0 = exact situation match only. | request, episodic, candidates, percepts, decision | decision, firings |

Try it (after the setup above):

```python
print(mind.read("situation").linear_form())         # the conceptual graph
for line in mind.read("evidence")[:4]:              # knowledge paths from the semantic network
    print(line)
print(mind.read("ranking"))                         # the reasoner's scores
```

Learn more: tutorial T04.

## 3. Apply

*carry out a procedure: check feasibility, act*

The robot checks the choice against its body and then acts. Feasibility rules refuse an object that is too heavy, too wide or too far, and the next object in the ranking is tried. Then the arm grasps and hands over the chosen object.

| Codelet | What it does | Reads | Writes |
| --- | --- | --- | --- |
| [`RuleCodelet`](../src/consa/robotics/codelets.py#L210) | Walk the ranking from the current decision until a candidate passes the feasibility rules for this robot, or abstain if 'none' ranks higher. | decision, ranking, percepts, candidates, robot, facts | decision, facts, firings |
| [`ExecutionCodelet`](../src/consa/robotics/codelets.py#L247) | Grasp and hand over the chosen object (following a stored skill if one exists). | decision, world, candidates, percepts | outcome, facts, plan |

Try it (after the setup above):

```python
print(result["explanation"])                        # which rules fired, and why
print(mind.read("decision"))                        # the object that passed the rules
```

Learn more: tutorial T05.

## 4. Analyze

*break down: compare expected and observed, find the failure*

Only when the attempt failed. Repair rules look at what went wrong (slipped, dropped, grasp failed) and allow one more try with a new grasp. If the attempt succeeded, nothing runs here.

| Codelet | What it does | Reads | Writes |
| --- | --- | --- | --- |
| [`MonitorCodelet`](../src/consa/robotics/codelets.py#L275) | Active when the attempt failed; repair rules decide whether to re-plan, then retry the same object once (full = re-perceive and re-plan, blind = repeat the same grasp, none = no repair). | outcome, facts, world, percepts, robot | outcome, facts, firings |

Try it (after the setup above):

```python
print(mind.read("outcome"))                         # status and number of attempts
print([f for f in mind.read("firings") if f[0].startswith("R6")])   # the repair rule
```

Learn more: tutorial T05.

## 5. Evaluate

*judge against criteria: feedback, store the episode*

The robot compares its choice with what the person wanted (the feedback) and stores the whole situation as an episode in episodic memory, so it can recall it next time.

| Codelet | What it does | Reads | Writes |
| --- | --- | --- | --- |
| [`EpisodeCodelet`](../src/consa/robotics/codelets.py#L309) | Judge the decision against the person's feedback and store the episode. | request, situation, decision, firings, outcome, candidates, percepts | episodic |

Try it (after the setup above):

```python
episodes = mind.read("episodic")
print(len(episodes), "episode(s) stored")
result2 = agent.handle(dict(utterance=request, time=time, wanted=wanted), ToyWorld(table))
print("second time decided by:", result2["decided_by"])
```

Learn more: tutorial T06.

## 6. Create

*produce something new: consolidate experience into knowledge*

Optional, and off by default. With a learner attached, each piece of feedback becomes a training example; when enough have been collected, the learner updates itself, but only if a held-out check does not get worse.

| Codelet | What it does | Reads | Writes |
| --- | --- | --- | --- |
| [`LearningCodelet`](../src/consa/robotics/codelets.py#L335) | Store the feedback as a training example for the language model; consolidate (gated update) when the batch is full. Activation = share of the update batch collected, so it runs at 1.0. | request, ranking, evidence, candidates, percepts | learning |

Try it (after the setup above):

```python
print(mind.read("learning"))                        # the update, kept or rolled back
print(result["stages"]["create"])
```

Learn more: tutorial T09.

