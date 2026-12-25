# Information flow: one request through CoNSA

This page follows one request, *"I am thirsty"* in the evening, through the reference agent
(`consa.robotics.ReferenceAgent`). It shows what moves between the parts and in which order.
The [architecture](architecture.md) and [reference architecture](reference_architecture.md)
pages explain each part.

The request and the objects here are one recorded example, so the numbers below can be checked
against a real run. Nothing in CoNSA is specific to them: run your own request with
`python -m consa ask`, or step through your own in tutorial T11.

![The reference architecture](images/reference_architecture.png)

## The rule behind every arrow

Codelets never call each other. Each codelet **reads** some memory objects and **writes** others.
The mind (`CycleMind`) runs the codelets **stage by stage, in a fixed order**: the six levels of
Bloom's revised taxonomy. So information flows through memory, from one stage to the next. The
chart below is drawn from the codelets' own `reads` and `writes` declarations (with
`python tools/make_diagrams.py`), so it always matches the code.

![What each codelet reads and writes](images/information_flow.png)

## Step by step

The same request is asked twice. The first time, the robot chooses the bottle, but the person
wanted the cup. The second time, it recalls that feedback. The cup slips once and is re-grasped.
The lines below are the real **stage report** of the second request. Reproduce it with T8, or
with `python -m consa demo`.

```mermaid
sequenceDiagram
    autonumber
    participant P as Person
    participant W as World (camera, arm)
    participant M as Memory objects
    participant R as 1 Remember
    participant U as 2 Understand
    participant A as 3 Apply
    participant Z as 4 Analyze
    participant E as 5 Evaluate
    participant C as 6 Create
    P->>M: request "I am thirsty", evening
    R->>W: perceive each object
    R->>M: percepts (object frames), candidates, facts perceived(o)
    U->>M: ContextGraph reads request, percepts and the semantic network, writes situation (conceptual graph) and evidence (knowledge paths)
    U->>M: Reasoner reads evidence, writes ranking and decision (bottle_1)
    U->>M: EpisodicRecall finds the same situation in episodic memory, writes decision (cup_1) and a firing
    Note over U: Deliberation (a language model) runs only if one is plugged in and the ranking margin is small
    A->>M: Rule checks payload, gripper opening, reach and presence, keeps or vetoes the decision
    A->>W: Execution grasps and hands over cup_1
    W-->>A: outcome from the world: slipped
    Z->>M: Monitor: repair rule R6 allows one re-planned retry
    Z->>W: retry cup_1
    W-->>Z: handed_over
    P->>M: feedback: wanted the cup (given with the request)
    E->>M: Episode stores the episode (request, situation, decision, outcome, feedback)
    Note over C: Learning runs only with learn=True and a learner; behind a held-out gate
```

| Stage | Codelet | Reads | Writes | In this run |
| --- | --- | --- | --- | --- |
| 1 Remember | Perception | world | percepts, candidates, facts | saw 2 objects: cup_1, bottle_1 |
| 2 Understand | ContextGraph | request, percepts, candidates (+ semantic network) | situation, evidence | situation graph of 6 concepts; 4 knowledge paths, strongest *thirsty → CausesDesire → drink → UsedFor → cup* |
| | Reasoner | request, candidates, percepts, evidence | ranking, decision | ranks bottle_1 first (margin 0.34) |
| | Deliberation | ranking, evidence, request, ... | decision, llm_info, llm_prompt | did not run: no language model |
| | EpisodicRecall | request, episodic, decision, ... | decision, firings | *remembered: last time 'I am thirsty' at evening, the person wanted the cup* |
| 3 Apply | Rule | decision, ranking, percepts, robot, facts | decision, facts, firings | no problem; chose cup_1 |
| | Execution | decision, world, candidates, percepts | outcome, facts, plan | grasp and hand-over: slipped |
| 4 Analyze | Monitor | outcome, facts, world, percepts, robot | outcome, facts, firings | re-planned and retried: handed_over |
| 5 Evaluate | Episode | request, situation, decision, firings, outcome | episodic | the choice was right; stored episode 2 |
| 6 Create | Learning | request, ranking, evidence, ... | learning | did not run: learning off |

The explanation is the chain of rule firings:
`EPISODE_recall: cup wanted when 'I am thirsty' at evening; R6_retry: replan_grasp cup_1 slipped on attempt 1`.

After each stage, the global workspace records the most active codelet that ran:
`Perception > ContextGraph > Rule > Monitor > Episode`. The reference agent keeps this record
but no codelet reads it.

## See it moving

The [class demo](../demo/README.md) replays a run on this diagram. Each codelet lights up as it runs, and
dots carry the real values to and from the memory systems while the simulated robot acts
beside it (`python class_demo.py --view flow`).
