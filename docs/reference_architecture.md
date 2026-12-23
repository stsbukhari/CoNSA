# The CoNSA reference architecture

`consa.robotics.ReferenceAgent` assembles ten codelets into one cognitive cycle per request. Its
stages follow Bloom's revised taxonomy (Anderson and Krathwohl, 2001), used as an ordered sequence,
with a workspace broadcast after each stage. No codelet of the reference agent reads the workspace,
so there it only records which codelet won each stage; it does not affect decisions. It builds on the Bloom-based cognitive cycle of
Bukhari and Qazi (2021), *Perceptual and Semantic Processing in Cognitive Robots*, Electronics 10(18), 2216, https://doi.org/10.3390/electronics10182216, whose levels are perception,
understanding-comprehension, execution-control, post-execution analysis, evaluation and synthesis. In
that work an LSTM assigns a level to each spoken sentence, which selects the process to start; in
CoNSA every request passes through all six stages, each a group of codelets.

| Stage | Codelet | Reads | Writes | Activation |
| --- | --- | --- | --- | --- |
| Remember | Perception | world | percepts (frames), candidates, facts | 1 |
| Understand | ContextGraph | request, percepts | situation (conceptual graph), evidence (semantic paths) | 1 |
| Understand | Reasoner | request, candidates, evidence | ranking (scores + none, margin), decision | 1 |
| Understand | Deliberation | ranking, evidence, request | decision, llm_info (choice, cited lines, citation validity) | 1 - top-two margin |
| Understand | EpisodicRecall | request, episodic, candidates | decision, firings | match score (runs at 1) |
| Apply | Rule | decision, ranking, frames, robot | feasible decision or none, facts, firings | 1, 0 when rules are off |
| Apply | Execution | decision, world | outcome, facts, plan (stored skill) | 1 when an object was chosen |
| Analyze | Monitor | outcome, facts | repair firings, one retry, new outcome | 1 on failure |
| Evaluate | Episode | request, situation, decision, firings, outcome | new Episode with the person's feedback | 1 |
| Create | Learning | request, ranking, evidence | training example; gated LoRA update when due | share of batch collected (runs at 1) |

As in the 2021 cycle, the first stage starts from perception, since the taxonomy itself has no
sensing step. Create runs behind an activation threshold, so it fires only when enough evaluated
experience has accumulated, while Evaluate runs on every request.

## Switching modules off

`ReferenceAgent(use_rules=False, use_frames=False, use_episodic=False, recovery="none"|"blind"|"full",
llm=None, learn=False)` removes or weakens one module at a time, so its contribution can be measured.

## Repair

A failed attempt becomes a fact such as `failed(cup_1, slipped)`. Rule R6 decides whether a retry is
allowed; the monitor then re-perceives and re-plans (`recovery="full"`) or repeats the same grasp
(`"blind"`). There is at most one retry, for the same object.

## A tiny language model that learns from the environment

`consa.language.TinyLLM` (Qwen2.5-0.5B-Instruct by default) is consulted when the reasoner is unsure.
After each request with feedback, `LearningCodelet` stores the prompt and the wanted object. Every
`every` new examples, a LoRA adapter (rank 8, base frozen) is trained on the replay buffer except the
newest 20 %, and kept only if held-out accuracy does not fall and answers with valid citations drop
by at most 2 points. Otherwise it is rolled back.
