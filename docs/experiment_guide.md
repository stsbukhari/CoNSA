# Running and reporting an experiment with CoNSA

This guide is for students who use CoNSA in a study or an article. Tutorial T10 walks through
one example; [`templates/experiment_template.py`](../templates/experiment_template.py) is a
script to copy and edit.

## 1. Before you run anything

Write these down, in a dated file in your project (a pre-registration):

1. **The question**, in one sentence. *Do feasibility rules reduce unsafe attempts on a small robot?*
2. **What changes between conditions.** Change one thing at a time: switch a codelet off
   (`use_rules`, `use_episodic`, `recovery="none"`, `learn`), replace the reasoner, or change
   the robot. Keep everything else the same.
3. **The measures**, and which one answers the question. Accuracy alone can favour an unsafe
   agent (see T10).
4. **The data**: how many requests, which tables, which seeds. Decide the numbers now.
5. **What result would count as "no effect"**.

Decide all of this before looking at any result, and do not change it afterwards without saying so
in the report.

## 2. Data

- `consa.robotics.dataset.generate(n, seed)` makes requests and tables from templates.
  **Labels follow the generator's own rules**: a learner that scores well has learned the
  generator, not people. Use it to test mechanisms, and say so.
- For claims about language or preferences, collect real requests from people (with consent)
  and keep them in a CSV with the columns `utterance, time, wanted` and the objects present.
- Keep training and test data apart. Use different seeds, or better, different phrasings.

## 3. Running

- Fix every seed and run **at least three seeds**; report the spread across them.
- Record the CoNSA version (`python -m consa version`), Python version and robot.
- Write one row per request to a CSV (seed, condition, request id, decision, wanted, outcome, measures).
  Save the raw CSV; compute summaries from it, never by hand.
- ToyWorld outcomes are **scripted**, and `ToyWorld.grasp()` is an illustrative model with
  made-up physical values. Do not present either as robot results. The CoNSA experiments that use
  physics run in MuJoCo, in the separate experiments repository.

## 4. Reporting checklist

- [ ] Question, conditions (what differs), measures, decided in advance.
- [ ] Data source, size, how labels were made, train/test split.
- [ ] Seeds; mean and spread across seeds (standard deviation or a confidence interval).
- [ ] CoNSA version, robot, reasoner, language model (name and size) if used.
- [ ] Every result, including the ones that did not work. Negative results are results.
- [ ] Limits: generated data, toy world or simulation, one robot, small numbers.
- [ ] Explanations: only rule firings are explanations of the decision. A language model's
      citations are valid or not; whether they explain the choice needs a deletion test.
- [ ] Code and CSV shared with the article.
- [ ] Cite CoNSA (`CITATION.cff`), CST (Paraense et al., 2016) and, for the Bloom cycle,
      Bukhari and Qazi (2021).

## 5. Common mistakes

| Mistake | Better |
| --- | --- |
| One run, one seed | Three or more seeds, report the spread |
| Changing several things at once | One change per condition |
| Testing on the training phrasings | Hold out phrasings, households or seeds |
| "The robot explains its choice" because a model cited lines | Run `deletion_test` |
| Calling ToyWorld results robot results | Say "scripted toy world"; use simulation or a real robot for physical claims |
| Choosing the measure after seeing results | Write the measure down first |
