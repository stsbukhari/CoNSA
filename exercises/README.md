# Graded exercises

Eight short exercises, in three levels that climb Bloom's revised taxonomy, the same ladder the
robot's own cognitive cycle uses. Each one is a Python file with a few functions marked `TODO`.
A checker runs your functions on cases you have not seen and gives points.

| # | Exercise | Level | Points | Before it, do |
| --- | --- | --- | --- | --- |
| e01 | [Read the stages](e01_read_the_stages.py) | 1 · Remember | 1 | T08 |
| e02 | [Write your first codelet](e02_first_codelet.py) | 1 · Understand | 1 | T01, T02 |
| e03 | [Teach the robot a new word](e03_teach_a_word.py) | 1 · Understand | 1 | T04 |
| e04 | [Add a safety rule](e04_new_rule.py) | 2 · Apply | 2 | T05 |
| e05 | [Read the trace](e05_read_the_trace.py) | 2 · Analyze | 2 | T02 |
| e06 | [What do the rules change?](e06_rules_on_off.py) | 2 · Analyze | 2 | T05, T10 |
| e07 | [Does episodic memory help?](e07_does_memory_help.py) | 3 · Evaluate | 3 | T06, T10 |
| e08 | [Add your own codelet to the agent](e08_new_codelet_in_the_agent.py) | 3 · Create | 3 | T08, T09 |

## How to work

1. Copy this folder somewhere of your own (or work in a fork).
2. Open an exercise, read its docstring, and fill in the `TODO` parts.
3. Check it from the repository root:

```
python exercises/check.py e03        # one exercise
python exercises/check.py all        # all of them, with your total out of 15
```

`PASS` gives the points. `FAIL` says what was expected. `ERROR` shows your code's traceback.
Most exercises end with a question to answer in words. The checker does not mark those, so
write your answers in a comment or hand them in.

Each exercise runs in a second or two on a laptop, with no robot, GPU or database. The
[Bloom-cycle guide](../docs/bloom_cycle.md) and the [glossary](../docs/glossary.md) help with the words.

## Why the exercises use fixed cases

The tutorials take every request, object and number from you. The exercises cannot: a checker
can only give points if it knows the right answer, so each exercise states its cases (a table, a
request, a limit) and the checker tests your code on those and on a few more you have not seen.
These are test cases, not knowledge the robot is given. Once an exercise passes, run your code on
your own inputs too, for example with `python -m consa ask`, which asks for your objects and requests.

## For teachers

Model solutions are in [`solutions/`](solutions/) and pass the checker
(`python exercises/check.py all --solutions`, which also runs in CI). Students can see them in this
repository, so use these for practice and self-study. For marked work, change the numbers
(seeds, distances, words) or write your own variants; the checker in `check.py` shows how to test them.
The questions in words (e06 and e07 especially) are where the understanding shows.
