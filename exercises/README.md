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

## New cases every run

The checker makes up its cases each time it runs: requests and tables from the request generator,
a robot, settings such as thresholds and safety margins, even new words. It works out the expected
answer from each case, so no exercise file holds a fixed answer, and code that only works for one
example fails. The first line of the output gives the seed; `--seed N` repeats those cases when you
want to debug a failure. Most files also run on their own (`python exercises/e02_first_codelet.py`)
and ask for your own inputs.

## For teachers

Model solutions are in [`solutions/`](solutions/) and pass the checker
(`python exercises/check.py all --solutions`, which also runs in CI). Students can see them in this
repository, so use these for practice and self-study. Because the checker draws new cases
every run, a solution that is copied still has to be understood to answer the questions in words; for
marked work you can also write your own variants, and `check.py` shows how to test them.
The questions in words (e06 and e07 especially) are where the understanding shows.
