"""E05 · Read the trace                                    level 2 (Analyze) · 2 points · tutorial T02

After a cycle, mind.trace lists every codelet step as (stage, codelet name, activation, ran).
A codelet with activation below its threshold is skipped.

  stage_summary(mind)    -> {stage: (number that ran, number skipped)}, for every stage in mind.stages
  skipped_codelets(mind) -> {codelet name: activation} for the codelets that did not run

The checker runs a new request each time, so your functions must work for any mind.

Check your work:  python exercises/check.py e05
Then answer: why is DeliberationCodelet skipped when no language model is attached?
"""


def stage_summary(mind):
    raise NotImplementedError("TODO")


def skipped_codelets(mind):
    raise NotImplementedError("TODO")
