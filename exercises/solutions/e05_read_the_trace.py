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
    """{stage: (number of codelets that ran, number that were skipped)} from mind.trace."""
    out = {st: [0, 0] for st in mind.stages}
    for stage, _name, _activation, ran in mind.trace:
        out[stage][0 if ran else 1] += 1
    return {st: tuple(v) for st, v in out.items()}


def skipped_codelets(mind):
    """Names of the codelets that did not run, with the activation that kept them out."""
    return {name: activation for _stage, name, activation, ran in mind.trace if not ran}
