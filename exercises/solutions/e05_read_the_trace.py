"""E05 · Read the trace (level 2: Analyze). Solution."""


def stage_summary(mind):
    """{stage: (number of codelets that ran, number that were skipped)} from mind.trace."""
    out = {st: [0, 0] for st in mind.stages}
    for stage, _name, _activation, ran in mind.trace:
        out[stage][0 if ran else 1] += 1
    return {st: tuple(v) for st, v in out.items()}


def skipped_codelets(mind):
    """Names of the codelets that did not run, with the activation that kept them out."""
    return {name: activation for _stage, name, activation, ran in mind.trace if not ran}
