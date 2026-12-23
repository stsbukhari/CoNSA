"""The cognitive cycle after Bloom's revised taxonomy (Anderson and Krathwohl, 2001).

It builds on the Bloom-based cognitive cycle of Bukhari and Qazi (2021),
"Perceptual and Semantic Processing in Cognitive Robots", Electronics 10(18),
2216, doi:10.3390/electronics10182216. There an LSTM assigns a level to each
spoken sentence to select the process to start; here every request passes
through all levels, each a stage of codelets in a CycleMind.

The six cognitive-process levels are used as an ordered sequence of stages of
one cognitive cycle, with a workspace broadcast after each stage:

    remember -> understand -> apply -> analyze -> evaluate -> create

As in the 2021 cycle, the first stage starts from perception (the taxonomy has
no sensing step); Create should run behind an activation threshold so it fires
only when enough evaluated experience exists.
Any other stage list can be passed to CycleMind instead; nothing in the core
depends on these names.
"""
from __future__ import annotations

from typing import Iterable

from consa.core.entities.cycle_mind import CycleMind

REMEMBER, UNDERSTAND, APPLY, ANALYZE, EVALUATE, CREATE = (
    "remember", "understand", "apply", "analyze", "evaluate", "create")
BLOOM_STAGES = (REMEMBER, UNDERSTAND, APPLY, ANALYZE, EVALUATE, CREATE)

STAGE_ROLE = {
    REMEMBER: "retrieve: perceive and recall what is relevant",
    UNDERSTAND: "construct meaning: situation model, scoring, deliberation",
    APPLY: "carry out a procedure: check feasibility, act",
    ANALYZE: "break down: compare expected and observed, find the failure",
    EVALUATE: "judge against criteria: feedback, store the episode",
    CREATE: "produce something new: consolidate experience into knowledge",
}


def bloom_mind(memory_names: Iterable[str] = (), **kw) -> CycleMind:
    """A CycleMind whose stages are the six Bloom levels, in order."""
    return CycleMind(memory_names, stages=BLOOM_STAGES, **kw)
