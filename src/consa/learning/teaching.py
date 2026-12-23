"""CountingLearner: a transparent stand-in for the tiny LLM, for teaching.

It has the same interface as :class:`consa.language.TinyLLM` (call it with a
prompt; ``remember``; ``fill``; ``consolidate``) but no neural network: it
counts which object people wanted for each (request words, time of day) and
answers with the most frequent one that is on the table. Updates go through
the same held-out gate (:func:`consa.learning.gated_update`), so students can
see the Evaluate -> Create loop of the Bloom cycle work on a laptop in
milliseconds. It is a teaching device, not a model to report results with.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

from consa.language.deliberation import evidence_lines, supports
from consa.learning.gate import ExperienceBuffer, gated_update
from consa.robotics.reasoner import content_words


def _situation(prompt: str) -> tuple:
    utt = re.search(r'^Request: "(.*)"$', prompt, re.M)
    tod = re.search(r"^Time of day: (.*)$", prompt, re.M)
    return (" ".join(sorted(content_words(utt.group(1) if utt else ""))), tod.group(1).strip() if tod else "")


def _scores(prompt: str) -> dict[str, float]:
    return {m.group(1): float(m.group(2)) for m in re.finditer(r"^- (.+): ([0-9.]+)$", prompt, re.M)}


def _candidates(prompt: str) -> list[str]:
    m = re.search(r"^Candidates: (.*)$", prompt, re.M)
    return [c.strip() for c in m.group(1).split(",")] if m else []


class CountingLearner:
    def __init__(self, every: int = 10, capacity: int = 400, hold_share: float = 0.2):
        self.buffer = ExperienceBuffer(capacity=capacity, every=every)
        self.table: dict[tuple, Counter] = defaultdict(Counter)
        self.hold_share = hold_share
        self.log: list[dict] = []

    # ------------------------------------------------------------- answer
    def answer(self, situation: tuple, candidates: list[str], fallback: str = "ask") -> str:
        counts = self.table.get(situation, Counter())
        known = [(n, c) for c, n in counts.items() if c in candidates]
        return max(known)[1] if known else fallback

    def __call__(self, prompt: str) -> str:
        cands = _candidates(prompt)
        scores = _scores(prompt)
        top = max(scores, key=scores.get) if scores else "ask"      # no experience: follow the reasoner
        choice = self.answer(_situation(prompt), cands, fallback=top if top != "none" else "ask")
        cited = [i for i, line in sorted(evidence_lines(prompt).items()) if supports(line, choice)][:2]
        return json.dumps({"choice": choice, "evidence": cited,
                           "reason": "most often wanted in this situation"})

    # -------------------------------------------------------------- learn
    def remember(self, prompt: str, candidates, n_lines: int, wanted: str | None) -> None:
        self.buffer.add(dict(situation=_situation(prompt), candidates=list(candidates), wanted=wanted))

    @property
    def fill(self) -> float:
        return self.buffer.fill

    def ready(self) -> bool:
        return self.buffer.ready()

    def _train(self, items):
        self.table = defaultdict(Counter)
        for it in items:
            if it["wanted"]:
                self.table[it["situation"]][it["wanted"]] += 1

    def _accuracy(self, items):
        if not items:
            return [0.0]
        return [sum(self.answer(i["situation"], i["candidates"]) == i["wanted"] for i in items) / len(items)]

    def consolidate(self) -> dict:
        row = gated_update(
            train=self._train, evaluate=self._accuracy,
            snapshot=lambda: {k: Counter(v) for k, v in self.table.items()},
            restore=lambda t: setattr(self, "table", defaultdict(Counter, t)),
            data=self.buffer.items, hold_share=self.hold_share)
        self.buffer.new_since_update = 0
        self.log.append(row)
        return row
