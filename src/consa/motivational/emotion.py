"""Appraisal, emotion and mood (after CST's AppraisalCodelet, EmotionalCodelet, MoodCodelet).

Emotions use the PAD space (pleasure, arousal, dominance in [-1, 1]). An
Appraisal evaluates an event against the agent's goals (goal congruence,
novelty, coping potential) and yields a PAD emotion; the mood is a slow
exponential average of recent emotions. Emotions feed back into motivation
as an emotional distortion of drives (CST's design), e.g. frustration makes
an unmet need more urgent.
"""
from __future__ import annotations

from dataclasses import dataclass

from consa.core.entities.consa_codelet import ConsaCodelet


def _c(x: float) -> float:
    return -1.0 if x < -1 else 1.0 if x > 1 else float(x)


@dataclass
class PAD:
    pleasure: float = 0.0
    arousal: float = 0.0
    dominance: float = 0.0

    def label(self) -> str:
        """Coarse octant label (Mehrabian); 'neutral' near the origin."""
        if max(abs(self.pleasure), abs(self.arousal), abs(self.dominance)) < 0.1:
            return "neutral"
        p, a, d = self.pleasure >= 0, self.arousal >= 0, self.dominance >= 0
        return {(True, True, True): "exuberant", (True, True, False): "dependent",
                (True, False, True): "relaxed", (True, False, False): "docile",
                (False, True, True): "hostile", (False, True, False): "anxious",
                (False, False, True): "disdainful", (False, False, False): "bored"}[(p, a, d)]


def appraise(goal_congruence: float, novelty: float = 0.0, coping: float = 0.5) -> PAD:
    """goal_congruence in [-1, 1] (event helped / hindered a goal), novelty in [0, 1],
    coping in [0, 1] (how able the agent is to deal with it)."""
    return PAD(_c(goal_congruence), _c(2 * novelty - 1 + 0.5 * abs(goal_congruence)), _c(2 * coping - 1))


class AppraisalCodelet(ConsaCodelet):
    """Reads an event {'goal_congruence', 'novelty', 'coping'} and writes an emotion."""
    reads, writes = ("event",), ("emotion",)

    def calculate_activation(self):
        self.activation = 1.0 if self.get("event") is not None else 0.0

    def proc(self):
        e = self.get("event")
        self.put("emotion", appraise(e.get("goal_congruence", 0.0), e.get("novelty", 0.0), e.get("coping", 0.5)))


class MoodCodelet(ConsaCodelet):
    """mood <- (1 - rate) * mood + rate * emotion; also writes the drives'
    emotional distortion = -gain * mood.pleasure (bad mood raises urgency)."""
    reads, writes = ("emotion", "drives"), ("mood",)

    def __init__(self, mind, rate: float = 0.2, gain: float = 0.2):
        super().__init__(mind)
        self.rate, self.gain = rate, gain

    def proc(self):
        m, e = self.get("mood") or PAD(), self.get("emotion")
        if e is not None:
            r = self.rate
            m = PAD(*(_c((1 - r) * a + r * b) for a, b in
                      zip((m.pleasure, m.arousal, m.dominance), (e.pleasure, e.arousal, e.dominance))))
        self.put("mood", m)
        for d in (self.get("drives") or {}).values():
            d.emotional_distortion = max(0.0, -self.gain * m.pleasure)
