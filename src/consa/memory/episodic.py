"""Episodic memory: specific past events as Episode Ideas (after Tulving).

Each episode is an Episode Idea (scope 1) holding the situation's conceptual
graph, the decision, the rule firings and the outcome, plus free-form slots
(``utterance``, ``time``, feedback such as ``wanted``). The store is private
to one agent: in CoNSA's robot setting it never leaves the home.

Recall is by a match function ``(cue: dict, episode: Idea) -> score in [0, 1]``;
:func:`slot_match` builds a weighted exact-match function over named slots.
"""
from __future__ import annotations

from typing import Any, Callable, Iterable

from consa.representation.idea.idea import EXISTENCE, Idea


def slot_match(weights: dict[str, float], casefold: Iterable[str] = ()) -> Callable[[dict, Idea], float]:
    """Score = sum of weights of the slots whose value equals the cue's value."""
    casefold = set(casefold)

    def score(cue: dict, e: Idea) -> float:
        s = 0.0
        for k, w in weights.items():
            a, b = cue.get(k), e.slot(k)
            if k in casefold and a is not None and b is not None:
                a, b = str(a).lower(), str(b).lower()
            s += w * (a == b)
        return s
    return score


class EpisodicMemory:
    def __init__(self, episodes: Iterable[Idea] = (), capacity: int | None = None):
        self.episodes: list[Idea] = list(episodes)
        self.capacity = capacity

    def store(self, name: str, situation: Idea | None = None, **slots: Any) -> Idea:
        e = Idea(name, None, "Episode", EXISTENCE)
        if situation is not None:
            e.add(situation)
        for k, v in slots.items():
            e.set(k, v)
        self.episodes.append(e)
        if self.capacity is not None and len(self.episodes) > self.capacity:
            self.episodes = self.episodes[-self.capacity:]
        return e

    def recall(self, cue: dict, match: Callable[[dict, Idea], float],
               where: Callable[[Idea], bool] | None = None) -> tuple[float, Idea | None]:
        """Best-matching episode (newest wins ties) and its score."""
        best, score = None, 0.0
        for e in reversed(self.episodes):
            if where is not None and not where(e):
                continue
            s = match(cue, e)
            if s > score:
                best, score = e, s
        return score, best

    def save(self, path: str) -> None:
        """Write every episode (with its situation graph) to a JSON file."""
        from consa.representation.idea.serialize import save
        save(path, self.episodes)

    @classmethod
    def load(cls, path: str, capacity: int | None = None) -> "EpisodicMemory":
        from consa.representation.idea.serialize import load
        return cls(load(path), capacity)

    def __len__(self) -> int:
        return len(self.episodes)

    def __iter__(self):
        return iter(self.episodes)
