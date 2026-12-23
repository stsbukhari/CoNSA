"""Gated learning from experience.

An agent that learns online must not let a bad update reach the robot. The
pattern used across CoNSA: collect experience; when enough is new, train a
candidate on all but the newest share; keep the candidate only if it does not
do worse on that held-out newest share; otherwise roll back.
"""
from __future__ import annotations

from typing import Any, Callable, Sequence


class ExperienceBuffer:
    """Bounded replay buffer that counts items added since the last update."""

    def __init__(self, capacity: int = 400, every: int = 50):
        self.capacity, self.every = capacity, every
        self.items: list[Any] = []
        self.new_since_update = 0

    def add(self, item: Any) -> None:
        self.items = (self.items + [item])[-self.capacity:]
        self.new_since_update += 1

    @property
    def fill(self) -> float:
        """Share of the next update batch collected (an activation for a learning codelet)."""
        return min(1.0, self.new_since_update / max(1, self.every))

    def ready(self) -> bool:
        return self.new_since_update >= self.every

    def split(self, hold_share: float = 0.2) -> tuple[list, list]:
        k = max(1, int(len(self.items) * hold_share))
        return self.items[:-k], self.items[-k:]


def gated_update(train: Callable[[Sequence], None], evaluate: Callable[[Sequence], Sequence[float]],
                 snapshot: Callable[[], Any], restore: Callable[[Any], None], data: Sequence,
                 hold_share: float = 0.2, tolerances: Sequence[float] = (0.0,)) -> dict:
    """Train on data[:-k], evaluate on the newest k before and after, keep the
    update only if no metric falls by more than its tolerance."""
    k = max(1, int(len(data) * hold_share))
    tr, hold = list(data[:-k]), list(data[-k:])
    before = list(evaluate(hold))
    saved = snapshot()
    train(tr)
    after = list(evaluate(hold))
    tol = list(tolerances) + [tolerances[-1]] * (len(before) - len(tolerances))
    accepted = all(a >= b - t for a, b, t in zip(after, before, tol))
    if not accepted:
        restore(saved)
    return dict(n_train=len(tr), n_hold=len(hold), before=before, after=after, accepted=accepted)
