"""Working memory: a small, decaying store of what is relevant now.

Items have an activation that decays each cycle and is restored when the item
is rehearsed (used again). The store keeps at most `capacity` items (Miller's
7 +/- 2 by default); when full, the least active item is dropped. Items below
`floor` are forgotten.
"""
from __future__ import annotations

from typing import Any


class WorkingMemory:
    def __init__(self, capacity: int = 7, decay: float = 0.8, floor: float = 0.05):
        self.capacity, self.decay, self.floor = capacity, decay, floor
        self.items: dict[str, tuple[Any, float]] = {}

    def put(self, key: str, value: Any, activation: float = 1.0) -> None:
        self.items[key] = (value, max(activation, self.items.get(key, (None, 0.0))[1]))
        while len(self.items) > self.capacity:
            weakest = min(self.items, key=lambda k: self.items[k][1])
            del self.items[weakest]

    def get(self, key: str, default: Any = None, rehearse: bool = True) -> Any:
        if key not in self.items:
            return default
        v, _ = self.items[key]
        if rehearse:
            self.items[key] = (v, 1.0)
        return v

    def tick(self) -> list[str]:
        """Decay every item once; return the keys forgotten."""
        gone = []
        for k, (v, a) in list(self.items.items()):
            a *= self.decay
            if a < self.floor:
                del self.items[k]
                gone.append(k)
            else:
                self.items[k] = (v, a)
        return gone

    def activation(self, key: str) -> float:
        return self.items.get(key, (None, 0.0))[1]

    def __contains__(self, key: str) -> bool:
        return key in self.items

    def __len__(self) -> int:
        return len(self.items)
