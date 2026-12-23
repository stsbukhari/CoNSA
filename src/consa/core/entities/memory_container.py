"""MemoryContainer: several memory objects of one kind, one chosen by a policy.

CST's MemoryContainer is not implemented in cst_python 0.3.0 (it raises
NotImplementedError), so CoNSA provides it, with CST's policies:

  MAX, MIN                 the member with the highest / lowest evaluation
  RANDOM_FLAT              uniformly random member, re-drawn on every read
  RANDOM_FLAT_STABLE       uniformly random, kept until the members' evaluations change
  RANDOM_PROPORTIONAL      random with probability proportional to evaluation
  RANDOM_PROPORTIONAL_STABLE  proportional, kept until the evaluations change
  ITERATE                  each read returns the next member in turn

Typical use: several codelets propose an action (each writes its own member
with an evaluation = how strongly it wants it) and the actuator codelet reads
the container's info, which is the winning member's.

    c = mind.create_container("action")
    c.set_info("go left", evaluation=0.3, owner="avoid")
    c.set_info("go right", evaluation=0.8, owner="seek")
    c.get_info()          # "go right" (policy MAX)
"""
from __future__ import annotations

import random
from enum import Enum
from typing import Any

from cst_python import MemoryObject


class Policy(Enum):
    MAX = "MAX"
    MIN = "MIN"
    RANDOM_FLAT = "RANDOM_FLAT"
    RANDOM_FLAT_STABLE = "RANDOM_FLAT_STABLE"
    RANDOM_PROPORTIONAL = "RANDOM_PROPORTIONAL"
    RANDOM_PROPORTIONAL_STABLE = "RANDOM_PROPORTIONAL_STABLE"
    ITERATE = "ITERATE"


class MemoryContainer:
    def __init__(self, name: str, policy: Policy = Policy.MAX, seed: int | None = None):
        self.name = name
        self.policy = Policy(policy)
        self.members: dict[str, MemoryObject] = {}       # owner -> memory object
        self._rng = random.Random(seed)
        self._stable: str | None = None
        self._stable_key: tuple | None = None
        self._next = 0
        self.last_owner: str | None = None

    # --------------------------------------------------------------- write
    def set_info(self, info: Any, evaluation: float = 0.0, owner: str = "default") -> MemoryObject:
        """Write (or overwrite) the member owned by `owner`."""
        mo = self.members.get(owner)
        if mo is None:
            mo = MemoryObject()
            mo.set_name(f"{self.name}:{owner}")
            self.members[owner] = mo
        mo.set_info(info)
        mo.set_evaluation(float(evaluation))
        return mo

    def set_evaluation(self, evaluation: float, owner: str = "default") -> None:
        self.members[owner].set_evaluation(float(evaluation))

    def remove(self, owner: str) -> None:
        self.members.pop(owner, None)

    # ---------------------------------------------------------------- read
    def get_name(self) -> str:
        return self.name

    def _key(self) -> tuple:
        return tuple((o, m.get_evaluation()) for o, m in self.members.items())

    def select(self) -> str | None:
        """Owner of the member the policy picks (None if the container is empty)."""
        owners = list(self.members)
        if not owners:
            return None
        ev = [max(0.0, self.members[o].get_evaluation()) for o in owners]
        p = self.policy
        if p is Policy.MAX:
            return owners[max(range(len(owners)), key=lambda i: ev[i])]
        if p is Policy.MIN:
            return owners[min(range(len(owners)), key=lambda i: ev[i])]
        if p is Policy.ITERATE:
            o = owners[self._next % len(owners)]
            self._next += 1
            return o
        stable = p in (Policy.RANDOM_FLAT_STABLE, Policy.RANDOM_PROPORTIONAL_STABLE)
        if stable and self._stable in self.members and self._stable_key == self._key():
            return self._stable
        if p in (Policy.RANDOM_FLAT, Policy.RANDOM_FLAT_STABLE) or sum(ev) == 0:
            o = self._rng.choice(owners)
        else:
            o = self._rng.choices(owners, weights=ev, k=1)[0]
        if stable:
            self._stable, self._stable_key = o, self._key()
        return o

    def get_info(self) -> Any:
        o = self.select()
        self.last_owner = o
        return None if o is None else self.members[o].get_info()

    def get_evaluation(self) -> float:
        o = self.last_owner if self.last_owner in self.members else self.select()
        return 0.0 if o is None else self.members[o].get_evaluation()

    def __len__(self) -> int:
        return len(self.members)
