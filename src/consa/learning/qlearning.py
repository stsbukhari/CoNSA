"""Tabular Q-learning (after CST's learning.QLearning), with a codelet wrapper.

Q(s, a) <- Q(s, a) + alpha * (r + gamma * max_a' Q(s', a') - Q(s, a)), epsilon-greedy
action choice with a seeded random generator, so runs are reproducible.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from typing import Hashable, Sequence

from consa.core.entities.consa_codelet import ConsaCodelet


class QLearning:
    def __init__(self, actions: Sequence[Hashable], alpha: float = 0.5, gamma: float = 0.9,
                 epsilon: float = 0.1, seed: int | None = 0):
        self.actions = list(actions)
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon
        self.q: dict = defaultdict(float)
        self.rng = random.Random(seed)

    def value(self, s, a) -> float:
        return self.q[(s, a)]

    def best(self, s):
        vals = [self.q[(s, a)] for a in self.actions]
        m = max(vals)
        ties = [a for a, v in zip(self.actions, vals) if v == m]
        return ties[0] if len(ties) == 1 else self.rng.choice(ties)   # seeded tie-break

    def choose(self, s, explore: bool = True):
        if explore and self.rng.random() < self.epsilon:
            return self.rng.choice(self.actions)
        return self.best(s)

    def update(self, s, a, r: float, s2, terminal: bool = False) -> float:
        target = r if terminal else r + self.gamma * max(self.q[(s2, b)] for b in self.actions)
        self.q[(s, a)] += self.alpha * (target - self.q[(s, a)])
        return self.q[(s, a)]

    def to_json(self) -> str:
        return json.dumps([[repr(s), repr(a), v] for (s, a), v in self.q.items()])


class QLearningCodelet(ConsaCodelet):
    """Reads 'rl_state' and 'reward' (reward for the previous action), learns,
    and writes the next 'rl_action'."""
    reads, writes = ("rl_state", "reward"), ("rl_action",)

    def __init__(self, mind, learner: QLearning):
        super().__init__(mind)
        self.learner, self.prev = learner, None

    def proc(self):
        s, r = self.get("rl_state"), self.get("reward")
        if self.prev is not None and r is not None:
            self.learner.update(self.prev[0], self.prev[1], r, s)
        a = self.learner.choose(s)
        self.prev = (s, a)
        self.put("rl_action", a)
