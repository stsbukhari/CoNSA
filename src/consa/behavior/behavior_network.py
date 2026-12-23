"""Behaviour network for action selection (Maes, 1989; after CST's behavior.bn).

Competence modules are like planning operators: a precondition list, an add
list and a delete list of propositions, plus an action. Activation flows from
the current state and the goals into the modules, spreads forward from
executable modules to their successors and backward from non-executable ones
to their predecessors, and is taken away by modules that would undo protected
goals or conflict with others. Each step selects the executable module with
the highest activation above the threshold theta; when none qualifies, theta is
lowered by 10 %, so the network commits to an action after deliberating.

CST runs each competence as a thread; here a step is synchronous and
deterministic, and the network can be stepped from a codelet
(:class:`BehaviorNetworkCodelet`) inside a CycleMind.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

from consa.core.entities.consa_codelet import ConsaCodelet


@dataclass(eq=False)
class Competence:
    name: str
    pre: frozenset = frozenset()
    add: frozenset = frozenset()
    delete: frozenset = frozenset()
    action: Callable | None = None
    activation: float = 0.0

    def __post_init__(self):
        self.pre, self.add, self.delete = frozenset(self.pre), frozenset(self.add), frozenset(self.delete)

    def executable(self, state: set) -> bool:
        return self.pre <= state


@dataclass
class BNParams:
    pi: float = 20.0       # mean activation level kept by normalisation
    theta: float = 45.0    # selection threshold
    phi: float = 20.0      # energy injected by each true proposition
    gamma: float = 70.0    # energy injected by each goal
    delta: float = 50.0    # energy taken away by each protected goal


@dataclass
class BehaviorNetwork:
    modules: list[Competence]
    params: BNParams = field(default_factory=BNParams)

    def __post_init__(self):
        self.theta = self.params.theta
        self.history: list[str | None] = []

    def _count(self, attr: str, p) -> int:
        return sum(1 for m in self.modules if p in getattr(m, attr))

    def step(self, state: Iterable, goals: Iterable, protected: Iterable = ()) -> Competence | None:
        """One spreading-activation step; returns the selected module or None."""
        state, goals, protected = set(state), set(goals), set(protected)
        P = self.params
        inc = {m: 0.0 for m in self.modules}
        for m in self.modules:
            # input from the state and from the goals, taken away by protected goals
            for p in m.pre & state:
                inc[m] += P.phi / self._count("pre", p) / len(m.pre)
            for g in m.add & goals:
                if g not in state:
                    inc[m] += P.gamma / self._count("add", g) / len(m.add)
            for g in m.delete & protected & state:
                inc[m] -= P.delta / self._count("delete", g) / len(m.delete)
        for m in self.modules:
            if m.executable(state):          # forward spreading to successors
                for p in m.add - state:
                    for s in self.modules:
                        if p in s.pre:
                            inc[s] += m.activation * (P.phi / P.gamma) / self._count("pre", p) / len(s.pre)
            else:                            # backward spreading to predecessors
                for p in m.pre - state:
                    for s in self.modules:
                        if p in s.add:
                            inc[s] += m.activation / self._count("add", p) / len(s.add)
            for p in m.pre & state:          # conflicters undo my true preconditions
                for s in self.modules:
                    if s is not m and p in s.delete and s.activation >= m.activation:
                        inc[s] -= min(s.activation, m.activation * (P.delta / P.gamma)
                                      / self._count("delete", p) / len(s.delete))
        for m in self.modules:
            m.activation = max(0.0, m.activation + inc[m])
        total = sum(m.activation for m in self.modules)
        if total > 0:                        # decay: keep the mean activation at pi
            k = P.pi * len(self.modules) / total
            for m in self.modules:
                m.activation *= k
        cands = [m for m in self.modules if m.executable(state) and m.activation >= self.theta]
        if not cands:
            self.theta *= 0.9
            self.history.append(None)
            return None
        best = max(cands, key=lambda m: m.activation)
        best.activation = 0.0
        self.theta = P.theta
        self.history.append(best.name)
        return best

    @staticmethod
    def apply(state: Iterable, m: Competence) -> set:
        """Expected next state if m's effects hold."""
        return (set(state) - m.delete) | m.add


class BehaviorNetworkCodelet(ConsaCodelet):
    """Reads 'state' (set of propositions) and 'goals'; writes 'behavior' (selected
    module name or None) and runs the module's action if it has one."""
    reads, writes = ("state", "goals"), ("behavior",)

    def __init__(self, mind, network: BehaviorNetwork, protected: Iterable = ()):
        super().__init__(mind)
        self.net, self.protected = network, set(protected)

    def proc(self):
        m = self.net.step(self.get("state", set()), self.get("goals", set()), self.protected)
        self.put("behavior", m.name if m else None)
        if m is not None and m.action is not None:
            m.action(self.mind)
