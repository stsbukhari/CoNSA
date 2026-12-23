"""CycleMind: a cst_python Mind whose codelets run as a cognitive cycle.

Every codelet belongs to a named group (a stage). :meth:`CycleMind.cycle` runs
the groups in a fixed order, each codelet once per pass, and after each group
the global workspace (:class:`~consa.consciousness.spotlight.SpotlightBroadcastController`)
broadcasts the outputs of the winning codelet to the ``workspace`` memory. The
broadcast only affects behaviour if some codelet reads that memory (e.g.
``self.get("workspace")``); otherwise it is a record of each stage's winner.
The mind records a trace
(codelet, activation, ran) and the time each step took, which are the raw
material for explanations and ablations.

The wrapped cst_python Mind is available as ``.mind``; codelets and memories
are also registered in its CodeRack, RawMemory and groups, so the threaded mode
(``start()`` / ``shutdown()``) still works.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Iterable

from cst_python import Mind

from consa.consciousness.spotlight import SpotlightBroadcastController, max_activation
from consa.core.entities.memory_container import MemoryContainer, Policy

WORKSPACE = "workspace"


class CycleMind:
    def __init__(self, memory_names: Iterable[str] = (), stages: Iterable[str] | None = None,
                 policy: Callable = max_activation):
        self.mind = Mind()
        self._mo: dict[str, Any] = {}
        self.stages: list[str] = list(stages) if stages is not None else []
        for s in self.stages:
            self.mind.create_codelet_group(s)
        for n in memory_names:
            self.create_memory(n)
        self._mo[WORKSPACE] = self.mind.create_memory_object(WORKSPACE, [])
        self.spotlight = SpotlightBroadcastController(self._mo[WORKSPACE], policy)
        self.codelets: list[tuple[str, Any]] = []
        self.containers: dict[str, MemoryContainer] = {}
        self.every: dict[str, int] = {}                      # stage -> run every k cycles
        self.trace: list[tuple[str, str, float, bool]] = []    # (stage, codelet, activation, ran)
        self.notes: list[tuple[str, str, str]] = []            # (stage, codelet, note) for codelets that ran
        self.timing: list[tuple[str, str, float]] = []         # (stage, codelet, seconds)
        self.cycles = 0

    # ---------------------------------------------------------------- memories
    def create_memory(self, name: str, info: Any = None):
        if name not in self._mo:
            self._mo[name] = self.mind.create_memory_object(name, info)
        elif info is not None:
            self._mo[name].set_info(info)
        return self._mo[name]

    def create_container(self, name: str, policy: Policy | str = Policy.MAX,
                         seed: int | None = None) -> MemoryContainer:
        """A CST memory container; read(name) returns the policy's chosen member."""
        c = MemoryContainer(name, Policy(policy), seed)
        self.containers[name] = c
        self._mo[name] = c
        return c

    def mo(self, name: str):
        """The MemoryObject with this name (created on first use)."""
        return self._mo[name] if name in self._mo else self.create_memory(name)

    def read(self, name: str) -> Any:
        """Content of a memory object (or the chosen member of a container), or None."""
        v = self.mo(name).get_info()
        return None if isinstance(v, str) and v == "" else v

    def write(self, name: str, info: Any, evaluation: float | None = None, owner: str = "default") -> None:
        m = self.mo(name)
        if isinstance(m, MemoryContainer):
            m.set_info(info, 0.0 if evaluation is None else evaluation, owner)
        else:
            m.set_info(info)
            if evaluation is not None:
                m.set_evaluation(float(evaluation))

    @property
    def memories(self) -> dict:
        return dict(self._mo)

    # ---------------------------------------------------------------- codelets
    def add(self, codelet, stage: str, every: int | None = None):
        if isinstance(codelet, type) or not hasattr(codelet, "step"):
            raise TypeError(f"mind.add() expects a codelet object (a ConsaCodelet subclass, created with "
                            f"MyCodelet(mind)), got {codelet!r}. Did you pass the class instead of an instance?")
        if getattr(codelet, "mind", self) is not self:
            raise ValueError(f"codelet {codelet.name} was created for a different mind; create it with this mind.")
        """Insert a codelet into a stage (a CST codelet group). every=k makes the
        whole stage run only on every k-th cycle (e.g. a sleep/consolidation stage)."""
        if every is not None:
            self.every[stage] = int(every)
        if stage not in self.stages:
            self.stages.append(stage)
            self.mind.create_codelet_group(stage)
        self.mind.insert_codelet(codelet, stage)
        codelet.add_broadcast(self._mo[WORKSPACE])
        self.codelets.append((stage, codelet))
        return codelet

    def codelet(self, name: str):
        return next(c for _, c in self.codelets if c.name == name)

    def in_stage(self, stage: str) -> list:
        return [c for s, c in self.codelets if s == stage]

    # ------------------------------------------------------------------ cycle
    def run_stage(self, stage: str) -> list:
        ran = []
        for c in self.in_stage(stage):
            t0 = time.perf_counter()
            try:
                did = c.step()
            except Exception as e:
                from consa.errors import CodeletError
                raise CodeletError(f"codelet {c.name!r} in stage {stage!r} failed in cycle {self.cycles + 1}: "
                                   f"{type(e).__name__}: {e}") from e
            self.timing.append((stage, c.name, time.perf_counter() - t0))
            self.trace.append((stage, c.name, round(float(c.activation), 3), did))
            if did:
                ran.append(c)
                if getattr(c, "note", ""):
                    self.notes.append((stage, c.name, c.note))
        self.spotlight.compete(ran, stage)
        return ran

    def cycle(self, order: Iterable[str] | None = None) -> None:
        """One cognitive cycle: every stage once, in order, broadcasting after each."""
        order = list(order) if order is not None else list(self.stages)
        unknown = [s for s in order if s not in self.stages]
        if unknown:
            from consa.errors import UnknownNameError
            raise UnknownNameError("stage", unknown[0], self.stages)
        for s in order:
            k = self.every.get(s, 1)
            if (self.cycles + 1) % k == 0:
                self.run_stage(s)
        self.cycles += 1

    def run(self, cycles: int = 1, until: Callable[["CycleMind"], bool] | None = None) -> int:
        """Run up to `cycles` cycles, stopping early when until(mind) is true.
        Returns the number of cycles run."""
        for i in range(cycles):
            self.cycle()
            if until is not None and until(self):
                return i + 1
        return cycles

    def workspace(self) -> list:
        return self.spotlight.contents()

    # -------------------------------------------------- threaded mode (CST)
    def start(self) -> None:
        self.mind.start()

    def shutdown(self) -> None:
        self.mind.shutdown()
