"""ConsaCodelet: a CST codelet that can also be stepped synchronously.

CST's codelet contract is kept unchanged: a codelet has input, output and
broadcast memories, an activation in [0, 1] and a threshold, and each run is

    access_memory_objects() -> calculate_activation() -> proc() if activation >= threshold

cst_python runs that loop on a timer thread per codelet (``mind.start()``).
CoNSA keeps that mode and adds :meth:`step`, one run of the same contract on
the caller's thread, so a :class:`~consa.core.entities.cycle_mind.CycleMind`
can order codelets into a reproducible cognitive cycle.

Subclasses declare the memories they use by name::

    class Thirst(ConsaCodelet):
        reads, writes = ("body",), ("drive",)

        def proc(self):
            self.put("drive", 1.0 - self.get("body")["water"])
"""
from __future__ import annotations

from typing import Any

from cst_python import Codelet


class ConsaCodelet(Codelet):
    """A CST codelet with named inputs and outputs and a synchronous step()."""

    #: names of the memory objects this codelet reads
    reads: tuple[str, ...] = ()
    #: names of the memory objects this codelet writes
    writes: tuple[str, ...] = ()

    def __init__(self, mind, threshold: float = 1e-6, name: str | None = None):
        # threshold > 0 so that an activation of exactly 0 never runs the codelet
        if not (hasattr(mind, "mo") and hasattr(mind, "read")):
            raise TypeError(f"{type(self).__name__}(mind, ...) needs the CycleMind as its first argument, "
                            f"got {type(mind).__name__}. Example: Thirst(mind) after mind = CycleMind([...]).")
        super().__init__()
        self.name = name or type(self).__name__
        self.threshold = threshold
        self.mind = mind
        self.note = ""            # one-line, human-readable account of the last proc() (optional)
        for r in self.reads:
            self.add_input(mind.mo(r))
        for w in self.writes:
            self.add_output(mind.mo(w))

    # ------------------------------------------------------------ memory access
    def get(self, name: str, default: Any = None) -> Any:
        """Content of a memory object (``default`` when it was never set)."""
        v = self.mind.read(name)
        return default if v is None else v

    def put(self, name: str, info: Any, evaluation: float | None = None) -> None:
        """Write a memory object. For a memory container, the codelet writes its
        own member (owner = codelet name) with the given evaluation."""
        self.mind.write(name, info, evaluation, owner=self.name)

    # ------------------------------------------------------------- CST contract
    def access_memory_objects(self) -> None:  # inputs are bound by name in __init__
        pass

    def calculate_activation(self) -> None:  # default: always relevant
        self.activation = 1.0

    def proc(self) -> None:
        raise NotImplementedError(
            f"{self.name} has no proc() method. Every codelet needs one: "
            f"def proc(self): ...  (read with self.get(name), write with self.put(name, value)).")

    # ----------------------------------------------------------- synchronous run
    def step(self) -> bool:
        """One CST codelet run on the caller's thread. Returns True if proc() ran."""
        self.access_memory_objects()
        self.calculate_activation()
        if self.activation >= self.threshold:
            self.proc()
            return True
        return False
