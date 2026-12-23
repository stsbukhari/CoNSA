"""Errors with messages meant for people learning CoNSA."""
from __future__ import annotations

import difflib


class ConsaError(Exception):
    """Base class of CoNSA's own errors."""


class CodeletError(ConsaError):
    """A codelet raised an exception while it ran; the original is chained as __cause__."""


def suggest(name: str, known) -> str:
    close = difflib.get_close_matches(str(name), [str(k) for k in known], n=3)
    return f" Did you mean {', '.join(repr(c) for c in close)}?" if close else ""


class UnknownNameError(ConsaError, KeyError):
    def __init__(self, kind: str, name, known):
        known = list(known)
        shown = ", ".join(repr(k) for k in known[:12]) + (" ..." if len(known) > 12 else "")
        self.msg = f"Unknown {kind} {name!r}.{suggest(name, known)} Known {kind}s: {shown}"
        super().__init__(self.msg)

    def __str__(self):
        return self.msg
