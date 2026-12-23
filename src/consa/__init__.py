"""CoNSA: Context-aware Neuro-Symbolic Architecture.

A Python toolkit for building cognitive architectures in the tradition of the
Cognitive Systems Toolkit (CST, UNICAMP), on top of CST-Python, with a
knowledge-representation layer and a reference architecture for robots.
"""
__version__ = "0.2.0"

from consa.core.entities import CycleMind, ConsaCodelet, Codelet, MemoryObject, Mind  # noqa: E402
from consa.representation.idea import Idea  # noqa: E402

__all__ = ["__version__", "CycleMind", "ConsaCodelet", "Codelet", "MemoryObject", "Mind", "Idea"]
