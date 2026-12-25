"""E07 · Does episodic memory help?                        level 3 (Evaluate) · 3 points · tutorials T06, T10

Design and run a small test: show the same n requests twice to ONE agent (it gets the feedback
in request["wanted"] each time) and measure accuracy on each pass. Do it with episodic recall
on and off. Give each agent a fresh EpisodicMemory().

  two_passes(use_episodic, n, seed) -> (accuracy on pass 1, accuracy on pass 2)
  verdict(with_memory, without_memory) -> one sentence that says whether memory helps, judged on
      pass 2, and by how many percentage points, rounded, with a sign (for example "+30 points").
      Each argument is a (pass 1, pass 2) pair of accuracies.

The checker calls both functions with its own values each time it runs.

Check your work:  python exercises/check.py e07
Then answer: is the second pass a fair test of learning? What would a fairer test look like?
"""
from consa.memory import EpisodicMemory  # noqa: F401
from consa.robotics import ReferenceAgent, ToyWorld  # noqa: F401
from consa.robotics.dataset import generate  # noqa: F401
from consa.robotics.mini_kb import mini_kb  # noqa: F401  (you will need it)


def two_passes(use_episodic, n=30, seed=2):
    raise NotImplementedError("TODO")


def verdict(with_memory, without_memory):
    raise NotImplementedError("TODO")
