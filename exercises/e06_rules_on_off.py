"""E06 · What do the rules change?                         level 2 (Analyze) · 2 points · tutorials T05, T10

Run the same generated requests with the feasibility rules on and off, and count:
  correct    the robot chose what the person wanted (result["decided_label"] == request["wanted"])
  abstained  the robot chose nothing (result["decided"] is None)
  refused    at least one rule marked an object infeasible in that request
             (a firing in agent.last_mind.read("firings") whose fact starts with "infeasible")

Use ReferenceAgent(robot=robot, net=mini_kb(), use_rules=use_rules, use_episodic=False) and
the requests from generate(n, seed=seed), each run on ToyWorld(table).

robot, n and seed are arguments; the checker calls measure with its own values each time.

Check your work:  python exercises/check.py e06
Then answer (this is the point of the exercise): with the rules off, "correct" usually goes up on
myBuddy (payload 0.25 kg).
Is the robot really better without rules? What would happen with a real arm?
"""
from consa.robotics import ReferenceAgent, ToyWorld  # noqa: F401
from consa.robotics.dataset import generate  # noqa: F401
from consa.robotics.mini_kb import mini_kb  # noqa: F401


def measure(use_rules, robot="mybuddy", n=40, seed=1):
    """Return dict(correct=..., abstained=..., refused=...)."""
    raise NotImplementedError("TODO")
