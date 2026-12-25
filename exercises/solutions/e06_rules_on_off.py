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
from consa.robotics import ReferenceAgent, ToyWorld
from consa.robotics.dataset import generate
from consa.robotics.mini_kb import mini_kb


def measure(use_rules, robot="mybuddy", n=40, seed=1):
    """Run n generated requests; return dict(correct=..., abstained=..., refused=...).
    refused = requests where at least one rule marked an object infeasible."""
    agent = ReferenceAgent(robot=robot, net=mini_kb(), use_rules=use_rules, use_episodic=False)
    correct = abstained = refused = 0
    for request, table in generate(n, seed=seed):
        r = agent.handle(request, ToyWorld(table))
        correct += r["decided_label"] == request["wanted"]
        abstained += r["decided"] is None
        refused += any(f[1][0] == "infeasible" for f in agent.last_mind.read("firings") or [])
    return dict(correct=correct, abstained=abstained, refused=refused)
