"""E06 · What do the rules change? (level 2: Analyze). Solution."""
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
