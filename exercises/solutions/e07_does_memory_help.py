"""E07 · Does episodic memory help? (level 3: Evaluate). Solution."""
from consa.memory import EpisodicMemory
from consa.robotics import ReferenceAgent, ToyWorld
from consa.robotics.dataset import generate
from consa.robotics.mini_kb import mini_kb


def two_passes(use_episodic, n=30, seed=2):
    """Show the same n requests twice to one agent (with feedback); return (accuracy pass 1, accuracy pass 2)."""
    agent = ReferenceAgent(robot="ur5", net=mini_kb(), episodic=EpisodicMemory(), use_episodic=use_episodic)
    data = generate(n, seed=seed)
    acc = []
    for _ in range(2):
        ok = 0
        for request, table in data:
            ok += agent.handle(request, ToyWorld(table))["decided_label"] == request["wanted"]
        acc.append(ok / n)
    return tuple(acc)


def verdict(with_memory, without_memory):
    """One sentence: does memory help, judged on pass 2, and by how much (percentage points)?"""
    gain = 100 * (with_memory[1] - without_memory[1])
    return f"Memory {'helps' if gain > 0 else 'does not help'}: {gain:+.0f} points on the second pass."
