"""Sowa conceptual graphs, a semantic network, and episodic memory.

Run:  python examples/03_conceptual_graph_and_episodes.py
"""
from consa.memory import EpisodicMemory, slot_match
from consa.representation.conceptualgraph import ConceptualGraph
from consa.robotics.mini_kb import mini_kb

g = ConceptualGraph("situation")
user, req, t = g.concept("Person", "user"), g.concept("Request", "I am thirsty"), g.concept("Time", "evening")
table = g.concept("Table", "workspace")
g.relate(req, "agnt", user).relate(req, "tme", t)
for name, typ in (("cup_1", "cup"), ("bottle_1", "bottle")):
    g.relate(g.concept(typ, name), "loc", table)
print(g.linear_form())
print("triples:", g.triples()[:2], "...")

net = mini_kb()
print("\nsemantic paths thirsty -> cup:")
for p in net.paths("thirsty", "cup"):
    print("  ", net.path_text(p))

mem = EpisodicMemory()
mem.store("ep1", g.idea, utterance="I am thirsty", time="evening", wanted="bottle")
mem.store("ep2", None, utterance="I am thirsty", time="morning", wanted="cup")
score, e = mem.recall({"utterance": "i am thirsty", "time": "evening"},
                      slot_match({"utterance": 0.6, "time": 0.4}, casefold=["utterance"]))
print(f"\nrecalled {e.name} (score {score:.1f}): wanted {e.slot('wanted')}")
