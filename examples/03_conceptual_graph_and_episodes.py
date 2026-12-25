"""Sowa conceptual graphs, a semantic network, and episodic memory.

Run:  python examples/03_conceptual_graph_and_episodes.py
"""
from consa.memory import EpisodicMemory, slot_match
from consa.representation.conceptualgraph import ConceptualGraph
from consa.robotics.ask import knowledge
from consa.robotics.reasoner import content_words
from consa.robotics.world import measured_table
from consa.support import ask_list, ask_number, ask_text

request = ask_text("Your request", example="I want to read")
time = ask_text("Time of day", example="evening")
objects = ask_list("Objects on the table", example="book, cup, phone")

g = ConceptualGraph("situation")
user, req, t = g.concept("Person", "user"), g.concept("Request", request), g.concept("Time", time)
table = g.concept("Table", "workspace")
g.relate(req, "agnt", user).relate(req, "tme", t)
for o in measured_table(objects):
    g.relate(g.concept(o["label"], o["name"]), "loc", table)
print(g.linear_form())
print("triples:", g.triples()[:2], "...")

net, about = knowledge()
print(f"\nsemantic paths from your words to your objects ({about}):")
for w in content_words(request):
    for obj in objects:
        for p in net.paths(w, obj)[:2]:
            print("  ", net.path_text(p))

mem = EpisodicMemory()
for i, when in enumerate(("evening", "morning"), 1):
    mem.store(f"ep{i}", g.idea if i == 1 else None, utterance=request, time=when,
              wanted=ask_text(f"Last time you said this in the {when}, what did you want?", example=objects[i % len(objects)]))
w = ask_number("Weight of the words in recall (0 to 1); the time gets the rest", example=0.6, low=0, high=1)
score, e = mem.recall({"utterance": request, "time": time},
                      slot_match({"utterance": w, "time": 1 - w}, casefold=["utterance"]))
print(f"\nrecalled {e.name} (score {score:.1f}): wanted {e.slot('wanted')}")
