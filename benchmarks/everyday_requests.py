"""Everyday requests in your own words, with full ConceptNet (python -m consa conceptnet first).

Two sets of requests with objects that people might really have on a table. DEV was used while
building the ConceptNet support (to find problems such as missing objects and three-step links).
HELD_OUT was written before any change was tried and never used to choose anything, so its score
is the honest one. Scoring: the decided object is one of the acceptable answers.

    python benchmarks/everyday_requests.py

Result on 2026-12-24 (ConceptNet 5.7, default SemanticReasoner): DEV 14 of 22, HELD_OUT 11 of 20.
Path counting on raw ConceptNet is a weak reasoner: loose links (cold -> fridge -> apple) add up.
That is the point of the learned reasoners in CoNSA's experiments, and a good student project.
"""
import json
import os
import sys

from consa.robotics.ask import ask, knowledge

# The requests are data, in everyday_requests.json next to this file. A test set has to stay fixed
# to be a fair measure: HELD_OUT was written before any tuning and is never edited.
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "everyday_requests.json"), encoding="utf-8") as _f:
    _SETS = json.load(_f)
DEV = [(c["request"], c["objects"], set(c["acceptable"])) for c in _SETS["DEV"]]
HELD_OUT = [(c["request"], c["objects"], set(c["acceptable"])) for c in _SETS["HELD_OUT"]]


def score(cases, show=True):
    ok = 0
    for utterance, objects, acceptable in cases:
        r = ask(utterance, objects, show=False)
        good = r["decided_label"] in acceptable
        ok += good
        if show:
            print(("  ok  " if good else "  --  ") + f"{utterance!r:36} -> {r['decided_label']}")
    return ok


def main():
    net, about = knowledge()
    if "full" not in about:
        print("Build the full ConceptNet first:  python -m consa conceptnet")
        return 1
    for name, cases in (("DEV", DEV), ("HELD_OUT", HELD_OUT)):
        print(name)
        print(f"{name}: {score(cases)} of {len(cases)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
