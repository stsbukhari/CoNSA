"""Ask the reference agent anything: your own words, your own objects.

    from consa.robotics.ask import ask
    ask("my hands are sticky", ["soap", "towel", "cup", "phone"])

    python -m consa ask            # the same, typed at the prompt

Knowledge: the full English ConceptNet if you built it (``python -m consa conceptnet``),
otherwise the small teaching network ``mini_kb`` (41 edges), which knows only the example
words. The agent never guesses silently: it says which words it has no knowledge of, which
objects were new to its ontology, and why it chose nothing when it abstains.
"""
from __future__ import annotations

import os
import sys

from consa.robotics.agent import ReferenceAgent, stage_report
from consa.robotics.world import ToyWorld

_NET = {}


def knowledge(prefer_full: bool = True):
    """(network, description): full ConceptNet when built, else mini_kb."""
    if "net" not in _NET:
        from consa.representation.semantic.conceptnet import DEFAULT, load_conceptnet
        if prefer_full and os.path.exists(DEFAULT):
            _NET["net"], _NET["about"] = load_conceptnet(), "English ConceptNet 5.7 (full)"
        else:
            from consa.robotics.mini_kb import mini_kb
            _NET["net"], _NET["about"] = mini_kb(), ("the small teaching network mini_kb (41 edges; "
                                                     "build the full one with: python -m consa conceptnet)")
    return _NET["net"], _NET["about"]


def table_of(objects, distance_m: float = 0.30) -> list[dict]:
    """Object labels (strings) or ready dicts -> ToyWorld objects with names like cup_1."""
    out, count = [], {}
    for o in objects:
        if isinstance(o, dict):
            out.append(o)
            continue
        label = str(o).strip().lower()
        count[label] = count.get(label, 0) + 1
        out.append(dict(name=f"{label.replace(' ', '_')}_{count[label]}", label=label, distance_m=distance_m))
    return out


def ask(utterance: str, objects, time: str | None = None, robot: str = "ur5", net=None,
        agent: ReferenceAgent | None = None, show: bool = True) -> dict:
    """Run one request on a table of your choice and explain the answer. Returns the result record."""
    about = "the network you passed"
    if net is None and agent is None:
        net, about = knowledge()
    agent = agent or ReferenceAgent(robot=robot, net=net)
    rq = dict(utterance=utterance)
    if time:
        rq["time"] = time
    r = agent.handle(rq, ToyWorld(table_of(objects)))
    if show:
        print(f'Request: "{utterance}"   table: {", ".join(o if isinstance(o, str) else o["label"] for o in objects)}')
        print(f"Knowledge: {about}")
        print(stage_report(r))
        if r["unknown_words"]:
            print(f"Words I have no knowledge of: {', '.join(r['unknown_words'])}")
        if r["ignored_negation"]:
            print(f"Careful: I cannot understand negation, so I ignored: {', '.join(r['ignored_negation'])}")
        if r["new_objects"]:
            print(f"Objects new to my ontology (I know only what the camera measures): {', '.join(r['new_objects'])}")
        if r["decided"] is None:
            ev = agent.last_mind.read("evidence") or []
            why = ("none of my knowledge links your words to these objects" if not ev else
                   "the links I found were too weak, so 'none' scored higher" if not r["explanation"] else
                   "my rules ruled out every object that fitted")
            print(f"Answer: I hand over nothing, because {why}.")
        else:
            print(f"Answer: the {r['decided_label']} ({r['decided']}), decided by {r['decided_by']}; outcome {r['outcome']}.")
    return r


def main(argv: list[str]) -> int:
    print("Ask CoNSA. Type the objects on the table, then your request (empty line to stop).")
    objects = input("Objects on the table (comma separated): ").split(",")
    objects = [o.strip() for o in objects if o.strip()]
    if not objects:
        return 0
    robot = (input("Robot [ur5 / baxter / mybuddy, Enter = ur5]: ").strip() or "ur5").lower()
    while True:
        utt = input("\nYour request: ").strip()
        if not utt:
            return 0
        ask(utt, objects, robot=robot)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
