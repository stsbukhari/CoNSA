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
import sys

from consa.robotics.ask import ask, knowledge

DEV = [("I am thirsty",["cup","book","remote","apple"],{"cup"}),("I am hungry",["watch","apple","banana","pen"],{"apple","banana"}),
("I am starving",["orange","phone","book"],{"orange"}),("I want to read",["book","cup","ball"],{"book"}),
("I am bored",["ball","sponge","soap"],{"ball"}),("I want to call my mother",["phone","cup","apple"],{"phone"}),
("My hands are dirty",["soap","book","remote"],{"soap"}),("I spilled my drink",["sponge","pen","watch"],{"sponge"}),
("I want to watch a movie",["remote","pen","apple"],{"remote"}),("What time is it",["watch","cup","book"],{"watch"}),
("I need to write something down",["pen","apple","ball"],{"pen","marker"}),("I want to play",["toy block","book","soap"],{"toy block"}),
("I am cold",["blanket","pen","apple"],{"blanket"}),("I have a headache",["pill bottle","ball","book"],{"pill bottle"}),
("I want to brush my teeth",["toothbrush","cup","phone"],{"toothbrush"}),("It is raining outside",["umbrella","cup","pen"],{"umbrella"}),
("I want to listen to music",["headphones","apple","sponge"],{"headphones"}),("I need to cut paper",["scissors","cup","book"],{"scissors"}),
("I want to take a photo",["camera","spoon","book"],{"camera"}),("I want some tea",["mug","pen","ball"],{"mug"}),
("I want to eat soup",["spoon","pen","remote"],{"spoon"}),("I need to unlock the door",["key","apple","book"],{"key"})]

HELD_OUT = [("I want to go to sleep",["pillow","cup","pen"],{"pillow"}),("I need to dry my hands",["towel","phone","apple"],{"towel"}),
("I want to drink coffee",["mug","book","ball"],{"mug"}),("I need to fix the shelf",["hammer","apple","cup"],{"hammer"}),
("I want to wash my hair",["shampoo","pen","remote"],{"shampoo"}),("My nose is running",["tissue","ball","book"],{"tissue"}),
("I want to draw a picture",["pencil","spoon","phone"],{"pencil"}),("It is very sunny",["sunglasses","cup","book"],{"sunglasses"}),
("I want to make a sandwich",["bread","pen","remote"],{"bread"}),("I want to comb my hair",["comb","cup","apple"],{"comb"}),
("I need to send an email",["laptop","apple","soap"],{"laptop"}),("I want to eat something sweet",["chocolate","pen","phone"],{"chocolate"}),
("My feet are cold",["socks","cup","book"],{"socks"}),("I want to light a candle",["matches","apple","pen"],{"matches"}),
("I need to sew a button",["needle","ball","cup"],{"needle"}),("I want to clean the floor",["broom","book","apple"],{"broom"}),
("I am sweating",["fan","pen","apple"],{"fan"}),("I want to measure the table",["tape measure","cup","book"],{"tape measure"}),
("I want to water the plants",["watering can","phone","pen"],{"watering can"}),("I need a bandage",["first aid kit","ball","remote"],{"first aid kit"})]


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
