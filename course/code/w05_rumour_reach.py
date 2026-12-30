"""Week 5 · How far does a rumour reach? Message passing on a friendship graph in CoNSA.

Run it:   python w05_rumour_reach.py
data/friends.csv lists friendships (made up). Each layer, every person takes the mean of
their own value and their friends' values, as in a graph convolution with self-loops and
no learned weights. Understand spreads; Apply warns everyone whose reach passes the threshold.
"""
import csv
from pathlib import Path
import numpy as np
from consa import ConsaCodelet
from consa.cycle import bloom_mind, UNDERSTAND, APPLY
from consa.support import ask_choice, ask_number, ask_text

HERE = Path(__file__).parent
pairs = list(csv.reader(open(HERE / ask_text("Friendship file", "data/friends.csv"))))[1:]
people = sorted({p for pair in pairs for p in pair})
A = np.zeros((len(people), len(people)))
for a, b in pairs:
    i, j = people.index(a), people.index(b)
    A[i, j] = A[j, i] = 1
LAYERS = int(ask_number("Message-passing layers", 2, 0))
TH = ask_number("Warn people whose reach is at least", 0.1, 0, 1)
start = np.zeros(len(people))
lower = [p.lower() for p in people]          # ask_choice compares in lower case
start[lower.index(ask_choice("Who starts the rumour?", lower))] = 1.0


class Spread(ConsaCodelet):                # Understand
    reads, writes = ("graph", "start"), ("reach",)
    def proc(self):
        G = self.get("graph") + np.eye(len(self.get("graph")))
        G = G / G.sum(1, keepdims=True)    # mean over self and friends
        x = self.get("start")
        for layer in range(LAYERS):
            x = G @ x
            print(f"after layer {layer + 1}:", {p: round(float(v), 3) for p, v in zip(people, x)})
        self.put("reach", x)


class Warn(ConsaCodelet):                  # Apply
    reads, writes = ("reach",), ("warn",)
    def proc(self):
        self.put("warn", [people[i] for i in np.flatnonzero(self.get("reach") >= TH)])


m = bloom_mind(["graph", "start", "reach", "warn"])
m.add(Spread(m), UNDERSTAND)
m.add(Warn(m), APPLY)
m.write("graph", A)
m.write("start", start)
m.cycle()
print("warn:", m.read("warn"))
