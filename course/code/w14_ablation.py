"""Week 14 · An ablation: does the hedge "very" help the week 6 fever mind?

Run it:   python w14_ablation.py
The same mind runs twice on the same cases: once with the Flag codelet using "very"
(membership squared) and once without. data/fever_cases.csv (made up) gives a reading and
whether a nurse flagged it. Each seed draws a bootstrap sample of cases, so both versions
always see the same cases (a paired comparison). The script prints the difference in
accuracy and a 95% bootstrap percentile interval of that difference.
"""
import csv
from pathlib import Path
import numpy as np
from consa import ConsaCodelet
from consa.cycle import bloom_mind, UNDERSTAND, APPLY
from consa.support import ask_number, ask_numbers, ask_text

HERE = Path(__file__).parent
CASES = np.array(list(csv.reader(open(HERE / ask_text("Cases file", "data/fever_cases.csv"))))[1:], dtype=float)
FEVER = ask_numbers("Trapezoid a, b, c, d for 'fever'", "37.5, 38.5, 41, 42")
TH = ask_number("Flag threshold", 0.4, 0, 1)
SEEDS = int(ask_number("Seeds (bootstrap samples)", 200, 2))


def trap(x, a, b, c, d):
    return max(0.0, min((x - a) / (b - a), 1.0, (d - x) / (d - c)))


class Fuzzify(ConsaCodelet):               # Understand
    reads, writes = ("reading",), ("mu",)
    def proc(self):
        self.put("mu", trap(self.get("reading"), *FEVER))


class Flag(ConsaCodelet):                  # Apply; the module being ablated is the hedge
    reads, writes = ("mu",), ("flag",)
    def __init__(self, mind, very, **kw):
        super().__init__(mind, **kw); self.very = very
    def calculate_activation(self):
        mu = self.get("mu", 0.0)
        self.activation = mu ** 2 if self.very else mu
    def proc(self):
        self.put("flag", 1)


def build_mind(very):
    m = bloom_mind(["reading", "mu", "flag"])
    m.add(Fuzzify(m), UNDERSTAND)
    m.add(Flag(m, very, threshold=TH), APPLY)
    return m


def accuracy(cases, very):
    m, right = build_mind(very), 0
    for reading, wanted in cases:
        m.write("flag", 0); m.write("reading", float(reading)); m.cycle()
        right += m.read("flag") == wanted
    return right / len(cases)


with_h, without = [], []
for seed in range(SEEDS):
    sample = CASES[np.random.default_rng(seed).integers(0, len(CASES), len(CASES))]
    with_h.append(accuracy(sample, True)); without.append(accuracy(sample, False))
d = np.array(with_h) - np.array(without)
lo, hi = np.percentile(d, [2.5, 97.5])
print(f"accuracy with 'very' {np.mean(with_h):.3f}, without {np.mean(without):.3f}")
print(f"difference {d.mean():+.3f}, 95% interval [{lo:+.3f}, {hi:+.3f}] over {SEEDS} seeds")
