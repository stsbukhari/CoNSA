"""Week 9 · Which cars are worth a look? A Pareto front in the Evaluate stage of a CoNSA mind.

Run it:   python w09_car_pareto.py
data/cars.csv (made up) has one row per car and one column per objective. For each column
you say whether lower or higher is better. A car is on the front if no other car is at
least as good on every objective and better on one.
"""
import csv
from pathlib import Path
from consa import ConsaCodelet
from consa.cycle import bloom_mind, REMEMBER, EVALUATE
from consa.support import ask_choice, ask_text

HERE = Path(__file__).parent
FILE = HERE / ask_text("Options file", "data/cars.csv")
header = next(csv.reader(open(FILE)))
SIGN = [1 if ask_choice(f"For '{col}', which is better?", ["lower", "higher"]) == "lower" else -1
        for col in header[1:]]


def dominates(a, b):                       # a is no worse everywhere and better somewhere
    return all(x <= y for x, y in zip(a, b)) and a != b


class Read(ConsaCodelet):                  # Remember
    reads, writes = ("file",), ("options",)
    def proc(self):
        rows = list(csv.reader(open(self.get("file"))))[1:]
        self.put("options", {r[0]: tuple(s * float(v) for s, v in zip(SIGN, r[1:])) for r in rows})


class Front(ConsaCodelet):                 # Evaluate
    reads, writes = ("options",), ("front",)
    def proc(self):
        o = self.get("options")
        self.put("front", [k for k in o if not any(dominates(o[j], o[k]) for j in o)])


m = bloom_mind(["file", "options", "front"])
m.add(Read(m), REMEMBER)
m.add(Front(m), EVALUATE)
m.write("file", FILE)
m.cycle()
print("Pareto front:", m.read("front"))
print("dominated:", [k for k in m.read("options") if k not in m.read("front")])
