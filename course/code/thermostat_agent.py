"""Weeks 6-10 · A smart-thermostat agent as a CoNSA mind (made-up room model).

Run it:   python thermostat_agent.py
Every 5 simulated minutes the mind runs one Bloom cycle:
  Remember   Sense      the room and outside temperatures -> error = setpoint - room
  Understand Fuzzify    degrees of each term in data/thermostat_terms.csv
  Apply      Heater     zero-order Sugeno: weighted average of the rule powers (a rules file)
  Evaluate   Safety     a crisp rule: above the safety limit the heater is off
The rule powers are what weeks 8-10 tune (GA, CMA-ES, NSGA-II, PSO). Write your own rules
file, or save the best genome you evolved as one, and run it here.
"""
import csv, os
from consa import ConsaCodelet
from consa.cycle import bloom_mind, REMEMBER, UNDERSTAND, APPLY, EVALUATE
from consa.support import ask_number, ask_text
from agentworlds import Room

HERE = os.path.dirname(os.path.abspath(__file__))


def trap(x, a, b, c, d):
    if b <= x <= c: return 1.0
    if x <= a or x >= d: return 0.0
    return (x - a) / (b - a) if x < b else (d - x) / (d - c)


def load_terms(path):
    terms = {}
    for r in csv.DictReader(open(path)):
        terms.setdefault(r["input"], {})[r["term"]] = tuple(float(r[k]) for k in "abcd")
    return terms


def load_rules(path):
    return [(r["error"], r["outside"], float(r["power"])) for r in csv.DictReader(open(path))]


class Sense(ConsaCodelet):                 # Remember
    reads, writes = ("room", "outside", "setpoint"), ("error",)
    def proc(self):
        self.put("error", self.get("setpoint") - self.get("room"))


class Fuzzify(ConsaCodelet):               # Understand
    reads, writes = ("error", "outside", "terms"), ("degrees",)
    def proc(self):
        T, x = self.get("terms"), {"error": self.get("error"), "outside": self.get("outside")}
        self.put("degrees", {(i, t): trap(x[i], *p) for i in T for t, p in T[i].items()})


class Heater(ConsaCodelet):                # Apply: zero-order Sugeno
    reads, writes = ("degrees", "rules"), ("power",)
    def proc(self):
        d = self.get("degrees")
        w = [d[("error", e)] * d[("outside", o)] for e, o, _ in self.get("rules")]
        p = [q for _, _, q in self.get("rules")]
        self.put("power", sum(a * b for a, b in zip(w, p)) / sum(w) if sum(w) else 0.0)


class Safety(ConsaCodelet):                # Evaluate: a crisp rule can veto
    reads, writes = ("room", "limit", "power"), ("power", "vetoes")
    def proc(self):
        if self.get("room") > self.get("limit") and self.get("power") > 0:
            self.put("power", 0.0)
            self.put("vetoes", (self.get("vetoes") or 0) + 1)


def build_mind(terms, rules, setpoint, limit):
    m = bloom_mind(["room", "outside", "setpoint", "limit", "error", "terms", "degrees", "rules", "power", "vetoes"])
    m.add(Sense(m), REMEMBER); m.add(Fuzzify(m), UNDERSTAND); m.add(Heater(m), APPLY); m.add(Safety(m), EVALUATE)
    for k, v in dict(terms=terms, rules=rules, setpoint=setpoint, limit=limit, vetoes=0).items():
        m.write(k, v)
    return m


def as_policy(m):
    """Room.day() calls policy(error, outside); the mind does the work."""
    def policy(error, outside):
        m.write("room", m.read("setpoint") - error); m.write("outside", outside)
        m.cycle()
        return m.read("power")
    return policy


if __name__ == "__main__":
    setpoint = ask_number("Setpoint (deg C)", 21)
    limit = ask_number("Safety limit for the room (deg C)", 26)
    rules_file = ask_text("Rules file", os.path.join(HERE, "data", "thermostat_rules.csv"))
    days = int(ask_number("How many made-up days to run", 5))
    m = build_mind(load_terms(os.path.join(HERE, "data", "thermostat_terms.csv")), load_rules(rules_file), setpoint, limit)
    room = Room(setpoint=setpoint)
    s, comfort, energy = room.score(as_policy(m), range(days))
    print(f"comfort {comfort:.3f} (share of occupied time within {room.band} deg C) | "
          f"energy {energy:.2f} heater-hours per day | safety vetoes {m.read('vetoes')}")
