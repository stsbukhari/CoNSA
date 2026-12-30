"""Week 6 · Fuzzy fever check with the hedge "very", inside a CoNSA mind.

Run it:   python w06_fever_fuzzy.py
You set the trapezoids (a, b, c, d) for each term. Understand fuzzifies a reading; Apply
flags when the chosen term (optionally "very", which squares it) passes the threshold.
Made-up numbers for teaching, not a medical rule.
"""
from consa import ConsaCodelet
from consa.cycle import bloom_mind, UNDERSTAND, APPLY
from consa.support import ask_choice, ask_number, ask_numbers, ask_text


def trap(x, a, b, c, d):                   # trapezoid membership in [0, 1]
    return max(0.0, min((x - a) / (b - a) if b > a else 1.0, 1.0, (d - x) / (d - c) if d > c else 1.0))


TERMS = {}
for term, example in (("normal", "35, 36, 37, 37.8"), ("fever", "37.5, 38.5, 41, 42")):
    TERMS[ask_text("Name a term", term).lower()] = ask_numbers(f"Trapezoid a, b, c, d for '{term}' (deg C)", example)
WATCH = ask_choice("Which term should raise a flag?", list(TERMS), example=list(TERMS)[-1])
HEDGE = ask_choice("Hedge", ["very", "none"], example="very")
TH = ask_number("Flag when the (hedged) membership is at least", 0.4, 0, 1)
ACTION = ask_text("What should the mind do then?", "call the nurse")


class Fuzzify(ConsaCodelet):               # Understand
    reads, writes = ("reading",), ("mu",)
    def proc(self):
        x = self.get("reading")
        self.put("mu", {t: round(trap(x, *p), 3) for t, p in TERMS.items()})


class Flag(ConsaCodelet):                  # Apply
    reads, writes = ("mu",), ("flag",)
    def calculate_activation(self):
        mu = self.get("mu", {}).get(WATCH, 0.0)
        self.activation = mu ** 2 if HEDGE == "very" else mu
    def proc(self):
        self.put("flag", ACTION)


m = bloom_mind(["reading", "mu", "flag"])
m.add(Fuzzify(m), UNDERSTAND)
m.add(Flag(m, threshold=TH), APPLY)
m.write("reading", ask_number("Temperature reading (deg C)", 38.2))
m.cycle()
print("memberships:", m.read("mu"), "| flag:", m.read("flag"))
