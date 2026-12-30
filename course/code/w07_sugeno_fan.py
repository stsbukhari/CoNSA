"""Week 7 · A Sugeno fuzzy fan controller inside a CoNSA mind.

Run it:   python w07_sugeno_fan.py
Each rule is "IF temperature is near CENTRE (triangle of half-width WIDTH) THEN speed = a + b*t".
Understand computes rule strengths; Apply takes the weighted average of the rule outputs.
"""
from consa import ConsaCodelet
from consa.cycle import bloom_mind, UNDERSTAND, APPLY
from consa.support import ask_number, ask_text

text = ask_text("Rules as 'centre width a b' separated by ';'", "20 8 0 2; 30 8 10 2")
RULES = [tuple(map(float, r.split())) for r in text.split(";") if r.strip()]


def tri(x, c, w):
    return max(0.0, 1 - abs(x - c) / w)


class Strengths(ConsaCodelet):             # Understand
    reads, writes = ("temp",), ("w",)
    def proc(self):
        self.put("w", [tri(self.get("temp"), c, w) for c, w, a, b in RULES])


class FanSpeed(ConsaCodelet):              # Apply: Sugeno weighted average
    reads, writes = ("w", "temp"), ("speed",)
    def proc(self):
        w, t = self.get("w"), self.get("temp")
        f = [a + b * t for c, wd, a, b in RULES]
        if sum(w) == 0:
            self.put("speed", None)        # no rule covers this temperature
        else:
            self.put("speed", sum(wi * fi for wi, fi in zip(w, f)) / sum(w))


m = bloom_mind(["temp", "w", "speed"])
m.add(Strengths(m), UNDERSTAND)
m.add(FanSpeed(m), APPLY)
m.write("temp", ask_number("Room temperature (deg C)", 24))
m.cycle()
print("rule strengths:", [round(x, 3) for x in m.read("w")], "| fan speed:", m.read("speed"))
