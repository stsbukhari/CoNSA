"""Week 13 · Which words need review? ACT-R base-level activation in a CoNSA mind.

Run it:   python w13_vocabulary_actr.py
data/review_log.csv (made up) records how many seconds ago each word was seen.
Base level B = ln( sum over past views of (time since view)^(-d) ) (Anderson et al., 2004).
Remember computes B for every word; Evaluate lists the words whose B falls below tau.
"""
import csv, math
from collections import defaultdict
from pathlib import Path
from consa import ConsaCodelet
from consa.cycle import bloom_mind, REMEMBER, EVALUATE
from consa.support import ask_number, ask_text

HERE = Path(__file__).parent
log = defaultdict(list)
for word, ago in list(csv.reader(open(HERE / ask_text("Review log", "data/review_log.csv"))))[1:]:
    log[word].append(float(ago))
D = ask_number("Decay d", 0.5, 0)
TAU = ask_number("Review words whose activation is below tau", -3.0)


def base_level(ages):
    return math.log(sum(a ** -D for a in ages))


class Recall(ConsaCodelet):                # Remember
    reads, writes = ("seen",), ("strength",)
    def proc(self):
        self.put("strength", {w: round(base_level(a), 3) for w, a in self.get("seen").items()})


class Review(ConsaCodelet):                # Evaluate
    reads, writes = ("strength",), ("review",)
    def proc(self):
        s = self.get("strength")
        self.put("review", sorted((w for w in s if s[w] < TAU), key=s.get))


m = bloom_mind(["seen", "strength", "review"])
m.add(Recall(m), REMEMBER)
m.add(Review(m), EVALUATE)
m.write("seen", dict(log))
m.cycle()
print("activation:", m.read("strength"))
print("review first:", m.read("review"))
