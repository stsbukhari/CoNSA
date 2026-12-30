"""Week 12 · Checking an answer's citations, in the Evaluate stage of a CoNSA mind.

Run it:   python w12_citation_check.py
A drafting codelet (Understand) answers a question from numbered note lines and cites the
lines it used. A checking codelet (Evaluate) tests that every cited line exists and shares
at least one word with the question. This is a validity check only: passing it does not
show that the cited lines are why the answer was chosen.
The drafter here is a simple word-overlap stand-in, not a language model, so the script
runs on any laptop. In the week 12 lab you swap in the toolkit's TinyLLM.
"""
import re
from pathlib import Path
from consa import ConsaCodelet
from consa.cycle import bloom_mind, UNDERSTAND, EVALUATE
from consa.support import ask_choice, ask_number, ask_text

HERE = Path(__file__).parent
LINES = open(HERE / ask_text("Notes file, one fact per line", "data/notes.txt")).read().splitlines()
TOP = int(ask_number("How many lines may the drafter cite?", 1, 1))
BAD = ask_choice("Make the drafter also cite a line that does not exist, to test the checker?",
                 ["no", "yes"], example="no")
MIN_LEN = int(ask_number("Ignore words shorter than (letters)", 4, 1))
words = lambda s: {w for w in re.findall(r"[a-z]+", s.lower()) if len(w) >= MIN_LEN}


def stand_in_model(question, lines):       # replace with your language model
    score = [len(words(question) & words(l)) for l in lines]
    cites = sorted(range(len(lines)), key=lambda i: -score[i])[:TOP]
    if BAD == "yes":
        cites.append(len(lines) + 3)
    return {"answer": " ".join(lines[i] for i in cites if i < len(lines)), "cites": cites}


class Draft(ConsaCodelet):                 # Understand
    reads, writes = ("question", "lines"), ("draft",)
    def proc(self):
        self.put("draft", stand_in_model(self.get("question"), self.get("lines")))


class CheckCites(ConsaCodelet):            # Evaluate
    reads, writes = ("draft", "lines", "question"), ("valid", "problems")
    def proc(self):
        lines, q = self.get("lines"), words(self.get("question"))
        problems = []
        for c in self.get("draft")["cites"]:
            if not 0 <= c < len(lines):
                problems.append(f"line {c + 1} does not exist")
            elif not q & words(lines[c]):
                problems.append(f"line {c + 1} shares no word with the question")
        self.put("valid", bool(self.get("draft")["cites"]) and not problems)
        self.put("problems", problems)


m = bloom_mind(["question", "lines", "draft", "valid", "problems"])
m.add(Draft(m), UNDERSTAND)
m.add(CheckCites(m), EVALUATE)
m.write("lines", LINES)
m.write("question", ask_text("Your question", "When does the library open?"))
m.cycle()
d = m.read("draft")
print("answer:", d["answer"], "| cites lines", [c + 1 for c in d["cites"]])
print("validity-checked:", m.read("valid"), m.read("problems"))
