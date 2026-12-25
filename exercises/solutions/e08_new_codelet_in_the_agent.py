"""E08 · Add your own codelet to the agent                 level 3 (Create) · 3 points · tutorials T08, T09

Extend the reference agent with a SummaryCodelet in the Evaluate stage. It writes one sentence
to a new memory "summary":
  * when something was chosen: name the object's label and the outcome status,
    for example "I chose the <label>; result: <status>."
  * when nothing was chosen: a sentence that says so.

It reads "decision" ({"index": i, ...}, an index into "candidates"), "candidates" (object names),
"percepts" ({name: frame}) and "outcome" ({"status": ...}, or None if nothing was tried).
Object names look like "<label>_1" (spaces become underscores); the label is the part before the
last underscore. The checker runs new requests and tables each time.

Then SummaryAgent subclasses ReferenceAgent and overrides build(): call super().build() and add
your codelet with mind.add(SummaryCodelet(mind), EVALUATE). Do not change any other codelet.

Check your work:  python exercises/check.py e08
"""
from consa.core.entities import ConsaCodelet
from consa.cycle.bloom import EVALUATE
from consa.robotics import ReferenceAgent


class SummaryCodelet(ConsaCodelet):
    reads, writes = ("decision", "candidates", "percepts", "outcome"), ("summary",)

    def proc(self):
        d, cands = self.get("decision"), self.get("candidates", [])
        if d is None or d["index"] >= len(cands):
            text = "I handed over nothing this time."
        else:
            name = cands[d["index"]]
            label = name.rsplit("_", 1)[0].replace("_", " ")
            o = self.get("outcome")
            text = f"I chose the {label}; result: {o['status'] if o else 'not executed'}."
        self.put("summary", text)
        self.note = text


class SummaryAgent(ReferenceAgent):
    def build(self):
        mind = super().build()
        mind.add(SummaryCodelet(mind), EVALUATE)
        return mind
