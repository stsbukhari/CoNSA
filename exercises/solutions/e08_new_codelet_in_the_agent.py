"""E08 · Add your own codelet to the agent (level 3: Create). Solution."""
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
