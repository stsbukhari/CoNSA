"""E02 · Write your first codelet                         level 1 (Understand) · 1 point · tutorials T01, T02

Goal: a codelet `Thirst` that reads the memory "hours_since_drink" and writes "thirsty".

  * activation: hours / 6, but never more than 1.0 (so 0 hours gives 0.0 and the codelet does not run)
  * proc(): write True to "thirsty" when hours >= 3, otherwise False

Then `build_mind(hours)` makes a CycleMind with the two memories, sets hours_since_drink, and adds a
Thirst codelet to the stage "remember". The checker runs one cycle and reads "thirsty".

Hints: self.get(name, default), self.put(name, value), mind.write(name, value), mind.add(codelet, stage).
Check your work:  python exercises/check.py e02
"""
from consa.core.entities import ConsaCodelet, CycleMind


class Thirst(ConsaCodelet):
    reads, writes = ("hours_since_drink",), ("thirsty",)

    def calculate_activation(self):
        raise NotImplementedError("TODO: set self.activation")

    def proc(self):
        raise NotImplementedError("TODO: write 'thirsty'")


def build_mind(hours):
    """A mind with hours_since_drink = hours and a Thirst codelet in stage 'remember'."""
    raise NotImplementedError("TODO")
