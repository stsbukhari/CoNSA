"""E02 · Write your first codelet (level 1: Understand). Solution."""
from consa.core.entities import ConsaCodelet, CycleMind


class Thirst(ConsaCodelet):
    reads, writes = ("hours_since_drink",), ("thirsty",)

    def calculate_activation(self):
        hours = self.get("hours_since_drink", 0)
        self.activation = min(1.0, hours / 6)

    def proc(self):
        self.put("thirsty", self.get("hours_since_drink") >= 3)


def build_mind(hours):
    """A mind with the memory hours_since_drink set to `hours` and Thirst in stage 'remember'."""
    mind = CycleMind(["hours_since_drink", "thirsty"])
    mind.write("hours_since_drink", hours)
    mind.add(Thirst(mind), "remember")
    return mind
