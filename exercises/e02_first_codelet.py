"""E02 · Write your first codelet                         level 1 (Understand) · 1 point · tutorials T01, T02

Goal: a codelet `Thirst` that turns the time since the last drink into a decision. It reads three
memories and writes one:

  hours_since_drink   how long ago the person last drank
  full_after          after how many hours thirst is at its maximum (a setting of the person)
  drink_level         from what thirst level (0 to 1) the robot should offer a drink (a setting)
  thirsty             written by the codelet: True or False

  * calculate_activation(): thirst = hours_since_drink / full_after, but never more than 1.0
    (so 0 hours gives 0.0 and the codelet does not run)
  * proc(): write True to "thirsty" when the activation is at least drink_level, otherwise False

Then `build_mind(hours, full_after, drink_level)` makes a CycleMind with the four memories, writes
the three inputs, and adds a Thirst codelet to the stage "remember".

No number belongs in your code: every value arrives through memory. The checker draws new
settings and hours each time it runs and works out the right answer from them.

Hints: self.get(name, default), self.put(name, value), mind.write(name, value), mind.add(codelet, stage).
Check your work:  python exercises/check.py e02      Try your own values: python exercises/e02_first_codelet.py
"""
from consa.core.entities import ConsaCodelet, CycleMind


class Thirst(ConsaCodelet):
    reads, writes = ("hours_since_drink", "full_after", "drink_level"), ("thirsty",)

    def calculate_activation(self):
        raise NotImplementedError("TODO: set self.activation")

    def proc(self):
        raise NotImplementedError("TODO: write 'thirsty'")


def build_mind(hours, full_after, drink_level):
    """A mind with the three inputs in memory and a Thirst codelet in stage 'remember'."""
    raise NotImplementedError("TODO")


if __name__ == "__main__":
    from consa.support import ask_number
    full = ask_number("After how many hours is someone completely thirsty?", example=6, low=0.1)
    level = ask_number("From what thirst level (0 to 1) should the robot offer a drink?", example=0.5, low=0, high=1)
    hours = ask_number("Hours since the last drink", example=4, low=0)
    mind = build_mind(hours, full, level)
    mind.cycle()
    print("thirst", mind.in_stage("remember")[0].activation, "-> thirsty:", mind.read("thirsty"))
