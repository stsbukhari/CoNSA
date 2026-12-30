"""Week 1 · A greenhouse vent as a CoNSA mind (Remember, then Apply).

Run it:   python w01_greenhouse_vent.py
Every number and word comes from you: type your answer, or press Enter for the example.
CONSA_EXAMPLES=1 runs it with all the example answers. Made-up setting, not a real greenhouse.
"""
from consa import ConsaCodelet
from consa.cycle import bloom_mind, REMEMBER, APPLY
from consa.support import ask_number, ask_text

LOW = ask_number("Humidity (%) where the vent starts to open", 60, 0, 100)
HIGH = ask_number("Humidity (%) where it is fully open", 90, LOW + 1, 100)
TH = ask_number("Activation threshold of the Vent codelet (0 to 1)", 0.5, 0, 1)
ACTION = ask_text("What should the vent do when it fires?", "open the roof vent")


class Sense(ConsaCodelet):                 # Remember: copy the sensor reading into memory
    reads, writes = ("sensor",), ("humidity",)
    def proc(self):
        self.put("humidity", self.get("sensor"))


class Vent(ConsaCodelet):                  # Apply: act only when activation passes the threshold
    reads, writes = ("humidity",), ("vent",)
    def calculate_activation(self):
        h = (self.get("humidity", LOW) - LOW) / (HIGH - LOW)
        self.activation = min(1.0, max(0.0, h))
    def proc(self):
        self.put("vent", ACTION)


m = bloom_mind(["sensor", "humidity", "vent"])
m.add(Sense(m), REMEMBER)
m.add(Vent(m, threshold=TH), APPLY)
m.write("sensor", ask_number("Humidity reading now (%)", 75, 0, 100))
m.cycle()
print("vent:", m.read("vent"))
print("workspace (winner of each stage):", m.workspace())
