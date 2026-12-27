"""CST basics in CoNSA: memory objects, codelets with activation, a cognitive cycle.

A thermostat-like mind: a sensor codelet reads a temperature, a drive codelet
turns it into a drive, a behaviour codelet runs only when the drive is strong
enough. You give the temperatures and the settings (comfort temperature, how
fast the drive grows, the threshold). Run:  python examples/01_codelets_and_memories.py
"""
from consa import ConsaCodelet, CycleMind
from consa.support import ask_number, ask_numbers, ask_text, trace_table

comfort = ask_number("Comfortable temperature (C)", example=21)
span = ask_number("How many degrees below that is the cold drive at its maximum?", example=10, low=0.1)
threshold = ask_number("Drive (0 to 1) from which the heater turns on", example=0.5, low=0, high=1)
temperatures = ask_numbers("Temperatures to try (C)", example="20, 14")
action = ask_text("What should the robot do when it is too cold?", example="turn the heater on")


class Sensor(ConsaCodelet):
    reads, writes = ("environment",), ("temperature",)

    def proc(self):
        self.put("temperature", self.get("environment")["temperature"])


class ColdDrive(ConsaCodelet):
    reads, writes = ("temperature",), ("drive",)

    def proc(self):
        t = self.get("temperature")
        self.put("drive", min(1.0, max(0.0, (comfort - t) / span)))   # 0 at comfort, 1 at comfort - span


class Heat(ConsaCodelet):
    """Runs only when the drive exceeds the threshold (CST activation contract)."""
    reads, writes = ("drive", "cold_action"), ("action",)

    def calculate_activation(self):
        self.activation = self.get("drive", 0.0)

    def proc(self):
        self.put("action", self.get("cold_action"))   # the action you named, read from memory


mind = CycleMind(["environment", "temperature", "drive", "cold_action", "action"], stages=["sense", "feel", "act"])
mind.add(Sensor(mind), "sense")
mind.add(ColdDrive(mind), "feel")
mind.add(Heat(mind, threshold=threshold), "act")

mind.write("cold_action", action)
for t in temperatures:
    mind.write("environment", {"temperature": t})
    mind.write("action", None)
    mind.cycle()
    print(f"{t:.0f} C -> drive {mind.read('drive'):.2f}, action: {mind.read('action')}")

print()
print(trace_table(mind))
print("\nworkspace winners:", [w["codelet"] for w in mind.workspace()])
