"""CST basics in CoNSA: memory objects, codelets with activation, a cognitive cycle.

A thermostat-like mind: a sensor codelet reads a (simulated) temperature, a
drive codelet turns it into a drive, a behaviour codelet runs only when the
drive is strong enough. Run:  python examples/01_codelets_and_memories.py
"""
from consa import ConsaCodelet, CycleMind
from consa.support import trace_table


class Sensor(ConsaCodelet):
    reads, writes = ("environment",), ("temperature",)

    def proc(self):
        self.put("temperature", self.get("environment")["temperature"])


class ColdDrive(ConsaCodelet):
    reads, writes = ("temperature",), ("drive",)

    def proc(self):
        t = self.get("temperature")
        self.put("drive", min(1.0, max(0.0, (21.0 - t) / 10.0)))   # 0 at 21 C, 1 at 11 C


class Heat(ConsaCodelet):
    """Runs only when the drive exceeds the threshold (CST activation contract)."""
    reads, writes = ("drive",), ("action",)

    def calculate_activation(self):
        self.activation = self.get("drive", 0.0)

    def proc(self):
        self.put("action", "turn heater on")


mind = CycleMind(["environment", "temperature", "drive", "action"], stages=["sense", "feel", "act"])
mind.add(Sensor(mind), "sense")
mind.add(ColdDrive(mind), "feel")
mind.add(Heat(mind, threshold=0.5), "act")

for t in (20.0, 14.0):
    mind.write("environment", {"temperature": t})
    mind.write("action", None)
    mind.cycle()
    print(f"{t:.0f} C -> drive {mind.read('drive'):.2f}, action: {mind.read('action')}")

print()
print(trace_table(mind))
print("\nworkspace winners:", [w["codelet"] for w in mind.workspace()])
