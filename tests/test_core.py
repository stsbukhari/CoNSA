from consa import ConsaCodelet, CycleMind
from consa.consciousness import threshold_policy


class Writer(ConsaCodelet):
    reads, writes = ("x",), ("y",)

    def proc(self):
        self.put("y", self.get("x") * 2)


class Gated(ConsaCodelet):
    reads, writes = ("y",), ("z",)

    def calculate_activation(self):
        self.activation = min(1.0, self.get("y", 0) / 10)

    def proc(self):
        self.put("z", "ran")


def make():
    m = CycleMind(["x", "y", "z"], stages=["a", "b"])
    m.add(Writer(m), "a")
    m.add(Gated(m, threshold=0.5), "b")
    return m


def test_unset_memory_reads_none():
    m = CycleMind(["x"])
    assert m.read("x") is None


def test_cycle_order_and_threshold():
    m = make()
    m.write("x", 1)
    m.cycle()
    assert m.read("y") == 2 and m.read("z") is None
    m.write("x", 4)
    m.cycle()
    assert m.read("z") == "ran"
    assert [t[1] for t in m.trace] == ["Writer", "Gated", "Writer", "Gated"]
    assert [t[3] for t in m.trace] == [True, False, True, True]
    assert m.cycles == 2


def test_workspace_max_policy():
    m = make()
    m.write("x", 4)
    m.cycle()
    ws = m.workspace()
    assert [w["codelet"] for w in ws] == ["Writer", "Gated"]
    assert ws[0]["content"] == {"y": 8}
    assert ws[1]["stage"] == "b"


def test_threshold_policy_blocks_weak_winner():
    m = CycleMind(["x", "y", "z"], stages=["a", "b"], policy=threshold_policy(1.1))
    m.add(Writer(m), "a")
    m.write("x", 1)
    m.cycle()
    assert m.workspace() == []


def test_codelets_registered_in_cst_mind():
    m = make()
    assert len(m.mind.code_rack.all_codelets) == 2
    assert set(m.mind.codelet_groups) >= {"a", "b"}


def test_workspace_broadcast_reaches_a_reader():
    """The broadcast matters only for a codelet that reads 'workspace'."""
    class Alarm(ConsaCodelet):
        reads, writes = ("x",), ("alarm",)

        def calculate_activation(self):
            self.activation = 0.9 if self.get("x", 0) > 5 else 0.0

        def proc(self):
            self.put("alarm", True)

    class Listener(ConsaCodelet):
        reads, writes = ("workspace",), ("reaction",)

        def proc(self):
            ws = self.get("workspace", [])
            self.put("reaction", "stop" if ws and ws[-1]["codelet"] == "Alarm" else "carry on")

    m = CycleMind(["x", "alarm", "reaction"], stages=["sense", "react"])
    m.add(Alarm(m), "sense")
    m.add(Listener(m), "react")
    m.write("x", 1)
    m.cycle()
    assert m.read("reaction") == "carry on"
    m.write("x", 9)
    m.cycle()
    assert m.read("reaction") == "stop"
