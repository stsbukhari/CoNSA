"""Features CST offers that cst_python 0.3.0 lacks or that CoNSA adds."""
import json
import urllib.request

from consa import ConsaCodelet, CycleMind
from consa.attention import AttentionCodelet, bottom_up, top_down
from consa.behavior import BehaviorNetwork, BehaviorNetworkCodelet, Competence
from consa.core.entities import MemoryContainer, Policy
from consa.io import serve
from consa.learning import QLearning
from consa.motivational import PAD, AppraisalCodelet, Drive, GoalCodelet, MoodCodelet, MotivationalCodelet, appraise
from consa.support import to_dot, to_mermaid


# ----------------------------------------------------------------- containers
def test_container_policies():
    c = MemoryContainer("action", Policy.MAX, seed=1)
    c.set_info("left", 0.3, "avoid")
    c.set_info("right", 0.8, "seek")
    assert c.get_info() == "right" and c.get_evaluation() == 0.8
    c.policy = Policy.MIN
    assert c.get_info() == "left"
    c.policy = Policy.ITERATE
    assert [c.get_info() for _ in range(3)] == ["left", "right", "left"]
    c.policy = Policy.RANDOM_PROPORTIONAL
    picks = [c.get_info() for _ in range(400)]
    assert 0.6 < picks.count("right") / 400 < 0.85            # 0.8 / 1.1 = 0.73
    c.policy = Policy.RANDOM_FLAT_STABLE
    first = c.get_info()
    assert all(c.get_info() == first for _ in range(20))
    assert MemoryContainer("empty").get_info() is None


def test_codelets_write_their_own_member_of_a_container():
    class Propose(ConsaCodelet):
        writes = ("action",)

        def __init__(self, mind, name, value, ev):
            super().__init__(mind, name=name)
            self.value, self.ev = value, ev

        def proc(self):
            self.put("action", self.value, evaluation=self.ev)

    m = CycleMind(stages=["propose"])
    m.create_container("action", Policy.MAX)
    m.add(Propose(m, "avoid", "left", 0.4), "propose")
    m.add(Propose(m, "seek", "right", 0.9), "propose")
    m.cycle()
    assert m.read("action") == "right" and len(m.containers["action"]) == 2


# ---------------------------------------------------------------- scheduling
def test_stage_every_k_cycles_and_run_until():
    class Count(ConsaCodelet):
        writes = ("n",)

        def proc(self):
            self.put("n", (self.get("n") or 0) + 1)

    m = CycleMind(["n"], stages=["awake"])
    m.add(Count(m, name="sleep_count"), "sleep", every=5)
    assert m.run(12) == 12 and m.read("n") == 2              # cycles 5 and 10
    assert m.run(100, until=lambda mm: mm.read("n") == 3) == 3


# ---------------------------------------------------------------- motivation
def test_drives_goals_emotion_mood():
    m = CycleMind(["battery", "drives", "goal", "event", "emotion", "mood"],
                  stages=["motivate", "decide", "feel"])
    energy = Drive("energy", priority=1.0, urgency_threshold=0.7, goal="recharge")
    social = Drive("social", priority=0.5, goal="greet someone")
    m.add(MotivationalCodelet(m, energy, ("battery",), lambda b: 1 - b), "motivate")
    m.add(MotivationalCodelet(m, social, ("battery",), lambda b: 0.6), "motivate")
    m.add(GoalCodelet(m), "decide")
    m.add(AppraisalCodelet(m), "feel")
    m.add(MoodCodelet(m, rate=0.5, gain=0.5), "feel")
    m.write("battery", 0.9)
    m.cycle()
    assert m.read("goal").name == "greet someone"             # 0.3 social > 0.1 energy
    m.write("battery", 0.2)
    m.cycle()
    g = m.read("goal")
    assert g.name == "recharge" and energy.urgent and g.idea().category == "Goal"
    m.write("event", dict(goal_congruence=-1.0, novelty=0.8, coping=0.2))
    m.cycle()
    assert m.read("emotion").label() == "anxious" and m.read("mood").pleasure < 0
    assert energy.emotional_distortion > 0                     # bad mood raises urgency
    assert appraise(1.0, 0.0, 1.0).label() in ("exuberant", "relaxed") and PAD().label() == "neutral"


# ------------------------------------------------------- behaviour network
def handover_network():
    return BehaviorNetwork([
        Competence("locate", (), {"located"}),
        Competence("approach_person", (), {"person_near"}),
        Competence("grasp", {"located", "hand_empty"}, {"holding"}, {"hand_empty"}),
        Competence("hand_over", {"holding", "person_near"}, {"handed_over", "hand_empty"}, {"holding"}),
        Competence("put_down", {"holding"}, {"hand_empty"}, {"holding"}),
    ])


def test_behavior_network_reaches_goal_without_undoing_it():
    bn, s = handover_network(), {"hand_empty"}
    done = []
    for _ in range(40):
        m = bn.step(s, {"handed_over"})
        if m:
            s = bn.apply(s, m)
            done.append(m.name)
        if "handed_over" in s:
            break
    assert "handed_over" in s
    assert done.index("grasp") < done.index("hand_over") and "put_down" not in done


def test_behavior_network_is_deterministic_and_runs_in_a_mind():
    runs = []
    for _ in range(3):
        bn = handover_network()
        m = CycleMind(["state", "goals", "behavior"], stages=["select"])
        m.add(BehaviorNetworkCodelet(m, bn), "select")
        m.write("state", {"hand_empty"})
        m.write("goals", {"handed_over"})
        m.run(10)
        runs.append(bn.history)
    assert runs[0] == runs[1] == runs[2]


# ------------------------------------------------------------------ attention
def test_attention_bottom_up_top_down_and_inhibition():
    f = {"cup": {"red": 0.1, "size": 0.5}, "ball": {"red": 0.9, "size": 0.5}, "pen": {"red": 0.1, "size": 0.4}}
    assert max(bottom_up(f), key=bottom_up(f).get) == "ball"
    assert max(top_down(f, {"size": 0.4, "red": 0.1}), key=top_down(f, {"size": 0.4, "red": 0.1}).get) == "pen"
    m = CycleMind(["features", "desired", "salience", "focus"], stages=["attend"])
    m.add(AttentionCodelet(m, inhibition=1), "attend")
    m.write("features", f)
    m.cycle()
    first = m.read("focus")
    m.cycle()
    assert first == "ball" and m.read("focus") != first       # inhibition of return


# ----------------------------------------------------------------- Q-learning
def test_qlearning_learns_a_corridor():
    q = QLearning(["L", "R"], alpha=0.5, gamma=0.9, epsilon=0.2, seed=0)
    for _ in range(200):
        s = 0
        for _ in range(20):
            a = q.choose(s)
            s2 = max(0, min(4, s + (1 if a == "R" else -1)))
            q.update(s, a, 1.0 if s2 == 4 else 0.0, s2, terminal=s2 == 4)
            s = s2
            if s == 4:
                break
    assert all(q.best(s) == "R" for s in range(4))


# ------------------------------------------------------------- inspection
def test_rest_view_and_diagrams():
    class W(ConsaCodelet):
        reads, writes = ("x",), ("y",)

        def proc(self):
            self.put("y", self.get("x") + 1)

    m = CycleMind(["x", "y"], stages=["s"])
    m.add(W(m), "s")
    m.write("x", 1)
    m.cycle()
    srv = serve(m, port=0)
    try:
        port = srv.server_address[1]
        root = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/").read())
        mems = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/memories").read())
        trace = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/trace").read())
    finally:
        srv.shutdown()
    assert root["codelets"][0]["name"] == "W" and mems["y"] == 2 and trace[0]["ran"] is True
    assert "m_x --> W" in to_mermaid(m) and '"W" -> "mem:y"' in to_dot(m)


def test_cycle_mind_runs_are_reproducible():
    import importlib.util
    import pathlib
    p = pathlib.Path(__file__).parent.parent / "benchmarks" / "determinism_and_overhead.py"
    spec = importlib.util.spec_from_file_location("bench", p)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    logs = []
    for _ in range(3):
        log = []
        coherent, _ = bench.consa_run(50, log)
        assert coherent == 1.0
        logs.append(log)
    assert logs[0] == logs[1] == logs[2]
