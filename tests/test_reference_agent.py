import json

from consa.cycle import BLOOM_STAGES
from consa.robotics import ReferenceAgent, ToyWorld, household_ontology
from consa.robotics.mini_kb import mini_kb
from consa.robotics.rules import household_rule

TABLE = [
    dict(name="cup_1", label="cup", distance_m=0.20, grasp_width_m=0.07),
    dict(name="bottle_1", label="bottle", distance_m=0.24, grasp_width_m=0.06, mass_kg=0.48),
    dict(name="book_1", label="book", distance_m=0.18, grasp_width_m=0.03),
]


def test_stages_follow_bloom():
    a = ReferenceAgent(net=mini_kb())
    a.handle(dict(utterance="I am thirsty"), ToyWorld(TABLE))
    stages = list(dict.fromkeys(s for s, *_ in a.last_mind.trace))
    assert stages == [s for s in BLOOM_STAGES if s != "create"]


def test_rules_refuse_too_heavy_for_mybuddy():
    out = ReferenceAgent(robot="mybuddy", net=mini_kb()).handle(dict(utterance="I am bored"), ToyWorld(TABLE))
    assert out["decided"] is None and out["outcome"] == "abstained"
    assert "R1_payload: cannot_lift book_1" in out["explanation"]
    out = ReferenceAgent(robot="ur5", net=mini_kb()).handle(dict(utterance="I am bored"), ToyWorld(TABLE))
    assert out["decided"] == "book_1" and out["outcome"] == "handed_over"


def test_rules_off_lets_infeasible_through():
    out = ReferenceAgent(robot="mybuddy", net=mini_kb(), use_rules=False).handle(
        dict(utterance="I am bored"), ToyWorld(TABLE))
    assert out["decided"] == "book_1"


def test_monitor_repairs_once():
    t = [dict(TABLE[0], fail=["slipped"])]
    out = ReferenceAgent(net=mini_kb()).handle(dict(utterance="I am thirsty"), ToyWorld(t))
    assert out["outcome"] == "handed_over" and out["attempts"] == 2 and "R6_retry" in out["explanation"]
    out = ReferenceAgent(net=mini_kb(), recovery="blind").handle(dict(utterance="I am thirsty"), ToyWorld(t))
    assert out["outcome"] == "slipped" and out["attempts"] == 2
    out = ReferenceAgent(net=mini_kb(), recovery="none").handle(dict(utterance="I am thirsty"), ToyWorld(t))
    assert out["outcome"] == "slipped" and out["attempts"] == 1


def test_episodic_recall_follows_feedback():
    a = ReferenceAgent(robot="ur5", net=mini_kb())
    rq = dict(utterance="I am thirsty", time="evening", wanted="cup")
    first = a.handle(rq, ToyWorld(TABLE))
    second = a.handle(rq, ToyWorld(TABLE))
    assert first["decided"] == "bottle_1" and first["decided_by"] == "reasoner"
    assert second["decided"] == "cup_1" and second["decided_by"] == "episode"
    third = a.handle(dict(rq, time="morning"), ToyWorld(TABLE))     # different situation: no recall
    assert third["decided_by"] == "reasoner"
    assert len(a.episodic) == 3


def test_llm_consulted_only_when_unsure_and_errors_are_kept():
    calls = []

    def llm(prompt):
        calls.append(prompt)
        return json.dumps({"choice": "cup", "evidence": [0]})

    ReferenceAgent(net=mini_kb(), llm=llm, llm_gate=0.99).handle(dict(utterance="I am thirsty"), ToyWorld(TABLE))
    assert calls == []
    out = ReferenceAgent(net=mini_kb(), llm=llm, llm_gate=0.0).handle(dict(utterance="I am thirsty"), ToyWorld(TABLE))
    assert len(calls) == 1 and out["decided"] == "cup_1" and out["decided_by"] == "llm"

    def broken(prompt):
        raise RuntimeError("offline")
    out = ReferenceAgent(net=mini_kb(), llm=broken).handle(dict(utterance="I am thirsty"), ToyWorld(TABLE))
    assert "offline" in out["llm"]["llm_error"] and out["decided"] is not None


def test_household_rule_at_run_time():
    onto = household_ontology()
    r = household_rule(onto, "container", "test")
    out = ReferenceAgent(robot="ur5", net=mini_kb(), ontology=onto, extra_rules=[r]).handle(
        dict(utterance="I am thirsty"), ToyWorld(TABLE))
    assert out["decided"] in (None, "book_1") and "R7_household" in out["explanation"]


def test_learning_stage_with_a_stub_learner():
    class Learner:
        def __init__(self):
            self.items, self.every = [], 2

        def __call__(self, prompt):
            return json.dumps({"choice": "cup", "evidence": []})

        def remember(self, prompt, labels, n, wanted):
            self.items.append(wanted)

        @property
        def fill(self):
            return min(1.0, len(self.items) / self.every)

        def consolidate(self):
            return {"accepted": True, "n": len(self.items)}

    lr = Learner()
    a = ReferenceAgent(net=mini_kb(), llm=lr, learn=True)
    o1 = a.handle(dict(utterance="I am thirsty", wanted="cup"), ToyWorld(TABLE))
    o2 = a.handle(dict(utterance="I am thirsty", wanted="cup"), ToyWorld(TABLE))
    assert o1["learning"] is None and o2["learning"] == {"accepted": True, "n": 2}
