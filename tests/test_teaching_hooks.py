import pytest

from consa import ConsaCodelet, CycleMind
from consa.errors import CodeletError, UnknownNameError
from consa.learning import CountingLearner
from consa.robotics import ReferenceAgent, ToyWorld, household_ontology
from consa.robotics.agent import stage_report
from consa.robotics.dataset import FEATURES, features, generate
from consa.robotics.mini_kb import mini_kb


def test_household_frames_have_physical_slots():
    onto = household_ontology()
    for lab in ("cup", "sponge", "book"):
        c = onto[lab]
        assert 0 <= c.slot("fragility") <= 1 and c.slot("friction") > 0 and c.slot("typical_mass_kg") > 0


def test_grasp_model_bands_and_determinism():
    w = ToyWorld([dict(name="cup_1", label="cup")])
    r = w.grasp("cup_1", force_N=5, seed=3)
    assert r == w.grasp("cup_1", force_N=5, seed=3)                     # deterministic by seed
    assert r["status"] == "success" and r["required_force_N"] < 5 < r["crush_force_N"]
    assert w.grasp("cup_1", force_N=0.5)["status"] == "slip"
    assert w.grasp("cup_1", force_N=50)["status"] == "crush"            # cups are fragile
    assert w.grasp("cup_1", force_N=5, open_width_m=0.06)["status"] == "miss"
    mid = (r["required_force_N"] + r["crush_force_N"]) / 2
    assert w.grasp("cup_1", force_N=mid, seed=3)["quality"] > 0.99
    tough = ToyWorld([dict(name="ball_1", label="ball")])
    assert tough.grasp("ball_1", force_N=50)["status"] == "success"     # a ball is not fragile


def test_dataset_generation_and_features():
    data = generate(20, seed=0)
    assert data == generate(20, seed=0) and len(data) == 20
    a = ReferenceAgent(net=mini_kb())
    for rq, table in data:
        X, y, names = features(a, rq, ToyWorld(table))
        assert len(X) == len(names) == 4 and all(len(row) == len(FEATURES) for row in X)
        assert names[y].startswith(rq["wanted"].replace(" ", "_"))


def test_stage_report_names_all_six_stages():
    out = ReferenceAgent(net=mini_kb()).handle(dict(utterance="I am thirsty", wanted="cup"),
                                               ToyWorld([dict(name="cup_1", label="cup")]))
    rep = stage_report(out)
    for st in ("REMEMBER", "UNDERSTAND", "APPLY", "ANALYZE", "EVALUATE", "CREATE"):
        assert st in rep
    assert "feedback: the choice was right" in rep


def test_counting_learner_improves_behind_the_gate():
    learner = CountingLearner(every=10)
    agent = ReferenceAgent(net=mini_kb(), llm=learner, use_episodic=False, learn=True)
    rows = [agent.handle(rq, ToyWorld(t))["learning"] for rq, t in generate(40, seed=5)]
    rows = [r for r in rows if r]
    assert len(rows) == 4 and all(set(r) >= {"before", "after", "accepted"} for r in rows)
    assert learner.table                                                 # something was learned


def test_helpful_errors():
    onto = household_ontology()
    with pytest.raises(UnknownNameError, match="Did you mean 'cup'"):
        onto["cupp"]
    with pytest.raises(UnknownNameError, match="ontology class"):
        ToyWorld([dict(name="x", label="mug")], ontology=onto)
    with pytest.raises(ValueError, match="needs a 'name' and a 'label'"):
        ToyWorld([dict(label="cup")])
    with pytest.raises(TypeError, match="utterance"):
        ReferenceAgent().handle("I am thirsty", ToyWorld([]))
    m = CycleMind(["x"], stages=["a"])
    with pytest.raises(TypeError, match="needs the CycleMind"):
        ConsaCodelet(object())

    class NoProc(ConsaCodelet):
        pass

    with pytest.raises(TypeError, match="instance"):
        m.add(NoProc, "a")
    m.add(NoProc(m), "a")
    with pytest.raises(CodeletError, match="NoProc.*has no proc"):
        m.cycle()
    with pytest.raises(UnknownNameError, match="stage"):
        CycleMind(stages=["remember"]).cycle(["remembr"])


def test_experiment_template_runs(tmp_path):
    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location(
        "tpl", os.path.join(os.path.dirname(__file__), "..", "templates", "experiment_template.py"))
    tpl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tpl)
    tpl.SEEDS, tpl.N_REQUESTS = [0, 1], 10
    rows = tpl.main(str(tmp_path / "r.csv"))
    assert len(rows) == 2 * 10 * len(tpl.CONDITIONS) and (tmp_path / "r.csv").exists()


def test_cli_check_and_demo(capsys):
    from consa.__main__ import main
    assert main(["check"]) == 0 and main(["demo"]) == 0
    assert "CoNSA is ready" in capsys.readouterr().out
