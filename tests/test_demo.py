"""The class demo's data files, and one run on the physics when MuJoCo can draw here."""
import json
import os
import subprocess
import sys

import pytest

DEMO = os.path.join(os.path.dirname(__file__), "..", "demo")
OBJECTS = {"apple", "ball", "banana", "book", "bottle", "can", "cup", "glasses case", "marker", "orange", "pen",
           "phone", "remote", "soap", "sponge", "toy block", "watch"}


def test_prepared_requests_use_known_objects():
    eps = json.load(open(os.path.join(DEMO, "prepared_requests.json"), encoding="utf-8"))
    assert len(eps) >= 10
    for e in eps:
        assert set(e["scene"]) <= OBJECTS and 2 <= len(e["scene"]) <= 6
        assert e["wanted"] is None or e["wanted"] in e["scene"]


def test_household_kb_loads_and_reaches_every_object():
    from consa.representation.semantic import InMemorySemanticNetwork
    rows = []
    for line in open(os.path.join(DEMO, "household_kb.csv"), encoding="utf-8"):
        if line.strip() and not line.startswith("#"):
            s, r, o, w = line.strip().split(",")
            rows.append((s, r, o, float(w)))
    InMemorySemanticNetwork(rows)
    targets = {o for _, _, o, _ in rows} | {s for s, _, _, _ in rows}
    assert {o.replace(" ", "_") for o in OBJECTS} - targets == set()


def test_asset_manifest_is_pinned_and_checksummed():
    rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(DEMO, "assets_manifest.tsv"), encoding="utf-8")
            if l.strip() and not l.startswith("#")]
    assert rows and all(len(r) == 6 and len(r[5]) == 64 for r in rows)
    assert all(len(r[3]) == 40 for r in rows if r[1] == "gh")          # GitHub sources pinned to a commit


def _can_draw():
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    try:
        import mujoco
        r = mujoco.Renderer(mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>"), 32, 32)
        r.close()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _can_draw(), reason="MuJoCo with an OpenGL backend is needed (demo requirements)")
def test_one_request_on_the_physics(tmp_path):
    out = tmp_path / "run.pkl"
    p = subprocess.run([sys.executable, os.path.join(DEMO, "work", "video", "consa_run.py"), "--index", "2",
                        "--quiet", "--out", str(out)], capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    import pickle
    log = pickle.load(open(out, "rb"))
    assert log["result"]["decided"] == "apple" and log["frames"] and log["stages"]


def _demo_agent_choice(utterance, table):
    from consa.representation.semantic import InMemorySemanticNetwork
    from consa.robotics import ReferenceAgent, ToyWorld
    rows = []
    for line in open(os.path.join(DEMO, "household_kb.csv"), encoding="utf-8"):
        if line.strip() and not line.startswith("#"):
            s, r, o, w = line.strip().split(",")
            rows.append((s, r, o, float(w)))
    world = ToyWorld([dict(name=f"{o.replace(' ', '_')}_{i}", label=o, distance_m=0.2, grasp_width_m=0.04)
                      for i, o in enumerate(table)])
    agent = ReferenceAgent(net=InMemorySemanticNetwork(rows), act=False, use_episodic=False)
    return agent.handle(dict(utterance=utterance, time="evening"), world)["decided_label"]


@pytest.mark.parametrize("utterance,table,ok", [
    ("I am hungry.", ["watch", "apple", "pen", "cup"], {"apple"}),
    ("I am hungry.", ["watch", "banana", "orange", "phone"], {"banana", "orange"}),
    ("I am hungry.", ["watch", "pen", "phone"], {None}),           # nothing to eat: abstain
    ("I am thirsty.", ["watch", "book", "bottle"], {"bottle"}),
    ("I am thirsty.", ["watch", "book", "pen"], {None}),
    ("I am cold.", ["cup", "watch", "pen"], {"cup"}),
    ("I am tired.", ["cup", "ball", "book"], {"cup"}),
    ("I am bored.", ["book", "soap", "pen"], {"book"}),
    ("I am bored.", ["soap", "sponge", "pen"], {None}),
    ("Please give me the watch.", ["watch", "cup", "banana"], {"watch"}),
])
def test_everyday_requests_in_the_demo(utterance, table, ok):
    assert _demo_agent_choice(utterance, table) in ok


def test_a_word_naming_its_own_object_is_one_direct_mention():
    from consa.representation.semantic import InMemorySemanticNetwork
    net = InMemorySemanticNetwork([("watch", "RelatedTo", "tv", 1.0), ("time", "RelatedTo", "watch", 1.5)])
    assert net.paths("watch", "watch") == [[("watch", "Same", "watch", 1.0)]]


# ---------------------------------------------------------------- skills and tabletop exercises
SKILLS_DIR = os.path.join(DEMO, "work", "skills")
TASK_ASSETS = os.path.join(DEMO, "work", "sim", "assets", "ycb")


def test_demo_skills_file_is_complete():
    d = json.load(open(os.path.join(SKILLS_DIR, "demo_skills.json"), encoding="utf-8"))
    names = {s["name"] for s in d["skills"]}
    assert names == {"set_the_table", "medicine_tray"}
    ex = json.load(open(os.path.join(SKILLS_DIR, "kr", "consa_skills.json"), encoding="utf-8"))
    assert {s["name"] for s in ex["skills"]} == {"sort_by_category", "sort_by_colour", "match_to_sample",
                                                  "finished_box", "follow_order"}
    for s in d["skills"]:
        for st in s["steps"]:
            assert st["do"] in d["primitives"] or st["do"] == "put", st


def _have_task_assets():
    return all(os.path.exists(os.path.join(TASK_ASSETS, k, "asset.json")) for k in ("strawberry", "cup", "glass", "pill_box"))


@pytest.mark.skipif(not (_can_draw() and _have_task_assets()),
                    reason="needs MuJoCo drawing and the task objects (python demo/get_assets.py --tasks)")
@pytest.mark.parametrize("cmd", [["skill_run.py", "--skill", "set_the_table", "--robot", "ur5"],
                                 ["skill_run.py", "--skill", "medicine_tray", "--robot", "baxter"],
                                 ["ex_run.py", "--exercise", "sort_by_category", "--robot", "ur5"]])
def test_skill_and_exercise_on_the_physics(tmp_path, cmd):
    import pickle
    out = str(tmp_path / "run.pkl")
    subprocess.run([sys.executable, os.path.join(SKILLS_DIR, cmd[0]), *cmd[1:], "--seed", "0", "--out", out, "--quiet"],
                   check=True, timeout=600)
    L = pickle.load(open(out, "rb"))
    assert L["complete"], L["status"]
