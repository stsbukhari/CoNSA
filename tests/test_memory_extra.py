from consa.memory import EpisodicMemory, SpatialMemory, WorkingMemory
from consa.representation.idea import Idea, dump_ideas, load_ideas
from consa.robotics import household_ontology


def test_working_memory_capacity_decay_rehearsal():
    wm = WorkingMemory(capacity=3, decay=0.5, floor=0.2)
    for k in "abcd":
        wm.put(k, k.upper())
    assert len(wm) == 3 and "a" not in wm
    wm.tick()
    assert wm.get("b") == "B"                   # rehearsed back to 1.0
    gone = wm.tick() + wm.tick()
    assert "c" in gone and "d" in gone and "b" not in gone


def test_spatial_memory():
    sm = SpatialMemory(max_age=2)
    sm.observe("cup_1", (0.2, 0.1), "cup")
    sm.observe("book_1", (0.5, 0.5), "book")
    assert sm.near((0.0, 0.0), 0.3) == ["cup_1"]
    sm.tick(3)
    assert sm.where("cup_1") == ((0.2, 0.1), False) and set(sm.stale()) == {"cup_1", "book_1"}
    assert sm.where("pen") is None


def test_idea_graph_roundtrip_with_shared_nodes_and_cycles(tmp_path):
    a, b = Idea("a", 1), Idea("b", "x", "AbstractObject", 2, 0.5)
    a.link("next", b)
    b.link("back", a)                               # cycle
    shared = Idea("shared", [1, 2])
    a.add(shared)
    b.add(shared)
    ra, rb = load_ideas(dump_ideas([a, b]))
    assert ra.links("next")[0].value is rb and rb.links("back")[0].value is ra
    assert ra.get("shared") is rb.get("shared") and rb.belief == 0.5 and rb.scope == 2


def test_episodic_memory_save_load_and_frames(tmp_path):
    onto = household_ontology()
    m = EpisodicMemory()
    e = m.store("ep1", onto.frame("cup", "cup_1", mass_kg=0.2), utterance="I am thirsty", wanted="cup")
    p = tmp_path / "episodes.json"
    m.save(str(p))
    m2 = EpisodicMemory.load(str(p))
    e2 = m2.episodes[0]
    assert e2.slot("wanted") == "cup" and e2.l[0].slot("mass_kg") == 0.2
    # class Ideas carry a Category (code): stored by name, structure kept
    assert e2.l[0].links("is_a")[0].value.name == "cup" and e2.l[0].slot("fragile") is True
