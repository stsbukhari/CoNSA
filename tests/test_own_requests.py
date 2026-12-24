"""Requests in your own words and objects the ontology has never seen."""
from consa.representation.semantic import InMemorySemanticNetwork
from consa.robotics import ReferenceAgent, ToyWorld
from consa.robotics.ask import ask
from consa.robotics.mini_kb import mini_kb
from consa.robotics.reasoner import gather_evidence


def test_unknown_object_is_accepted_and_reported():
    r = ReferenceAgent(net=mini_kb()).handle(dict(utterance="I am thirsty"),
                                             ToyWorld([dict(name="kettle_1", label="kettle"), dict(name="cup_1", label="cup")]))
    assert r["decided"] == "cup_1" and r["new_objects"] == ["kettle"]


def test_unknown_object_class_comes_from_isa_knowledge():
    net = InMemorySemanticNetwork([("mango", "IsA", "fruit", 1.0)])
    a = ReferenceAgent(net=net)
    a.handle(dict(utterance="hello"), ToyWorld([dict(name="mango_1", label="mango")]))
    assert a.onto["mango"] in a.onto["fruit"].children() or a.last_mind.read("percepts")["mango_1"].is_a(a.onto["fruit"])


def test_unknown_words_are_reported_not_guessed():
    r = ask("I want to paint", ["cup", "marker"], net=mini_kb(), show=False)
    assert r["unknown_words"] == ["want", "paint"] or "paint" in r["unknown_words"]
    assert r["decided"] is None


def test_three_steps_only_when_no_shorter_path():
    net = InMemorySemanticNetwork([("hungry", "MotivatedByGoal", "eat", 2.0), ("eat", "RelatedTo", "food", 1.0),
                                   ("food", "IsA", "apple", 1.0), ("hungry", "RelatedTo", "x", 1.0), ("x", "RelatedTo", "pen", 1.0)])
    assert gather_evidence(net, "I am hungry", ["apple"]) == []           # default: two steps
    net.hops = 3
    assert [len(p) for _, _, p in gather_evidence(net, "I am hungry", ["apple"])] == [3]
    ev = gather_evidence(net, "I am hungry", ["apple", "pen"])          # a two-step path exists: no three-step ones
    assert all(len(p) <= 2 for _, _, p in ev)


def test_multiword_label_falls_back_to_its_last_word():
    net = InMemorySemanticNetwork([("play", "UsedFor", "block", 1.0)])
    assert gather_evidence(net, "I want to play", ["toy block"])


def test_negation_is_reported_not_silently_used():
    r = ask("I am not thirsty", ["cup", "book"], net=mini_kb(), show=False)
    assert r["ignored_negation"] == ["not"]
