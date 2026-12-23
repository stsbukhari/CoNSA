from consa.representation.conceptualgraph import ConceptualGraph
from consa.representation.idea import LAW, Idea, category, habit
from consa.representation.ontology import Ontology
from consa.representation.rules import explain, forward_chain, rule
from consa.representation.semantic import InMemorySemanticNetwork


def test_idea_slots_and_paths():
    a = Idea("robot", None, "AbstractObject")
    a.add(Idea("gripper", None, "AbstractObject").set("max_opening", 0.085))
    assert a.get("gripper.max_opening").value == 0.085
    assert a.get("gripper.missing") is None
    d = a.to_dict()
    assert d["l"][0]["name"] == "gripper"


def test_category_and_habit_hooks():
    big = category("big", lambda i: 1.0 if i.slot("size", 0) > 5 else 0.0)
    assert big.membership(Idea("x").set("size", 9)) == 1.0
    double = habit("double", lambda v: 2 * v)
    assert double.scope == LAW and double.exec(3) == 6


def test_frame_inheritance_and_override():
    o = Ontology()
    o.cls("container", affordance="drinkable", fragile=True)
    o.cls("bottle", "container", fragile=False)
    b = o.frame("bottle", "b1", mass_kg=0.5)
    assert b.slot("fragile") is False and b.slot("affordance") == "drinkable" and b.slot("mass_kg") == 0.5
    assert b.is_a(o["container"]) and not b.is_a(o.cls("food"))
    assert o.ancestors("bottle") == ["container", "thing"]
    assert set(o.classify(b)) == {"thing", "container", "bottle"}


def test_forward_chaining_to_fixed_point():
    @rule("A", "p -> q")
    def a(ctx):
        return {("q",)} if ("p",) in ctx["facts"] else set()

    @rule("B", "q -> r")
    def b(ctx):
        return {("r", ctx["tag"])} if ("q",) in ctx["facts"] else set()

    facts, firings = forward_chain({("p",)}, [b, a], tag="t")
    assert ("r", "t") in facts
    assert [r for r, _ in firings] == ["A", "B"]
    assert explain(firings) == "A: q; B: r t"


def test_conceptual_graph_linear_form():
    g = ConceptualGraph()
    req, user = g.concept("Request", "hi"), g.concept("Person", "user")
    g.relate(req, "agnt", user)
    assert g.linear_form() == '[Request: "hi"] -> (agnt) -> [Person: user]'
    assert g.triples() == [("Request:hi", "agnt", "Person:user")]
    assert len(g) == 2


def test_semantic_paths():
    n = InMemorySemanticNetwork([("thirsty", "CausesDesire", "drink", 2), ("drink", "UsedFor", "cup", 1),
                                 ("thirsty", "RelatedTo", "cup", 0.2)])
    ps = n.paths("thirsty", "cup")
    assert [len(p) for p in ps] == [2]                  # direct edge below min_weight is dropped
    assert n.path_text(ps[0]) == "thirsty -CausesDesire-> drink ; drink -UsedFor-> cup"
    assert n.paths("Thirsty", "cup", min_weight=0.1)[0][0][1] == "RelatedTo"
