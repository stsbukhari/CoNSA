"""Student inputs in the tutorials, measured tables and classes for new objects."""
import builtins

from consa.robotics import household_ontology, measured_table
from consa.robotics.household import class_for
from consa.representation.semantic import InMemorySemanticNetwork
from consa.support import ask_choice, ask_list, ask_number, ask_text


def test_typed_answers_are_used(monkeypatch):
    answers = iter(["my hands are sticky", "Soap, towel ,", "abc", "0.4", "maybe", "no"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(answers))
    assert ask_text("q", example="x") == "my hands are sticky"
    assert ask_list("q", example="a, b") == ["soap", "towel"]
    assert ask_number("q", example=1, low=0, high=1) == 0.4          # 'abc' is refused, then 0.4
    assert ask_choice("q", ["yes", "no"]) == "no"                   # 'maybe' is refused


def test_example_is_used_without_a_keyboard(monkeypatch, capsys):
    def no_keyboard(prompt=""):
        raise OSError("no stdin")
    monkeypatch.setattr(builtins, "input", no_keyboard)
    assert ask_list("objects", example="cup, pen") == ["cup", "pen"]
    assert "example answer" in capsys.readouterr().out
    monkeypatch.setenv("CONSA_EXAMPLES", "1")
    assert ask_number("n", example=3) == 3.0


def test_measured_table_for_any_objects():
    t = measured_table(["cup", "kettle", "cup"], seed=4)
    assert [o["name"] for o in t] == ["cup_1", "kettle_1", "cup_2"]
    assert all(0.15 <= o["distance_m"] <= 0.60 for o in t)
    assert "mass_kg" in t[0] and "mass_kg" not in t[1]          # known class vs new object
    assert measured_table(["cup"], seed=4) == measured_table(["cup"], seed=4)


def test_new_object_gets_its_class_from_knowledge():
    net = InMemorySemanticNetwork([("mug", "IsA", "container", 2.0),
                                   ("towel", "IsA", "wash cloth", 1.0), ("ball", "IsA", "wash cloth", 1.0)])
    H = household_ontology()
    assert class_for(H, "cup", net) == "cup"                    # known: unchanged
    assert class_for(H, "mug", net) == "container"              # direct IsA
    assert H.ancestors("mug")[0] == "container"
    assert class_for(H, "towel", net) == "thing"                # a sideways two-step link is not enough
    assert class_for(H, "kettle", None) == "thing"
