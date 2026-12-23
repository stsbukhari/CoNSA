import json

from consa.language import build_prompt, grounded, parse, target_answer, valid_citation
from consa.learning import ExperienceBuffer, gated_update
from consa.memory import EpisodicMemory, ProceduralMemory, skill, slot_match


def test_episodic_recall_newest_wins():
    m = EpisodicMemory()
    m.store("a", utterance="hi", wanted="cup")
    m.store("b", utterance="hi", wanted="bottle")
    s, e = m.recall({"utterance": "HI"}, slot_match({"utterance": 1.0}, casefold=["utterance"]))
    assert s == 1.0 and e.name == "b"
    s, e = m.recall({"utterance": "hi"}, slot_match({"utterance": 1.0}), where=lambda e: e.slot("wanted") == "cup")
    assert e.name == "a"


def test_procedural_memory():
    p = ProceduralMemory()
    p.add("cup", skill("pick cup", [("approach", "move"), ("close", "grip")]))
    s = p.skills_for("cup")[0]
    assert [c.name for c in s.l] == ["approach", "close"] and s.l[1].links("performs")[0].value.name == "grip"
    assert p.skills_for("book") == []


def test_prompt_parse_and_faithfulness():
    prompt, n = build_prompt("I am thirsty", ["cup", "toy block"], [0.6, 0.3, 0.1],
                             ["thirsty -CausesDesire-> drink ; drink -UsedFor-> cup", "play -UsedFor-> toy_block"])
    assert n == 2 and "[1] play -UsedFor-> toy_block" in prompt
    idx, info = parse('ok {"choice": "Toy_Block", "evidence": ["[1]"], "reason": "x"}', ["cup", "toy block"], n)
    assert idx == 1 and info["faithful"] and valid_citation(info, prompt) is True and grounded(prompt, info) == 1.0
    idx, info = parse('{"choice": "cup", "evidence": [7]}', ["cup", "toy block"], n)
    assert idx == 0 and not info["faithful"] and valid_citation(info, prompt) is False
    idx, info = parse("no json here", ["cup"], n)
    assert idx == 1 and info["choice"] == ""
    assert json.loads(target_answer(prompt, "cup", n))["evidence"] == [0]


def test_gated_update_rolls_back():
    state = {"w": 1}
    r = gated_update(train=lambda d: state.update(w=0), evaluate=lambda h: [state["w"]],
                     snapshot=lambda: dict(state), restore=lambda s: state.update(s), data=list(range(10)))
    assert not r["accepted"] and state["w"] == 1 and r["n_hold"] == 2
    b = ExperienceBuffer(capacity=3, every=2)
    for i in range(4):
        b.add(i)
    assert b.items == [1, 2, 3] and b.ready() and b.fill == 1.0


def _prompt():
    return build_prompt("I am thirsty", ["cup", "book"], [0.5, 0.4, 0.1],
                        ["thirsty -CausesDesire-> drink ; drink -UsedFor-> cup", "read -UsedFor-> book",
                         "play -UsedFor-> ball", "time -RelatedTo-> watch"])


def test_drop_lines_renumbers():
    from consa.language import drop_lines
    p, n = _prompt()
    p2, n2 = drop_lines(p, [0, 2])
    assert n2 == 2 and "[0] read -UsedFor-> book" in p2 and "[1] time -RelatedTo-> watch" in p2 and "cup\n" not in p2


def test_deletion_test_detects_faithful_and_unfaithful_citations():
    from consa.language import deletion_test
    p, n = _prompt()

    def depends(prompt):            # chooses cup only while the cup line is shown, cites it
        has = [l for l in prompt.splitlines() if l.endswith("-> cup")]
        if has:
            i = int(has[0][1:has[0].index("]")])
            return json.dumps({"choice": "cup", "evidence": [i]})
        return json.dumps({"choice": "book", "evidence": []})

    def ignores(prompt):            # always cup, always cites line 0
        return json.dumps({"choice": "cup", "evidence": [0]})

    assert deletion_test(depends, p, ["cup", "book"], n)["faithful"] is True
    r = deletion_test(ignores, p, ["cup", "book"], n)
    assert r["faithful"] is False and not r["changed_when_cited_removed"]
    assert deletion_test(lambda q: json.dumps({"choice": "cup", "evidence": []}), p, ["cup", "book"], n) is None


def test_procedural_memory_loader():
    p = ProceduralMemory(loader=lambda c: [dict(skill=f"wipe {c}", steps=[("wet", None), ("wipe", "rub")])])
    s = p.skills_for("table")[0]
    assert s.name == "wipe table" and [c.name for c in s.l] == ["wet", "wipe"]
