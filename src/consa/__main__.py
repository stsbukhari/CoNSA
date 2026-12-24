"""Command line:  python -m consa check | demo | ask | conceptnet | version

check       verifies the installation and runs a tiny agent (a few seconds, no GPU, no database)
demo        runs the reference agent on a toy table and prints the six Bloom stages
ask         type your own objects and requests; the agent explains each answer
conceptnet  downloads and builds the full English ConceptNet once, for requests in your own words
"""
from __future__ import annotations

import importlib
import platform
import sys


def _ok(msg):
    print(f"  [ok]   {msg}")


def _opt(name, purpose):
    try:
        mod = importlib.import_module(name)
        _ok(f"{name} {getattr(mod, '__version__', '')} (optional: {purpose})")
    except Exception:
        print(f"  [--]   {name} not installed (optional: {purpose})")


def check() -> int:
    import consa
    print(f"CoNSA {consa.__version__} on Python {sys.version.split()[0]} ({platform.system()})")
    if sys.version_info < (3, 10):
        print("  [FAIL] CoNSA needs Python 3.10 or newer")
        return 1
    try:
        import cst_python  # noqa: F401
        _ok("cst_python (CST's Python port) found")
    except Exception as e:
        print(f"  [FAIL] cst_python missing: {e}. Run: pip install cst_python")
        return 1
    from consa import ConsaCodelet, CycleMind

    class Hello(ConsaCodelet):
        writes = ("greeting",)

        def proc(self):
            self.put("greeting", "hello")

    m = CycleMind(["greeting"], stages=["s"])
    m.add(Hello(m), "s")
    m.cycle()
    assert m.read("greeting") == "hello"
    _ok("a codelet ran in a cognitive cycle")
    from consa.robotics import ReferenceAgent, ToyWorld
    from consa.robotics.mini_kb import mini_kb
    out = ReferenceAgent(net=mini_kb()).handle(dict(utterance="I am thirsty"),
                                               ToyWorld([dict(name="cup_1", label="cup")]))
    assert out["decided"] == "cup_1"
    _ok("the reference agent handed over a cup through all six Bloom stages")
    _opt("neo4j", "large semantic network in a Neo4j database")
    _opt("torch", "tiny LLM that learns (pip install consa[llm])")
    print("CoNSA is ready. Next: python -m consa demo, then the tutorials/ notebooks.")
    return 0


def demo() -> int:
    from consa.robotics import ReferenceAgent, ToyWorld
    from consa.robotics.agent import stage_report
    from consa.robotics.mini_kb import mini_kb
    table = [dict(name="cup_1", label="cup", distance_m=0.20, grasp_width_m=0.07, fail=["slipped"]),
             dict(name="book_1", label="book", distance_m=0.18, grasp_width_m=0.03)]
    agent = ReferenceAgent(robot="mybuddy", net=mini_kb())
    for rq in (dict(utterance="I am thirsty", time="evening", wanted="cup"),
               dict(utterance="I am bored", time="evening", wanted="book")):
        out = agent.handle(rq, ToyWorld(table))
        print(f"\n> {rq['utterance']}  ->  {out['decided'] or 'nothing'}  ({out['outcome']})")
        print(stage_report(out))
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cmd = argv[0] if argv else "check"
    if cmd == "version":
        import consa
        print(consa.__version__)
        return 0
    if cmd == "ask":
        from consa.robotics.ask import main as ask_main
        return ask_main(argv[1:])
    if cmd == "conceptnet":
        from consa.representation.semantic.conceptnet import main as cn_main
        return cn_main(argv[1:])
    if cmd in ("check", "demo"):
        return {"check": check, "demo": demo}[cmd]()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
