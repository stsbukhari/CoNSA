"""ReferenceAgent: the CoNSA reference architecture assembled from its codelets.

One request = one cognitive cycle, staged after Bloom's revised taxonomy:

  remember    Perception
  understand  ContextGraph, Reasoner, Deliberation, EpisodicRecall
  apply       Rule, Execution
  analyze     Monitor
  evaluate    Episode
  create      Learning (only when learn=True and a learning model is given)

Every main module can be switched off, so its contribution can be measured.
"""
from __future__ import annotations

from consa.cycle.bloom import ANALYZE, APPLY, BLOOM_STAGES, CREATE, EVALUATE, REMEMBER, UNDERSTAND
from consa.core.entities.cycle_mind import CycleMind
from consa.memory.episodic import EpisodicMemory
from consa.representation.rules.production import explain
from consa.robotics import codelets as C
from consa.robotics.household import household_ontology, robot_frame
from consa.robotics.reasoner import SemanticReasoner


def stage_report(result: dict) -> str:
    """The six Bloom stages of one request, each with what its codelets did."""
    lines = []
    for st, items in result["stages"].items():
        lines.append(f"{st.upper():<11} " + ("; ".join(n for _, n in items) if items else "(nothing ran)"))
    return "\n".join(lines)


class ReferenceAgent:
    def __init__(self, robot: str = "ur5", reasoner=None, net=None, llm=None, llm_gate: float = 0.0,
                 ontology=None, episodic: EpisodicMemory | None = None, procedural=None,
                 use_rules: bool = True, use_frames: bool = True, use_episodic: bool = True,
                 recovery: str = "full", extra_rules=(), act: bool = True, learn: bool = False):
        self.onto = ontology or household_ontology()
        self.robot = robot
        self.reasoner = reasoner or SemanticReasoner()
        self.net, self.llm, self.llm_gate, self.procedural = net, llm, llm_gate, procedural
        self.episodic = episodic if episodic is not None else EpisodicMemory()
        self.use_rules, self.use_frames, self.use_episodic = use_rules, use_frames, use_episodic
        self.recovery, self.extra_rules, self.act, self.learn = recovery, list(extra_rules), act, learn
        self.last_mind: CycleMind | None = None

    def build(self) -> CycleMind:
        m = CycleMind(C.MEMORIES, stages=BLOOM_STAGES)
        m.write("robot", robot_frame(self.onto, self.robot))
        m.write("episodic", self.episodic)
        m.write("facts", set())
        m.write("firings", [])
        m.add(C.PerceptionCodelet(m, self.onto, measure=self.use_frames, net=self.net), REMEMBER)
        m.add(C.ContextGraphCodelet(m, self.net), UNDERSTAND)
        m.add(C.ReasonerCodelet(m, self.reasoner), UNDERSTAND)
        m.add(C.DeliberationCodelet(m, self.llm, threshold=self.llm_gate), UNDERSTAND)
        m.add(C.EpisodicRecallCodelet(m, enabled=self.use_episodic), UNDERSTAND)
        m.add(C.RuleCodelet(m, enabled=self.use_rules, extra=self.extra_rules), APPLY)
        m.add(C.ExecutionCodelet(m, enabled=self.act, procedural=self.procedural), APPLY)
        m.add(C.MonitorCodelet(m, recovery=self.recovery), ANALYZE)
        m.add(C.EpisodeCodelet(m), EVALUATE)
        if self.learn and self.llm is not None:
            m.add(C.LearningCodelet(m, self.llm), CREATE)
        return m

    def handle(self, request: dict, world) -> dict:
        """Run one cognitive cycle for one request. Returns a result record."""
        if not isinstance(request, dict) or "utterance" not in request:
            raise TypeError('request must be a dict with at least an "utterance", e.g. '
                            'dict(utterance="I am thirsty", time="evening")')
        missing = [m for m in ("objects", "perceive", "attempt") if not hasattr(world, m)]
        if missing:
            raise TypeError(f"world is missing {', '.join(missing)}(); use ToyWorld([...]) or see "
                            f"consa.robotics.world.World for what a world must offer.")
        m = self.build()
        m.write("request", request)
        m.write("world", world)
        m.cycle()
        self.last_mind = m
        cands, frames, d = m.read("candidates") or [], m.read("percepts") or {}, m.read("decision")
        decided = None
        if d is not None and d["index"] < len(cands):
            decided = cands[d["index"]]
        o = m.read("outcome")
        sit = m.read("situation")
        return dict(
            decided=decided,
            decided_label=C._label(frames[decided]) if decided else None,
            decided_by=d["by"] if d else None,
            outcome=o["status"] if o else ("abstained" if decided is None else "not_executed"),
            attempts=o["attempts"] if o else 0,
            explanation=explain(m.read("firings") or []),
            situation=sit.linear_form() if sit is not None else "",
            workspace=" > ".join(w["codelet"] for w in m.workspace()),
            llm=m.read("llm_info"),
            plan=m.read("plan").name if m.read("plan") is not None else None,
            learning=m.read("learning"),
            stages={st: [(c, n) for s2, c, n in m.notes if s2 == st] for st in m.stages},
            unknown_words=m.read("unknown_words") or [],
            ignored_negation=C.negations(request["utterance"]),
            new_objects=sorted({f[2] for f in (m.read("facts") or set()) if f[0] == "unknown_class"}),
        )
