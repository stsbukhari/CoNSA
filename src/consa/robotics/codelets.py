"""The CoNSA reference architecture's codelet families.

Memory objects (names) and who writes them:

  request     the request: utterance, time, prev_utterance, last_given, wanted (feedback)   agent
  world       the robot and its table (see consa.robotics.world)                          agent
  robot       robot frame Idea                                                             agent
  percepts    {object name: instance frame Idea}                                           Perception
  candidates  perceived object names, in a fixed order                                     Perception
  situation   ConceptualGraph of the request                                               ContextGraph
  evidence    [(candidate index, weight, path)] from the semantic network                  ContextGraph
  ranking     reasoner output: scores (candidates + none), order, margin                    Reasoner
  decision    {"index": i, "by": who}; index == len(candidates) means none                Reasoner/Deliberation/Recall/Rule
  facts       working memory of the rules                                                  Perception/Rule/Execution/Monitor
  firings     (rule, fact) log = the explanation                                           Rule/Monitor/Recall
  outcome     result of the last attempt                                                   Execution/Monitor
  episodic    EpisodicMemory of this agent (private)                                       Episode
  plan        stored skill followed, if any                                                Execution
  llm_info / llm_prompt / learning                                                         Deliberation/Learning
"""
from __future__ import annotations

from consa.core.entities.consa_codelet import ConsaCodelet
from consa.language import deliberation as D
from consa.memory.episodic import slot_match
from consa.representation.conceptualgraph.conceptual_graph import ConceptualGraph
from consa.representation.rules.production import forward_chain
from consa.representation.semantic.semantic_network import SemanticNetwork
from consa.robotics import rules as R
from consa.robotics.reasoner import content_words, gather_evidence, negations

MEMORIES = ("request", "world", "robot", "percepts", "candidates", "situation", "evidence", "ranking",
            "decision", "facts", "firings", "outcome", "episodic", "plan", "llm_info", "llm_prompt", "learning",
            "unknown_words")


def _label(frame) -> str:
    lk = frame.links("is_a")
    return lk[0].value.name if lk else frame.name


class PerceptionCodelet(ConsaCodelet):
    """Remember: perceive the table; one instance frame per visible object."""
    reads, writes = ("world",), ("percepts", "candidates", "facts")

    def __init__(self, mind, ontology, measure: bool = True, net: SemanticNetwork | None = None):
        super().__init__(mind)
        self.onto, self.measure, self.net = ontology, measure, net

    def new_class(self, label: str) -> str:
        """An object whose class the ontology does not know: add the class, under the first known
        class the semantic network says it is (IsA, up to two steps), or under 'thing'. It has no
        typical slots, so only what the camera measures is known about it."""
        parent, seen, layer = None, {label}, [label]
        for _ in range(2):
            nxt = []
            for c in layer:
                for t, r, _w in (self.net.neighbours(c) if self.net is not None else []):
                    t = t.replace("_", " ")
                    if r == "IsA" and t not in seen:
                        if t in self.onto and t != label:
                            parent = parent or t
                        seen.add(t)
                        nxt.append(t)
            if parent:
                break
            layer = nxt
        parent = parent or self.onto.root.name
        self.onto.cls(label, parent)
        return parent

    def proc(self):
        world, frames, facts, new = self.get("world"), {}, set(), []
        for o in world.objects():
            m = world.perceive(o["name"])
            if m is None:
                continue
            if o["label"] not in self.onto:
                new.append(f"{o['label']} (as a kind of {self.new_class(o['label'])})")
                facts.add(("unknown_class", o["name"], o["label"]))
            frames[o["name"]] = self.onto.frame(o["label"], o["name"], **(m if self.measure else {}))
            facts.add(("perceived", o["name"]))
        self.put("percepts", frames)
        self.put("candidates", list(frames))
        self.put("facts", facts)
        self.note = (f"saw {len(frames)} objects: {', '.join(frames) or 'none'}"
                     + (f"; new to my ontology: {', '.join(new)}" if new else ""))


class ContextGraphCodelet(ConsaCodelet):
    """Understand: the request as a Sowa conceptual graph, plus semantic-network evidence."""
    reads, writes = ("request", "percepts", "candidates"), ("situation", "evidence", "unknown_words")

    def __init__(self, mind, net: SemanticNetwork | None = None):
        super().__init__(mind)
        self.net = net

    def proc(self):
        rq, frames, cands = self.get("request"), self.get("percepts"), self.get("candidates")
        g = ConceptualGraph("situation")
        user, req = g.concept("Person", "user"), g.concept("Request", rq["utterance"])
        g.relate(req, "agnt", user)
        if rq.get("time"):
            g.relate(req, "tme", g.concept("Time", rq["time"]))
        table = g.concept("Table", "workspace")
        prev = None
        if rq.get("prev_utterance"):
            prev = g.concept("Request", rq["prev_utterance"])
            g.relate(req, "succ", prev)
        for name in cands:
            obj = g.concept(_label(frames[name]), name)
            g.relate(obj, "loc", table)
            if rq.get("last_given") and _label(frames[name]) == rq["last_given"]:
                g.relate(obj, "rslt_of", prev if prev is not None else req)
        self.put("situation", g)
        labels = [_label(frames[n]) for n in cands]
        ev = gather_evidence(self.net, rq["utterance"], labels)
        self.put("evidence", ev)
        unknown = [w for w in content_words(rq["utterance"]) if self.net is None or not self.net.has(w)]
        self.put("unknown_words", unknown)
        neg = negations(rq["utterance"])
        self.note = (f"built the situation graph ({len(g)} concepts) and found {len(ev)} knowledge paths"
                     + (f", strongest: {SemanticNetwork.path_text(ev[0][2])}" if ev else "")
                     + (f"; words not in my knowledge: {', '.join(unknown)}" if unknown else "")
                     + (f"; I cannot use negation and ignored: {', '.join(neg)}" if neg else ""))


class ReasonerCodelet(ConsaCodelet):
    """Understand: a reasoner (any callable) scores every candidate and 'none'."""
    reads, writes = ("request", "candidates", "percepts", "evidence"), ("ranking", "decision")

    def __init__(self, mind, reasoner):
        super().__init__(mind)
        self.reasoner = reasoner

    def proc(self):
        cands, frames = self.get("candidates"), self.get("percepts")
        labels = [_label(frames[n]) for n in cands]
        p = [float(x) for x in self.reasoner(self.get("request"), cands, labels, self.get("evidence", []))]
        order = sorted(range(len(p)), key=lambda j: -p[j])
        margin = p[order[0]] - (p[order[1]] if len(order) > 1 else 0.0)
        self.put("ranking", dict(scores=p, order=order, margin=margin))
        self.put("decision", dict(index=order[0], by="reasoner"))
        top = cands[order[0]] if order[0] < len(cands) else "none"
        self.note = f"reasoner ranks {top} first (margin {margin:.2f})"


class DeliberationCodelet(ConsaCodelet):
    """Understand: a language model re-decides when the reasoner is unsure.
    Activation = 1 - margin between the top two options; with threshold t the
    model is consulted only when activation >= t (t = 0 asks every time)."""
    reads, writes = ("ranking", "evidence", "request", "candidates", "percepts"), ("decision", "llm_info", "llm_prompt")

    def __init__(self, mind, llm=None, threshold: float = 0.0, max_lines: int = 12):
        super().__init__(mind, max(threshold, 1e-6))
        self.llm, self.max_lines = llm, max_lines

    def calculate_activation(self):
        r = self.get("ranking")
        self.activation = 0.0 if self.llm is None or r is None else min(1.0, max(0.0, 1.0 - r["margin"]))

    def build_prompt(self):
        return build_prompt(self.get("request"), self.get("candidates"), self.get("percepts"),
                            self.get("ranking"), self.get("evidence", []), self.max_lines)

    def proc(self):
        prompt, n = self.build_prompt()
        self.put("llm_prompt", (prompt, n))
        labels = [_label(self.get("percepts")[c]) for c in self.get("candidates")]
        try:
            idx, info = D.parse(self.llm(prompt), labels, n)
            self.put("decision", dict(index=idx, by="llm"))
            self.note = f"reasoner unsure, asked the language model: it chose {info.get('choice') or '?'}"
        except Exception as e:   # keep the cycle going; record the failure
            info = {"llm_error": f"{type(e).__name__}: {e}"}
            self.note = f"language model failed ({type(e).__name__}); kept the reasoner's choice"
        self.put("llm_info", info)


def build_prompt(request, cands, frames, ranking, evidence, max_lines=12):
    labels = [_label(frames[c]) for c in cands]
    order = ranking["order"] if ranking else range(len(cands))
    lines = []
    for j in order:                       # evidence for the best-ranked candidates first
        for (oj, _, path) in evidence:
            if oj == j:
                lines.append(SemanticNetwork.path_text(path))
    ctx = {"Previous request": request.get("prev_utterance"), "Time of day": request.get("time"),
           "The robot just handed over": request.get("last_given")}
    return D.build_prompt(request["utterance"], labels, ranking["scores"] if ranking else None,
                          lines, ctx, max_lines=max_lines)


class EpisodicRecallCodelet(ConsaCodelet):
    """Understand: if a past episode matches this situation (same words, time
    and last hand-over) and the person then said which object they wanted, and
    that object is on the table, follow the episode. Activation = match score;
    threshold 1.0 = exact situation match only."""
    reads, writes = ("request", "episodic", "candidates", "percepts", "decision"), ("decision", "firings")
    match = staticmethod(slot_match({"utterance": 0.5, "time": 0.3, "last_given": 0.2}, casefold=["utterance"]))

    def __init__(self, mind, enabled: bool = True, threshold: float = 1.0):
        super().__init__(mind, threshold=threshold)
        self.enabled, self.best = enabled, None

    def calculate_activation(self):
        self.activation, self.best = 0.0, None
        mem = self.get("episodic")
        if not self.enabled or mem is None:
            return
        labels = [_label(self.get("percepts")[c]) for c in self.get("candidates")]
        self.activation, self.best = mem.recall(self.get("request"), self.match,
                                                where=lambda e: e.slot("wanted") in labels)

    def proc(self):
        labels = [_label(self.get("percepts")[c]) for c in self.get("candidates")]
        j = labels.index(self.best.slot("wanted"))
        if j != self.get("decision")["index"]:
            self.note = (f"remembered: last time '{self.best.slot('utterance')}' at {self.best.slot('time')}, "
                         f"the person wanted the {labels[j]}")
            self.put("decision", dict(index=j, by="episode"))
            self.put("firings", list(self.get("firings", [])) +
                     [("EPISODE_recall", (labels[j], f"wanted when '{self.best.slot('utterance')}' "
                                                     f"at {self.best.slot('time')}"))])


class RuleCodelet(ConsaCodelet):
    """Apply: walk the ranking from the current decision until a candidate passes
    the feasibility rules for this robot, or abstain if 'none' ranks higher."""
    reads, writes = ("decision", "ranking", "percepts", "candidates", "robot", "facts"), ("decision", "facts", "firings")

    def __init__(self, mind, enabled: bool = True, extra=()):
        super().__init__(mind)
        self.enabled, self.rules = enabled, list(R.FEASIBILITY_RULES) + list(extra)

    def calculate_activation(self):
        self.activation = 1.0 if self.enabled and self.get("decision") is not None else 0.0

    def proc(self):
        cands, frames, r = self.get("candidates"), self.get("percepts"), self.get("ranking")
        dec, facts, firings = self.get("decision"), set(self.get("facts", set())), list(self.get("firings", []))
        n, tried = len(cands), []
        for j in [dec["index"]] + [k for k in r["order"] if k != dec["index"]]:
            by = dec["by"] + "+rules" if tried else dec["by"]
            if j >= n:                                   # 'none' outranks every feasible object
                self.put("decision", dict(index=n, by=by))
                break
            f2, fired = forward_chain(facts | {("decided", cands[j])}, self.rules,
                                      frames=frames, robot=self.get("robot"))
            firings += fired
            if not any(f[0] == "infeasible" and f[1] == cands[j] for f in f2):
                facts = f2
                self.put("decision", dict(index=j, by=by))
                break
            tried.append(cands[j])
            facts = {f for f in f2 if f[0] != "decided"}
        self.put("facts", facts)
        self.put("firings", firings)
        d = self.get("decision")
        chosen = cands[d["index"]] if d["index"] < n else "nothing"
        self.note = (f"rules refused {', '.join(tried)}; " if tried else "rules found no problem; ") + f"chose {chosen}"


class ExecutionCodelet(ConsaCodelet):
    """Apply: grasp and hand over the chosen object (following a stored skill if one exists)."""
    reads, writes = ("decision", "world", "candidates", "percepts"), ("outcome", "facts", "plan")

    def __init__(self, mind, enabled: bool = True, procedural=None):
        super().__init__(mind)
        self.enabled, self.procedural = enabled, procedural

    def calculate_activation(self):
        d = self.get("decision")
        ok = self.enabled and d is not None and d["index"] < len(self.get("candidates", []))
        self.activation = 1.0 if ok else 0.0

    def proc(self):
        name = self.get("candidates")[self.get("decision")["index"]]
        if self.procedural is not None:
            skills = self.procedural.skills_for(_label(self.get("percepts")[name]))
            if skills:
                self.put("plan", skills[0])
        status, info = self.get("world").attempt(name)
        facts = set(self.get("facts", set())) | {("attempted", name)}
        if status != "handed_over":
            facts.add(("failed", name, status))
        self.put("facts", facts)
        self.put("outcome", dict(name=name, status=status, info=info, attempts=1))
        self.note = f"tried to grasp and hand over {name}: {status}"


class MonitorCodelet(ConsaCodelet):
    """Analyze: active when the attempt failed; repair rules decide whether to
    re-plan, then retry the same object once (full = re-perceive and re-plan,
    blind = repeat the same grasp, none = no repair)."""
    reads, writes = ("outcome", "facts", "world", "percepts", "robot"), ("outcome", "facts", "firings")

    def __init__(self, mind, recovery: str = "full", repair_rules=None):
        super().__init__(mind, threshold=0.5)
        self.recovery = recovery
        self.rules = list(repair_rules) if repair_rules is not None else list(R.REPAIR_RULES)

    def calculate_activation(self):
        o = self.get("outcome")
        failed = o is not None and o["status"] not in ("handed_over", "not_visible")
        self.activation = 1.0 if failed and self.recovery != "none" else 0.0

    def proc(self):
        o = self.get("outcome")
        facts, fired = forward_chain(self.get("facts", set()), self.rules,
                                     frames=self.get("percepts"), robot=self.get("robot"))
        self.put("firings", list(self.get("firings", [])) + fired)
        self.put("facts", facts)
        if not any(f[0] == "replan_grasp" and f[1] == o["name"] for f in facts):
            self.note = f"{o['status']} on {o['name']}; repair rules allow no retry"
            return
        status, info = self.get("world").attempt(o["name"], replan=self.recovery == "full")
        facts = set(facts) | {("attempted", o["name"])}
        if status != "handed_over":
            facts.add(("failed", o["name"], status))
        self.put("facts", facts)
        self.put("outcome", dict(name=o["name"], status=status, info=info, attempts=o["attempts"] + 1))
        self.note = f"{o['status']} on {o['name']}; re-planned and retried: {status}"


class EpisodeCodelet(ConsaCodelet):
    """Evaluate: judge the decision against the person's feedback and store the episode."""
    reads, writes = ("request", "situation", "decision", "firings", "outcome", "candidates", "percepts"), ("episodic",)

    def proc(self):
        rq, d, o = self.get("request"), self.get("decision"), self.get("outcome")
        cands, frames = self.get("candidates"), self.get("percepts")
        decided = _label(frames[cands[d["index"]]]) if d and d["index"] < len(cands) else None
        mem = self.get("episodic")
        sit = self.get("situation")
        e = mem.store(f"episode:{len(mem) + 1}", sit.idea if sit is not None else None,
                      utterance=rq["utterance"], time=rq.get("time"), last_given=rq.get("last_given"),
                      decided=decided, outcome=o["status"] if o else "not_attempted")
        if "wanted" in rq:                                 # feedback from the person
            e.set("wanted", rq["wanted"])
            e.set("decision_correct", decided == rq["wanted"])
        for rname, fact in self.get("firings", []):
            e.add(type(e)(rname, " ".join(map(str, fact)), "Action", 1))
        self.put("episodic", mem)
        if "wanted" in rq:
            verdict = "right" if decided == rq["wanted"] else f"wrong (the person wanted the {rq['wanted']})"
            self.note = f"feedback: the choice was {verdict}; stored episode {len(mem)}"
        else:
            self.note = f"no feedback; stored episode {len(mem)}"


class LearningCodelet(ConsaCodelet):
    """Create: store the feedback as a training example for the language model;
    consolidate (gated update) when the batch is full. Activation = share of
    the update batch collected, so it runs at 1.0."""
    reads, writes = ("request", "ranking", "evidence", "candidates", "percepts"), ("learning",)

    def __init__(self, mind, llm, max_lines: int = 12):
        super().__init__(mind, threshold=1.0)
        self.llm, self.max_lines = llm, max_lines

    def access_memory_objects(self):
        rq = self.get("request")
        if self.llm is None or not hasattr(self.llm, "remember") or "wanted" not in rq:
            return
        lp = self.get("llm_prompt") or build_prompt(rq, self.get("candidates"), self.get("percepts"),
                                                    self.get("ranking"), self.get("evidence", []), self.max_lines)
        labels = [_label(self.get("percepts")[c]) for c in self.get("candidates")]
        self.llm.remember(lp[0], labels, lp[1], rq["wanted"])

    def calculate_activation(self):
        self.activation = float(getattr(self.llm, "fill", 0.0)) if self.llm is not None else 0.0

    def proc(self):
        row = self.llm.consolidate()
        self.put("learning", row)
        self.note = ("consolidated experience: update " + ("kept" if row.get("accepted") else "rolled back")
                     + " by the held-out gate")
