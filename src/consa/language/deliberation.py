"""Deliberation with a language model that is asked to cite numbered evidence.

The model is shown a numbered list of evidence lines (semantic-network paths,
rules, remembered episodes) and the scores of a learned reasoner, and must
answer in JSON naming its choice and the numbers of the lines it says it used:

    {"choice": "<candidate|none|ask>", "evidence": [0, 3], "reason": "..."}

Three different checks, which should not be confused:

* validity (:func:`parse`, :func:`valid_citation`): the cited ids are lines the
  model was actually shown, in the expected format;
* topicality (:func:`grounded`): the cited lines are about the chosen candidate;
* faithfulness (:func:`deletion_test`): deleting the cited lines changes the
  choice, while deleting as many random lines does not. Only this one tests
  whether the citations explain the choice. A cited line can be valid and on
  topic and still not be what the model's choice depended on.

Any
callable ``llm(prompt) -> text`` works; :func:`openai_compatible` calls a local
server such as Ollama, and :class:`consa.language.tiny_llm.TinyLLM` runs a
small Hugging Face model in-process and learns from feedback.
"""
from __future__ import annotations

import json
import re
import urllib.request
from typing import Sequence

PROMPT_VERSION = 1

PROMPT = """You are the decision module of {role}.
Request: "{utterance}"
{context}Candidates: {candidates}
Learned relevance score of each candidate (higher = more likely wanted):
{scores}
Evidence:
{evidence}

Choose ONE candidate, or "none" if nothing fits, or "ask" if you must ask a question.
Answer only with JSON: {{"choice": "<candidate|none|ask>", "evidence": [<numbers of the evidence lines you used>], "reason": "<one sentence>"}}"""


def build_prompt(utterance: str, candidates: Sequence[str], scores: Sequence[float] | None = None,
                 evidence: Sequence[str] = (), context: dict | None = None,
                 role: str = "an assistive robot in a home", max_lines: int = 12) -> tuple[str, int]:
    """Return (prompt, number of evidence lines shown). scores has one entry per
    candidate plus a last entry for "none" (or is None)."""
    if scores is not None:
        sc = "\n".join(f"- {c}: {scores[j]:.2f}" for j, c in enumerate(candidates))
        if len(scores) > len(candidates):
            sc += f"\n- none: {scores[len(candidates)]:.2f}"
    else:
        sc = "(no scores)"
    lines = list(dict.fromkeys(evidence))[:max_lines]
    ev = "\n".join(f"[{i}] {s}" for i, s in enumerate(lines)) or "(none found)"
    ctx = "".join(f"{k}: {v}\n" for k, v in (context or {}).items() if v not in (None, ""))
    return PROMPT.format(role=role, utterance=utterance, context=ctx, candidates=", ".join(candidates),
                         scores=sc, evidence=ev), len(lines)


def openai_compatible(base_url: str = "http://localhost:11434/v1", model: str = "qwen2.5:3b",
                      timeout: int = 120):
    """An llm(prompt) callable for any OpenAI-compatible chat endpoint (default: local Ollama)."""
    def ask(prompt: str) -> str:
        body = json.dumps({"model": model, "temperature": 0,
                           "messages": [{"role": "user", "content": prompt}]}).encode()
        req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body,
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer local"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]
    return ask


def _canon(s: str) -> str:
    return " ".join(str(s).strip().lower().replace("_", " ").split())


def parse(text: str, candidates: Sequence[str], n_lines: int) -> tuple[int, dict]:
    """Return (index, info). index = len(candidates) for none / ask / unreadable."""
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    if not isinstance(d, dict):
        d = {}
    choice = _canon(d.get("choice", ""))
    raw_ev = d.get("evidence", [])
    raw_ev = raw_ev if isinstance(raw_ev, list) else [raw_ev]
    ev, bad = [], 0
    for e in raw_ev:                       # 3, "3" and "[3]" are line ids; anything else is not
        m2 = re.fullmatch(r"\s*\[?(\d+)\]?\s*", str(e)) if not isinstance(e, bool) else None
        if m2:
            ev.append(int(m2.group(1)))
        else:
            bad += 1
    ids_valid = bad == 0 and all(0 <= e < n_lines for e in ev)
    canon = [_canon(c) for c in candidates]
    idx = canon.index(choice) if choice in canon else len(candidates)
    if not d:
        choice = ""
    on_list = choice in canon or choice in ("none", "ask")
    # "faithful" is kept as an alias of "ids_valid" for older code; it is a validity check only
    return idx, dict(choice=choice, evidence=ev, ids_valid=ids_valid, faithful=ids_valid, on_list=on_list,
                     reason=d.get("reason"), raw=text)


def evidence_lines(prompt: str) -> dict[int, str]:
    """{id: text} of the numbered evidence lines in a prompt."""
    return {int(m.group(1)): m.group(2) for m in re.finditer(r"^\[(\d+)\] (.*)$", prompt, re.M)}


def supports(line: str, candidate: str | None) -> bool:
    """True if an evidence path ends at this candidate's concept."""
    if not candidate:
        return False
    line = line.rstrip()
    return line.endswith("-> " + candidate.replace(" ", "_")) or line.endswith("-> " + candidate.split()[-1])


def answer_kind(info: dict) -> str:
    """candidate | none | ask | off_list | unreadable"""
    c = info.get("choice", "")
    if c in ("none", "ask"):
        return c
    if not c:
        return "unreadable"
    return "candidate" if info.get("on_list", True) else "off_list"


def valid_citation(info: dict, prompt: str | None = None) -> bool | None:
    """Scored only for answers naming a candidate (None otherwise): every cited
    item is a shown line id, and at least one line is cited unless no shown line
    supports that candidate (then citing nothing is honest)."""
    kind = answer_kind(info)
    if kind in ("none", "ask"):
        return None
    if kind in ("unreadable", "off_list") or not info.get("ids_valid", info.get("faithful", False)):
        return False
    if info.get("evidence"):
        return True
    return prompt is not None and not any(supports(l, info.get("choice")) for l in evidence_lines(prompt).values())


def grounded(prompt: str, info: dict) -> float | None:
    """Share of cited lines whose path ends at the chosen candidate (None if nothing cited)."""
    ev = info.get("evidence") or []
    if not ev or info.get("choice") in ("none", "ask", ""):
        return None
    lines = evidence_lines(prompt)
    return sum(supports(lines.get(e, ""), info.get("choice")) for e in ev) / len(ev)


def drop_lines(prompt: str, drop: Sequence[int]) -> tuple[str, int]:
    """The prompt with the given evidence lines removed and the rest renumbered.
    Returns (new prompt, number of lines left)."""
    drop, out, k = set(drop), [], 0
    for line in prompt.splitlines():
        m = re.match(r"^\[(\d+)\] (.*)$", line)
        if m is None:
            out.append(line)
        elif int(m.group(1)) not in drop:
            out.append(f"[{k}] {m.group(2)}")
            k += 1
    return "\n".join(out), k


def deletion_test(llm, prompt: str, candidates: Sequence[str], n_lines: int, seed: int = 0) -> dict | None:
    """Faithfulness of one answer by deletion. Asks the model, deletes the lines it
    cited and asks again; as a control, deletes as many randomly chosen uncited
    lines and asks again. The citation is evidence of faithfulness when the
    choice changes after deleting the cited lines but not after the control.
    Returns None when nothing was cited or every line was cited (no control)."""
    import random
    idx, info = parse(llm(prompt), candidates, n_lines)
    cited = sorted(set(e for e in info["evidence"] if 0 <= e < n_lines))
    others = [i for i in range(n_lines) if i not in cited]
    if not cited or len(others) < len(cited):
        return None
    p_cut, n_cut = drop_lines(prompt, cited)
    idx_cut, _ = parse(llm(p_cut), candidates, n_cut)
    ctrl = random.Random(seed).sample(others, len(cited))
    p_rand, n_rand = drop_lines(prompt, ctrl)
    idx_rand, _ = parse(llm(p_rand), candidates, n_rand)
    return dict(choice=idx, cited=cited, changed_when_cited_removed=idx_cut != idx,
                changed_when_random_removed=idx_rand != idx,
                faithful=idx_cut != idx and idx_rand == idx)


def target_answer(prompt: str, wanted: str | None, n_lines: int) -> str:
    """Training answer for feedback: the wanted candidate, citing only shown lines
    that support it (none if no line does)."""
    ev = [i for i, line in sorted(evidence_lines(prompt).items()) if i < n_lines and supports(line, wanted)][:3]
    return json.dumps({"choice": wanted or "none", "evidence": ev,
                       "reason": f"This person wants the {wanted}." if wanted else "Nothing here fits."})
