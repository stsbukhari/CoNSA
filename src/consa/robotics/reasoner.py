"""Reasoners score the candidates; the reference architecture accepts any callable

    reasoner(request, candidates, labels, evidence) -> scores (len(candidates) + 1, last = "none")

where evidence is [(candidate index, weight, path), ...] from the semantic
network. :class:`SemanticReasoner` is a transparent symbolic baseline (sum of
path weights, softmax). A learned model (e.g. the R-GCN of the CoNSA papers)
plugs in the same way.
"""
from __future__ import annotations

import math
import re

# Function words left out before searching the knowledge. Editable configuration: add or remove
# words for your language or task (consa.robotics.reasoner.STOPWORDS.add("kindly")).
STOPWORDS = set("""a an the i im i'm am is are was be to of for and or me my you your it this that
please can could would will some something want need give get bring hand over let us we on in at""".split())
# Negation is not understood by path counting ("I am not thirsty" would still point to drinks), so
# these words are left out of the search and the agent says that it ignored them.
NEGATIONS = set("not no never don't dont doesn't isn't aren't won't can't cannot without nothing".split())


def content_words(utterance: str) -> list[str]:
    words = re.findall(r"[a-z']+", utterance.lower())
    return [w.strip("'") for w in words if w.strip("'") and w not in STOPWORDS and w not in NEGATIONS]


def negations(utterance: str) -> list[str]:
    """Negation words in the request, which the semantic reasoner cannot take into account."""
    return [w for w in re.findall(r"[a-z']+", utterance.lower()) if w in NEGATIONS]


def softmax(xs: list[float]) -> list[float]:
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    s = sum(e)
    return [v / s for v in e]


def gather_evidence(net, utterance: str, labels: list[str], max_mid: int = 20,
                    min_weight: float = 0.5) -> list[tuple[int, float, list]]:
    """Semantic-network paths from each content word to each candidate label.
    Weight of a path = product of its edge weights, halved per extra hop."""
    out = []
    if net is None:
        return out
    # a label the network does not know as a whole ("toy block") is looked up by its last word ("block")
    labels = [lab if net.has(lab) or " " not in lab.strip() else lab.split()[-1] for lab in labels]
    for w in content_words(utterance):
        mine = [(j, p) for j, lab in enumerate(labels) for p in net.paths(w, lab, max_mid=max_mid, min_weight=min_weight)]
        if not mine and getattr(net, "hops", 2) >= 3:      # large network: one more step, only for this word
            mine = [(j, p) for j, lab in enumerate(labels)
                    for p in net.three_hop_paths(w, lab, max_mid=max_mid, min_weight=min_weight)]
        for j, p in mine:
            out.append((j, math.prod(e[3] for e in p) * (0.5 ** (len(p) - 1)), p))
    out.sort(key=lambda t: -t[1])
    return out


class SemanticReasoner:
    def __init__(self, none_score: float = 0.5, temperature: float = 1.0):
        self.none_score, self.temperature = none_score, temperature

    def __call__(self, request: dict, candidates: list[str], labels: list[str], evidence: list) -> list[float]:
        s = [0.0] * len(candidates)
        for j, w, _ in evidence:
            s[j] += w
        return softmax([x / self.temperature for x in s + [self.none_score]])
