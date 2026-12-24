"""Semantic network: general concept knowledge as typed, weighted relations.

The network is large (ConceptNet, WordNet) and shared, so it is not copied into
Ideas; codelets query it for neighbours and short paths. Every backend has the
same methods:

    has(c)  neighbours(c) -> [(concept, relation, weight)]  degree(c)
    paths(src, dst) -> [[(head, relation, tail, weight), ...], ...]   (1 and 2 hops)

Backends: :class:`InMemorySemanticNetwork` (a list of triples, or the CSR pickle
built by the CoNSA experiment scripts) and
:class:`~consa.representation.semantic.neo4j_network.Neo4jSemanticNetwork`.
"""
from __future__ import annotations

import pickle
from collections import defaultdict
from typing import Iterable

RELATIONS = ["RelatedTo", "UsedFor", "CapableOf", "AtLocation", "IsA", "HasProperty",
             "Causes", "CausesDesire", "Desires", "MotivatedByGoal", "HasSubevent",
             "HasPrerequisite", "PartOf", "Synonym", "ReceivesAction", "Other"]
REL_ID = {r: i for i, r in enumerate(RELATIONS)}


def norm(word: str) -> str:
    return str(word).strip().lower().replace(" ", "_")


def rel(r: str) -> str:
    return r if r in REL_ID else "Other"


class SemanticNetwork:
    #: longest path searched from a request word to an object name (2, or 3 for large networks)
    hops = 2

    """Shared interface. Subclasses implement neighbours()."""

    def has(self, c: str) -> bool:
        raise NotImplementedError

    def neighbours(self, c: str) -> list[tuple[str, str, float]]:
        raise NotImplementedError

    def degree(self, c: str) -> int:
        return len(self.neighbours(c))

    def paths(self, src: str, dst: str, max_mid: int = 50, min_weight: float = 0.5) -> list[list[tuple]]:
        """Direct edges and two-hop paths src - mid - dst (undirected view);
        intermediate concepts with low degree (more specific) come first."""
        s, t = norm(src), norm(dst)
        if s == t:      # the word names the object itself ("the watch"): one direct mention, not
            return [[(s, "Same", t, 1.0)]]      # two-hop loops through its own neighbours
        out, ns, nt = [], {}, {}
        for n, r, w in self.neighbours(s):
            if w >= min_weight:
                if n == t:
                    out.append([(s, r, t, w)])
                ns.setdefault(n, (r, w))
        for n, r, w in self.neighbours(t):
            if w >= min_weight:
                nt.setdefault(n, (r, w))
        mids = sorted((m for m in ns if m in nt and m not in (s, t)), key=self.degree)
        for m in mids[:max_mid]:
            out.append([(s, ns[m][0], m, ns[m][1]), (m, nt[m][0], t, nt[m][1])])
        return out

    def three_hop_paths(self, src: str, dst: str, max_mid: int = 20, min_weight: float = 0.5) -> list[list[tuple]]:
        """Paths src - a - b - dst. Used only for a request word that has no shorter path to any
        object (large networks such as ConceptNet, where 'hungry' reaches 'apple' only through
        'eat' and 'food'); more specific intermediate concepts (lower degree) come first."""
        s, t = norm(src), norm(dst)
        ns = {n: (r, w) for n, r, w in reversed(self.neighbours(s)) if w >= min_weight}
        nt = {n: (r, w) for n, r, w in reversed(self.neighbours(t)) if w >= min_weight}
        found = []
        for a in sorted((m for m in ns if m not in (s, t)), key=self.degree)[:200]:
            for b, r, w in self.neighbours(a):
                if w >= min_weight and b in nt and b not in (s, t, a):
                    found.append((self.degree(a) + self.degree(b),
                                  [(s, ns[a][0], a, ns[a][1]), (a, r, b, w), (b, nt[b][0], t, nt[b][1])]))
        found.sort(key=lambda x: x[0])
        return [p for _, p in found[:max_mid]]

    @staticmethod
    def path_text(path: list[tuple]) -> str:
        return " ; ".join(f"{h} -{r}-> {t}" for h, r, t, _ in path)


class InMemorySemanticNetwork(SemanticNetwork):
    """A semantic network held in memory, from (head, relation, tail[, weight]) triples."""

    def __init__(self, triples: Iterable[tuple] = ()):
        self._adj: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
        for t in triples:
            self.add(*t)

    def add(self, head: str, relation: str, tail: str, weight: float = 1.0) -> None:
        h, t = norm(head), norm(tail)
        self._adj[h].append((t, relation, float(weight)))
        self._adj[t].append((h, relation, float(weight)))

    def has(self, c: str) -> bool:
        return norm(c) in self._adj

    def neighbours(self, c: str) -> list[tuple[str, str, float]]:
        return list(self._adj.get(norm(c), ()))

    def __len__(self) -> int:
        return len(self._adj)

    @classmethod
    def from_csr_pickle(cls, path: str) -> "CSRSemanticNetwork":
        """Load the compressed ConceptNet pickle (names, indptr, nbr, rel, w)."""
        return CSRSemanticNetwork(path)


class CSRSemanticNetwork(SemanticNetwork):
    """Read-only network in compressed sparse-row form (fast for ConceptNet-size graphs).
    Only load pickles you built yourself: pickle can run code."""

    def __init__(self, path: str):
        with open(path, "rb") as f:
            d = pickle.load(f)
        self.names = d["names"]
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.indptr, self.nbr, self.rel, self.w = d["indptr"], d["nbr"], d["rel"], d["w"]

    def has(self, c: str) -> bool:
        return norm(c) in self.idx

    def neighbours(self, c: str) -> list[tuple[str, str, float]]:
        i = self.idx.get(norm(c))
        if i is None:
            return []
        a, b = self.indptr[i], self.indptr[i + 1]
        return [(self.names[j], RELATIONS[r], float(w)) for j, r, w in
                zip(self.nbr[a:b], self.rel[a:b], self.w[a:b])]

    def degree(self, c: str) -> int:
        i = self.idx.get(norm(c))
        return 0 if i is None else int(self.indptr[i + 1] - self.indptr[i])
