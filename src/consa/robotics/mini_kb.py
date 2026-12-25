"""A tiny hand-written ConceptNet-style network for examples, tests and teaching.

About 40 edges in ConceptNet's relation vocabulary. It is not ConceptNet and
not meant for experiments; use the full ConceptNet (python -m consa conceptnet), Neo4j or CSR
backends for those. The edges are in data/mini_kb.csv (head, relation, tail, weight); pass your own
file with mini_kb("my_edges.csv").
"""
import csv
import os

from consa.representation.semantic.semantic_network import InMemorySemanticNetwork

DATA = os.path.join(os.path.dirname(__file__), "data", "mini_kb.csv")


def load_triples(path: str | None = None) -> list[tuple[str, str, str, float]]:
    with open(path or DATA, newline="", encoding="utf-8") as f:
        return [(r["head"], r["relation"], r["tail"], float(r["weight"])) for r in csv.DictReader(f)]


TRIPLES = load_triples()


def mini_kb(path: str | None = None) -> InMemorySemanticNetwork:
    return InMemorySemanticNetwork(TRIPLES if path is None else load_triples(path))
