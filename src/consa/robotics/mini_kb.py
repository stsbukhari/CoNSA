"""A tiny hand-written ConceptNet-style network for examples, tests and teaching.

About 40 edges in ConceptNet's relation vocabulary. It is not ConceptNet and
not meant for experiments; use the Neo4j or CSR backends for those.
"""
from consa.representation.semantic.semantic_network import InMemorySemanticNetwork

TRIPLES = [
    ("thirsty", "CausesDesire", "drink", 2.0), ("drink", "UsedFor", "cup", 1.5),
    ("drink", "AtLocation", "bottle", 1.5), ("drink", "AtLocation", "can", 1.0),
    ("water", "AtLocation", "bottle", 2.0), ("water", "AtLocation", "cup", 1.0),
    ("thirsty", "Desires", "water", 1.5),
    ("hungry", "CausesDesire", "eat", 2.0), ("eat", "HasPrerequisite", "apple", 1.0),
    ("eat", "HasPrerequisite", "banana", 1.0), ("eat", "HasPrerequisite", "orange", 1.0),
    ("fruit", "IsA", "food", 1.0), ("apple", "IsA", "fruit", 2.0), ("banana", "IsA", "fruit", 2.0),
    ("orange", "IsA", "fruit", 2.0), ("snack", "RelatedTo", "apple", 1.0),
    ("call", "UsedFor", "phone", 2.0), ("mother", "RelatedTo", "call", 1.0),
    ("tv", "RelatedTo", "remote", 2.0), ("watch", "RelatedTo", "tv", 1.0),
    ("write", "UsedFor", "pen", 2.0), ("write", "UsedFor", "marker", 1.5), ("note", "RelatedTo", "write", 1.0),
    ("read", "UsedFor", "book", 2.0), ("bored", "CausesDesire", "read", 1.0),
    ("bored", "CausesDesire", "play", 1.0), ("play", "UsedFor", "ball", 1.5),
    ("play", "UsedFor", "toy_block", 1.0), ("wash", "UsedFor", "soap", 2.0),
    ("dirty", "CausesDesire", "wash", 1.5), ("clean", "UsedFor", "sponge", 1.5),
    ("dirty", "CausesDesire", "clean", 1.0), ("time", "RelatedTo", "watch", 1.5),
    ("late", "RelatedTo", "time", 1.0), ("glasses", "AtLocation", "glasses_case", 2.0),
    ("see", "RelatedTo", "glasses", 1.0), ("cold", "CausesDesire", "drink", 0.6),
]


def mini_kb() -> InMemorySemanticNetwork:
    return InMemorySemanticNetwork(TRIPLES)
