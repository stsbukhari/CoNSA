"""Semantic network backends (in memory, CSR pickle, Neo4j)."""
from consa.representation.semantic.semantic_network import (RELATIONS, CSRSemanticNetwork,
                                                            InMemorySemanticNetwork, SemanticNetwork, norm)


def __getattr__(name):  # Neo4j backend only when asked for (optional dependency)
    if name == "Neo4jSemanticNetwork":
        from consa.representation.semantic.neo4j_network import Neo4jSemanticNetwork
        return Neo4jSemanticNetwork
    raise AttributeError(name)


__all__ = ["SemanticNetwork", "InMemorySemanticNetwork", "CSRSemanticNetwork", "Neo4jSemanticNetwork",
           "RELATIONS", "norm"]
