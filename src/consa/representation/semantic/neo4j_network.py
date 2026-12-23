"""Semantic network backed by Neo4j (tested with Neo4j 5.26).

Reads :Concept nodes and ConceptNet relationship types (IsA, UsedFor, AtLocation,
...). The name property of :Concept is detected at start-up, and
ConceptNet-style URIs (/c/en/cup) are handled.

The password is read from the NEO4J_PASSWORD environment variable. Never write
it into code or notebooks. Needs the optional dependency: pip install consa[neo4j]
"""
import os

from consa.representation.semantic.semantic_network import REL_ID, SemanticNetwork, norm
from consa.representation.semantic.semantic_network import rel as _rel


class Neo4jSemanticNetwork(SemanticNetwork):
    """SemanticNetwork over a Neo4j store holding ConceptNet-style :Concept nodes.

    Relationship types are read with their ConceptNet names (IsA, UsedFor,
    AtLocation, ...); other types map to "Other". Only :Concept nodes are used.
    The name property of :Concept is detected at start-up (first of NAME_KEYS that
    is present), and ConceptNet-style URIs (/c/en/cup) are handled.
    The password comes from the NEO4J_PASSWORD environment variable.
    """
    LABEL = "Concept"
    NAME_KEYS = ("name", "id", "uri", "term", "label", "text", "lemma")

    def __init__(self, uri="bolt://localhost:7687", user="neo4j", password=None, verbose=True, timeout=10):
        from neo4j import GraphDatabase
        say = print if verbose else (lambda *a, **k: None)
        password = password or os.environ.get("NEO4J_PASSWORD")
        if not password:
            raise RuntimeError("set NEO4J_PASSWORD (the Neo4j password) in the environment")
        say(f"Neo4j: connecting to {uri} as {user} ...", flush=True)
        self.drv = GraphDatabase.driver(uri, auth=(user, password), connection_timeout=timeout,
                                        connection_acquisition_timeout=timeout)
        try:
            self.drv.verify_connectivity()
        except Exception as e:
            raise RuntimeError(f"cannot reach Neo4j at {uri} ({type(e).__name__}: {e}). "
                               "Is the database started in Neo4j Desktop, and is the password right?") from None
        say("Neo4j: connected; reading the :Concept property names ...", flush=True)
        keys = self._q(f"MATCH (n:{self.LABEL}) WITH n LIMIT 200 UNWIND keys(n) AS k "
                       "RETURN k, count(*) AS c ORDER BY c DESC")
        present = [r["k"] for r in keys]
        self.NAME = next((k for k in self.NAME_KEYS if k in present), present[0] if present else "name")
        sample = self._q(f"MATCH (n:{self.LABEL}) WHERE n.{self.NAME} IS NOT NULL RETURN n.{self.NAME} AS v LIMIT 1")
        self.uri_style = bool(sample) and str(sample[0]["v"]).startswith("/c/")
        spaced = self._q(f"MATCH (n:{self.LABEL}) WHERE n.{self.NAME} CONTAINS ' ' RETURN 1 LIMIT 1")
        self.space_style = bool(spaced) and not self.uri_style      # 'ice cream' rather than 'ice_cream'
        self.indexed = self.has_index()
        say(f"Neo4j: name property '{self.NAME}', index on :{self.LABEL}({self.NAME}): "
            f"{'yes' if self.indexed else 'NO (lookups will be slow)'}", flush=True)
        if not self.indexed:
            say(f"  To add one yourself (this changes the database), run in Neo4j Browser:\n"
                f"  CREATE INDEX concept_name IF NOT EXISTS FOR (n:{self.LABEL}) ON (n.{self.NAME})", flush=True)

    def close(self):
        self.drv.close()

    def has_index(self):
        """True if a RANGE/TEXT index (or a uniqueness constraint) covers :Concept(name)."""
        try:
            rows = self._q("SHOW INDEXES YIELD labelsOrTypes, properties, state "
                           "RETURN labelsOrTypes AS l, properties AS p, state AS s")
        except Exception:
            return False
        return any((r["l"] or []) == [self.LABEL] and (r["p"] or [])[:1] == [self.NAME] for r in rows)

    def _key(self, c):
        c = norm(c)
        if self.uri_style:
            return f"/c/en/{c}"
        return c.replace("_", " ") if self.space_style else c

    def _name(self, v):
        v = str(v)
        v = v.split("/")[3] if self.uri_style and v.count("/") >= 3 else v
        return norm(v)

    def _q(self, cypher, **kw):
        with self.drv.session() as s:
            return list(s.run(cypher, **kw))

    def has(self, c):
        return bool(self._q(f"MATCH (n:{self.LABEL} {{{self.NAME}: $c}}) RETURN 1 LIMIT 1", c=self._key(c)))

    def neighbours(self, c):
        rows = self._q(f"MATCH (n:{self.LABEL} {{{self.NAME}: $c}})-[r]-(m:{self.LABEL}) "
                       f"RETURN m.{self.NAME} AS m, type(r) AS r, coalesce(r.weight, 1.0) AS w", c=self._key(c))
        return [(self._name(x["m"]), x["r"] if x["r"] in REL_ID else "Other", float(x["w"])) for x in rows]

    def degree(self, c):
        rows = self._q(f"MATCH (n:{self.LABEL} {{{self.NAME}: $c}})-[r]-() RETURN count(r) AS d", c=self._key(c))
        return int(rows[0]["d"]) if rows else 0

    def paths(self, src, dst, max_mid=50, min_weight=0.5):
        s, t = self._key(src), self._key(dst)
        out = []
        for x in self._q(f"MATCH (a:{self.LABEL} {{{self.NAME}: $s}})-[r]-(b:{self.LABEL} {{{self.NAME}: $t}}) "
                         "WHERE coalesce(r.weight,1.0) >= $mw RETURN type(r) AS r, coalesce(r.weight,1.0) AS w",
                         s=s, t=t, mw=min_weight):
            out.append([(norm(src), _rel(x["r"]), norm(dst), float(x["w"]))])
        rows = self._q(
            f"MATCH (a:{self.LABEL} {{{self.NAME}: $s}})-[r1]-(m:{self.LABEL})-[r2]-(b:{self.LABEL} {{{self.NAME}: $t}}) "
            "WHERE m <> a AND m <> b AND coalesce(r1.weight,1.0) >= $mw AND coalesce(r2.weight,1.0) >= $mw "
            "WITH m, r1, r2, COUNT { (m)--() } AS deg ORDER BY deg ASC LIMIT $k "
            f"RETURN m.{self.NAME} AS m, type(r1) AS r1, coalesce(r1.weight,1.0) AS w1, type(r2) AS r2, coalesce(r2.weight,1.0) AS w2",
            s=s, t=t, mw=min_weight, k=max_mid)
        for x in rows:
            m = self._name(x["m"])
            out.append([(norm(src), _rel(x["r1"]), m, float(x["w1"])), (m, _rel(x["r2"]), norm(dst), float(x["w2"]))])
        return out
