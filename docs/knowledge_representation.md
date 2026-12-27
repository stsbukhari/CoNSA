# Knowledge representation layer

CoNSA gives one agent five classical formalisms, each used for the knowledge it suits, plus stored
skills. Graphs, frames, rules, skills and episodes are all Ideas; the large semantic network stays in
its store and is queried for paths.

| Formalism | Holds | Idea scope | Module |
| --- | --- | --- | --- |
| Semantic network | general concept knowledge (ConceptNet, WordNet) | not Ideas: weighted triples | `representation.semantic` |
| Conceptual graph | this situation: who, what, where, when | existence (1) | `representation.conceptualgraph` |
| Frame ontology | classes, slots, defaults, instances | law (2) classes, existence (1) instances | `representation.ontology` |
| Production rules | condition-action knowledge, with explanations | law (2) | `representation.rules` |
| Episodic memory | specific past events and their outcomes | existence (1) | `memory.episodic` |
| Procedural memory | skills: ordered steps and the motor actions they perform | law (2) | `memory.procedural` |

The words and objects in the snippets below are example values; every function takes your own.

## Semantic network

```python
from consa.representation.semantic import InMemorySemanticNetwork
# facts as (head, relation, tail, weight), e.g. read from a CSV file or typed in
facts = [tuple(x.strip() for x in line.split(",")) for line in input("Facts 'a,Rel,b,w; ...': ").split(";")]
net = InMemorySemanticNetwork([(a, r, b, float(w)) for a, r, b, w in facts])
word, obj = input("From word: "), input("To object: ")
net.paths(word, obj)          # every path of one or two edges between them, as edge tuples
```

Backends share `has`, `neighbours`, `degree` and `paths` (direct and two-hop, specific intermediate
concepts first). `Neo4jSemanticNetwork` reads `:Concept` nodes and ConceptNet relationship types,
and detects the name property. It never writes to the database; if an index on `:Concept(name)` is missing it only
prints the `CREATE INDEX` statement.

## Conceptual graphs

```python
g = ConceptualGraph()
req, user = g.concept("Request", input("Request: ")), g.concept("Person", "user")
g.relate(req, "agnt", user)   # "agnt": Sowa's relation for who does it
g.linear_form()   # [Request: "<your request>"] -> (agnt) -> [Person: user]
g.triples()       # for graph embeddings
```

## Frame ontology

```python
from consa.robotics import household_ontology
onto = household_ontology()               # classes and default slots from data/household.json
label = input("An object class, e.g. one of: " + ", ".join(sorted(onto.classes)[:8]) + " ...: ")
f = onto.frame(label, f"{label}_1", mass_kg=float(input("Its mass in kg: ")))
f.slot("mass_kg"), f.slot("fragile"), f.slot("affordance")   # your value, then values inherited from its classes
```

## Production rules

Working memory is a set of fact tuples. A rule returns new facts; `forward_chain` fires all rules to a
fixed point and logs `(rule, fact)` for each new fact, so the explanation of a refusal is its chain of
firings (`explain(firings)`). Rules can be added at run time without retraining anything.

## Episodic memory

`EpisodicMemory.store(name, situation, **slots)` keeps an Episode Idea with the situation's conceptual
graph; `recall(cue, match)` returns the best match, newest first. `slot_match({...})` builds a weighted
exact-match function.
