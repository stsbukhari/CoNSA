# The CoNSA core

![CoNSA's layers](images/consa_layers.png)

See also [information flow](information_flow.md) for one request through the reference agent.

CoNSA keeps CST's vocabulary, so a reader who knows CST can read CoNSA code at once.

## Memory objects

A memory object is a named piece of information with a time stamp and an evaluation
(`cst_python.MemoryObject`). Codelets never call each other: they communicate only by writing and
reading memory objects, which keeps every function replaceable. In a `CycleMind`, memory objects
are addressed by name:

```python
mind = CycleMind(["percepts", "decision"])
mind.write("percepts", {...})
mind.read("decision")        # None until something writes it
```

## Ideas

Knowledge inside memory objects is held as Ideas (`consa.representation.idea.Idea`). An Idea has
a name, a value, a category, a scope and a belief, plus a list of child Ideas.

| Scope | Meaning | Example |
| --- | --- | --- |
| 0 possibility | something that may be | a plan step, a hypothesis |
| 1 existence | something that is | a perceived cup, an episode |
| 2 law | something that always holds | a class, a rule, a skill |

Categories used: `AbstractObject`, `Property`, `Link`, `Episode`, `Action`, `Goal`, `Configuration`.

- `set(slot, value)` fills a frame slot; `slot(name)` reads it, inheriting along `is_a` links.
- `link(relation, target)` adds an edge, so Ideas form graphs (semantic links, conceptual graphs).
- An Idea whose value has `membership(x)` is a **Category**; one whose value has `exec(x)` is a
  **Habit**. Rules, classifiers and neural models enter the same representation through these hooks.

## Codelets

A codelet (`ConsaCodelet`, a subclass of `cst_python.Codelet`) has input, output and broadcast
memories, an activation in [0, 1] and a threshold. One run follows CST's contract:

```
access_memory_objects() ; calculate_activation() ; if activation >= threshold: proc()
```

cst_python runs each codelet on its own timer thread. CoNSA keeps that mode (`mind.start()`) and adds
`step()`, the same contract on the caller's thread.

## CycleMind and the cognitive cycle

`CycleMind` wraps a `cst_python.Mind`. Each codelet is inserted into a named stage (a CST codelet
group). `cycle()` runs the stages in order, each codelet once, and records `(stage, codelet,
activation, ran)` in `trace` and the time of each step in `timing`. This turns CST's asynchronous
swarm of threads into a reproducible cycle, which experiments need, while every codelet keeps CST's
contract. `consa.cycle.bloom_mind()` gives a mind whose stages are the six levels of Bloom's revised
taxonomy.

## Global workspace

After each stage, the codelets that ran compete for the spotlight
(`consa.consciousness.SpotlightBroadcastController`). With CST's MAX policy the one with the highest
activation wins, and the contents of its output memories are appended to the `workspace` memory
object, which every codelet holds as a broadcast memory. The broadcast changes behaviour only for
codelets that read `workspace` in their activation or `proc()`; without such a reader it is a record
of which codelet won each stage. Other policies are plain functions
(`threshold_policy(min)` or your own).

## Memory containers

`mind.create_container(name, policy)` gives CST's MemoryContainer: several codelets each write their
own member (`self.put(name, info, evaluation=...)`), and a reader gets the member the policy picks
(MAX, MIN, RANDOM_FLAT, RANDOM_FLAT_STABLE, RANDOM_PROPORTIONAL, RANDOM_PROPORTIONAL_STABLE, ITERATE).
This is how competing proposals, for example from several behaviour codelets, are resolved.

## Stages on a slower clock

`mind.add(codelet, "sleep", every=5)` runs the whole `sleep` stage only on every fifth cycle, for
consolidation, forgetting or other offline processing, and `mind.run(cycles, until=...)` runs a
mind until a condition holds.
