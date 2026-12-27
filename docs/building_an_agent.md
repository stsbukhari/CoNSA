# Building an agent with CoNSA

An agent is a `CycleMind`, its memory objects, and its codelets, each assigned to a stage.

## 1. Write a codelet

```python
from consa import ConsaCodelet

class AskCodelet(ConsaCodelet):
    """Ask a question instead of acting when the reasoner is very unsure."""
    reads, writes = ("ranking", "candidates"), ("decision",)

    def __init__(self, mind, ask_below, **kw):         # the margin under which to ask: a setting you choose
        super().__init__(mind, **kw)
        self.ask_below = ask_below

    def calculate_activation(self):
        r = self.get("ranking")
        self.activation = 1.0 if r is not None and r["margin"] < self.ask_below else 0.0

    def proc(self):
        self.put("decision", dict(index=len(self.get("candidates")), by="ask"))
```

Codelets know memories only by name, so replacing one changes nothing else. A new behaviour is one
class with up to three methods, and its activation decides when it runs.

## 2. Add it to an agent

```python
from consa.robotics import ReferenceAgent

class MyAgent(ReferenceAgent):
    def __init__(self, ask_below, **kw):
        self.ask_below = ask_below
        super().__init__(**kw)

    def build(self):
        m = super().build()
        m.add(AskCodelet(m, self.ask_below, threshold=0.5), "understand")   # activation is 0 or 1
        return m

agent = MyAgent(ask_below=float(input("Ask when the top two scores are closer than: ")))
```

## 3. Or build a mind from scratch

```python
from consa.cycle import bloom_mind
m = bloom_mind(["percepts", "decision"])
m.add(MyPerception(m), "remember")
m.add(MyPolicy(m), "apply")
m.cycle()
```

## 4. Inspect

```python
from consa.support import trace_table, timing_by_codelet
print(trace_table(m))          # stage, codelet, activation, ran
print(m.workspace())           # what won the spotlight after each stage
```

`cycle()` runs codelets in a fixed order, so an experiment can replay an episode with the same seed
and read the trace afterwards. For CST's threaded mode, call `m.start()` and `m.shutdown()`.
