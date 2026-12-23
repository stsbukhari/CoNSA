# CST to CoNSA

| CST (Java, `br.unicamp.cst`) | CoNSA (Python) | Notes |
| --- | --- | --- |
| `core.entities.Codelet` | `cst_python.Codelet`, extended as `consa.core.entities.ConsaCodelet` | adds named `reads`/`writes` and a synchronous `step()` |
| `core.entities.MemoryObject` | `cst_python.MemoryObject` | unchanged |
| `core.entities.MemoryContainer` | `consa.core.entities.MemoryContainer` | written for CoNSA; CST's 7 policies; `cst_python` 0.3.0 does not implement it |
| `core.entities.CodeRack`, `RawMemory` | `cst_python` | unchanged; `CycleMind` registers everything in them |
| `core.entities.Mind` | `cst_python.Mind`, wrapped by `consa.core.entities.CycleMind` | codelet groups become stages of a cycle |
| `consciousness.SpotlightBroadcastController` | `consa.consciousness.SpotlightBroadcastController` | MAX policy; policies are functions |
| `representation.idea.Idea` | `consa.representation.idea.Idea` | written from scratch; scopes 0/1/2, `is_a` inheritance |
| `representation.idea.Category`, `Habit` | `TaxonomicCategory`, `FunctionCategory`, `Habit` | `membership(x)`, `exec(x)` |
| `memory.EpisodicMemory` | `consa.memory.EpisodicMemory` | Episode Ideas, recall by match function, JSON save/load |
| `memory.WorkingStorage` | `consa.memory.WorkingMemory` | capacity, decay and rehearsal |
| `learning.QLearning` | `consa.learning.QLearning` | tabular, seeded, codelet wrapper |
| `motivational.Drive`, `Goal`, `MotivationalCodelet`, `GoalCodelet` | `consa.motivational` | |
| `motivational.AppraisalCodelet`, `EmotionalCodelet`, `MoodCodelet` | `AppraisalCodelet`, `MoodCodelet` (PAD) | mood feeds drive urgency |
| `behavior.bn.BehaviorNetwork`, `Behavior` | `consa.behavior.BehaviorNetwork`, `Competence` | synchronous Maes network |
| `attention.BottomUpFM`, `TopDownFM`, `CombFeatMapCodelet` | `consa.attention` | plus inhibition of return |
| `io.rest.RESTServer` | `consa.io.serve` | read-only |
| `behavior.asbac`, `behavior.glas`, `learning.glas`, `representation.owrl` | not included | |
| (none) | `consa.representation.{semantic, conceptualgraph, ontology, rules}` | CoNSA's knowledge-representation layer |
| (none) | `consa.cycle` | Bloom's revised taxonomy stages (building on the Bloom-based cognitive cycle of Bukhari and Qazi, 2021) |
| (none) | `consa.robotics` | the CoNSA reference architecture |
