"""The CoNSA reference architecture on a toy world (no physics, no GPU).

Shows, in one run: semantic-network evidence, the reasoner, rules refusing an
object the robot cannot lift, a failed grasp repaired once by the monitor,
episodic recall of this household's preference, and an LLM deliberating when
the reasoner is unsure.

Run:  python examples/04_reference_agent.py            (scripted stand-in LLM)
      python examples/04_reference_agent.py --ollama   (local Ollama, qwen2.5:3b)
"""
import json
import sys

from consa.language import openai_compatible
from consa.robotics import ReferenceAgent, ToyWorld
from consa.robotics.mini_kb import mini_kb
from consa.support import trace_table


def scripted_llm(prompt):
    """Stand-in for a language model: picks the first candidate named in evidence line [0]."""
    first = next((l for l in prompt.splitlines() if l.startswith("[0] ")), "")
    choice = first.rsplit("-> ", 1)[-1].replace("_", " ") if first else "ask"
    return json.dumps({"choice": choice, "evidence": [0] if first else [], "reason": "strongest evidence"})


llm = openai_compatible() if "--ollama" in sys.argv else scripted_llm

table = [
    dict(name="cup_1", label="cup", distance_m=0.20, grasp_width_m=0.07, fail=["slipped"]),
    dict(name="bottle_1", label="bottle", distance_m=0.24, grasp_width_m=0.06, mass_kg=0.48),
    dict(name="book_1", label="book", distance_m=0.18, grasp_width_m=0.03),
    dict(name="apple_1", label="apple", distance_m=0.21, grasp_width_m=0.07),
]
agent = ReferenceAgent(robot="mybuddy", net=mini_kb(), llm=llm, llm_gate=0.5)

requests = [
    dict(utterance="I am thirsty", time="evening", wanted="cup"),
    dict(utterance="I am bored", time="evening", wanted="book"),     # book is too heavy for myBuddy
    dict(utterance="I am thirsty", time="evening", wanted="cup"),    # same situation: recall
]
for rq in requests:
    out = agent.handle(rq, ToyWorld(table))
    print(f"\n> {rq['utterance']} ({rq['time']})")
    for k in ("decided", "decided_by", "outcome", "attempts", "explanation", "workspace"):
        print(f"  {k:<12} {out[k]}")
    if out["llm"]:
        print(f"  llm          choice={out['llm'].get('choice')} evidence={out['llm'].get('evidence')}")

print("\nconceptual graph of the last request:\n" + out["situation"])
print("\n" + trace_table(agent.last_mind))
print(f"\nepisodes stored: {len(agent.episodic)}")
