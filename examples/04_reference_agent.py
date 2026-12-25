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
from consa.robotics import ReferenceAgent, ToyWorld, measured_table
from consa.robotics.ask import knowledge
from consa.support import ask_choice, ask_list, ask_text, trace_table


def scripted_llm(prompt):
    """Stand-in for a language model: picks the first candidate named in evidence line [0]."""
    first = next((l for l in prompt.splitlines() if l.startswith("[0] ")), "")
    choice = first.rsplit("-> ", 1)[-1].replace("_", " ") if first else "ask"
    return json.dumps({"choice": choice, "evidence": [0] if first else [], "reason": "strongest evidence"})


llm = openai_compatible() if "--ollama" in sys.argv else scripted_llm

objects = ask_list("Objects on the table", example="cup, bottle, book, apple")
robot = ask_choice("Robot", ["ur5", "mybuddy", "baxter"], example="ur5")
slips = ask_choice("Which object slips on the first grasp? (the toy world has no physics, so a "
                   "failure is scripted for the monitor to repair)", objects + ["none"], example=objects[0])
table = measured_table(objects, seed=0)          # simulated camera measurements
for o in table:
    if o["label"] == slips:
        o["fail"] = ["slipped"]
net, about = knowledge()
print("knowledge:", about)
agent = ReferenceAgent(robot=robot, net=net, llm=llm, llm_gate=0.5)

requests = []
for i, (u, w) in enumerate((("I am thirsty", "cup"), ("I am bored", "book")), 1):
    u = ask_text(f"Request {i}", example=u)
    requests.append(dict(utterance=u, time="evening",
                         wanted=ask_choice(f"What did you really want for {u!r}?", objects, example=w if w in objects else objects[0])))
requests.append(dict(requests[0]))               # the first situation again: episodic recall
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
