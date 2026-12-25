"""Learning through the six Bloom stages (CPU only, no database, no GPU).

Part 1. The robot gets a request wrong. In the EVALUATE stage it stores the
person's feedback as an episode; the next time the same situation comes up,
episodic recall in UNDERSTAND gets it right. The six stages are printed for
each request.

Part 2. Over many requests, the CREATE stage consolidates experience into a
learner behind a held-out gate (an update is kept only if it does no worse on
the newest experiences). The learner here is CountingLearner, a transparent
teaching stand-in for the tiny LLM, so it runs in milliseconds.

Run:  python examples/06_learning_through_the_bloom_stages.py
"""
from consa.learning import CountingLearner
from consa.robotics import ReferenceAgent, ToyWorld
from consa.robotics.agent import stage_report
from consa.robotics.dataset import generate
from consa.robotics.mini_kb import mini_kb
from consa.robotics.world import measured_table
from consa.support import ask_choice, ask_list, ask_text

print("=== Part 1: learning from one correction (Evaluate -> episodic memory -> Understand)\n")
objects = ask_list("Objects on the table", example="cup, bottle")
utterance = ask_text("Your request", example="I am thirsty")
time = ask_text("Time of day", example="evening")
wanted = ask_choice("Which object do you really want?", objects, example=objects[0])
table = measured_table(objects, seed=0)          # simulated camera measurements
agent = ReferenceAgent(robot="ur5", net=mini_kb())
request = dict(utterance=utterance, time=time, wanted=wanted)
for attempt in (1, 2):
    out = agent.handle(request, ToyWorld(table))
    print(f"--- request {attempt}: '{request['utterance']}' in the {request['time']} -> {out['decided']}"
          f" (decided by {out['decided_by']})")
    print(stage_report(out), "\n")

print("=== Part 2: consolidating experience (Evaluate -> Create), held-out gate\n")
learner = CountingLearner(every=10)
agent = ReferenceAgent(robot="ur5", net=mini_kb(), llm=learner, llm_gate=0.0, use_episodic=False, learn=True)
train, test = generate(60, seed=1), generate(30, seed=2)


def accuracy(agent, data):
    ok = 0
    for rq, t in data:
        out = agent.handle({k: v for k, v in rq.items() if k != "wanted"}, ToyWorld(t))
        ok += out["decided_label"] == rq["wanted"]
    return ok / len(data)


before = accuracy(ReferenceAgent(robot="ur5", net=mini_kb(), llm=learner, use_episodic=False, act=False), test)
for rq, t in train:
    out = agent.handle(rq, ToyWorld(t))
    if out["learning"]:
        L = out["learning"]
        print(f"CREATE stage ran: held-out accuracy {L['before'][0]:.2f} -> {L['after'][0]:.2f}, "
              f"update {'kept' if L['accepted'] else 'rolled back'}")
after = accuracy(ReferenceAgent(robot="ur5", net=mini_kb(), llm=learner, use_episodic=False, act=False), test)
reasoner_only = accuracy(ReferenceAgent(robot="ur5", net=mini_kb(), use_episodic=False, act=False), test)
print(f"\naccuracy on 30 new generated requests: reasoner alone {reasoner_only:.2f}; with the learner "
      f"before learning {before:.2f} (it follows the reasoner until it has experience), after {after:.2f}")
print("(generated requests follow the generator's own rules; see consa/robotics/dataset.py)")
