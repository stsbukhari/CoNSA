"""Ideas, a frame ontology with inheritance, and production rules with explanations.

Run:  python examples/02_ideas_frames_rules.py
"""
from consa.representation.rules import explain, forward_chain
from consa.robotics import household_ontology, measured_table, robot_frame
from consa.robotics.ask import knowledge
from consa.robotics.household import class_for
from consa.robotics.rules import FEASIBILITY_RULES, household_rule
from consa.support import ask_choice, ask_list, ask_text

objects = ask_list("Objects on the table", example="cup, bottle, book")
robot_name = ask_choice("Robot", ["ur5", "mybuddy", "baxter"], example="ur5")

onto, (net, _) = household_ontology(), knowledge()
frames = {}
for o in measured_table(objects, seed=2, ontology=onto):     # simulated camera measurements
    class_for(onto, o["label"], net)                           # a new object gets a class from IsA links
    frames[o["name"]] = onto.frame(o["label"], o["name"], **{k: v for k, v in o.items() if k not in ("name", "label")})

for f in frames.values():
    lab = f.links("is_a")[0].value.name
    print(f"{f.name}: ancestors {onto.ancestors(lab)}, fragile {f.slot('fragile')} (inherited unless its class says)")
print()
print(next(iter(frames.values())).to_text())

robot = robot_frame(onto, robot_name)
print(f"\n{robot_name}: payload {robot.slot('payload_kg')} kg, reach {robot.slot('reach_m')} m")
perceived = {("perceived", n) for n in frames}
for name in frames:
    facts, firings = forward_chain(perceived | {("decided", name)}, FEASIBILITY_RULES,
                                   frames=frames, robot=robot)
    ok = not any(f[0] == "infeasible" for f in facts)
    print(f"\n{name}: {'feasible' if ok else 'infeasible'}  {explain(firings)}")

# a household rule added at run time, no retraining
forbidden = ask_choice("A class never to hand over in this home", sorted(onto.classes), example="container")
reason = ask_text("Why?", example="keep glass away from the child")
rule = household_rule(onto, forbidden, reason)
for name in frames:
    facts, firings = forward_chain(perceived | {("decided", name)}, FEASIBILITY_RULES + [rule],
                                   frames=frames, robot=robot)
    print(f"with the household rule, {name}:", explain(firings) or "feasible")
