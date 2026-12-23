"""Ideas, a frame ontology with inheritance, and production rules with explanations.

Run:  python examples/02_ideas_frames_rules.py
"""
from consa.representation.rules import explain, forward_chain
from consa.robotics import household_ontology, robot_frame
from consa.robotics.rules import FEASIBILITY_RULES, household_rule

onto = household_ontology()
cup = onto.frame("cup", "cup_1", grasp_width_m=0.07, distance_m=0.22)
bottle = onto.frame("bottle", "bottle_1", grasp_width_m=0.06, distance_m=0.40)
book = onto.frame("book", "book_1", grasp_width_m=0.03, distance_m=0.20)

print("cup fragile (inherited from container):", cup.slot("fragile"))
print("bottle fragile (own class overrides):  ", bottle.slot("fragile"))
print("book is_a artifact:", book.is_a(onto["artifact"]), "| ancestors of cup:", onto.ancestors("cup"))
print()
print(cup.to_text())

robot = robot_frame(onto, "mybuddy")          # 0.25 kg payload, 0.28 m reach
frames = {f.name: f for f in (cup, bottle, book)}
perceived = {("perceived", n) for n in frames}
for name in frames:
    facts, firings = forward_chain(perceived | {("decided", name)}, FEASIBILITY_RULES,
                                   frames=frames, robot=robot)
    ok = not any(f[0] == "infeasible" for f in facts)
    print(f"\n{name}: {'feasible' if ok else 'infeasible'}  {explain(firings)}")

# a household rule added at run time, no retraining
no_fragile = household_rule(onto, "container", "keep glass away from the child")
facts, firings = forward_chain(perceived | {("decided", "cup_1")}, FEASIBILITY_RULES + [no_fragile],
                               frames=frames, robot=robot)
print("\nwith the household rule:", explain(firings))
