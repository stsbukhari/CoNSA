"""Motivation, attention and action selection in one CycleMind.

A home robot with two drives (energy, social). The most pressing drive sets
the goal; attention picks what to look at; a behaviour network chooses the
next action towards the goal; an emotional appraisal of failure shifts the
mood, which in turn makes the unmet need more urgent. Every Nth cycle a
'sleep' stage consolidates (here: counts what working memory forgot).

Run:  python examples/05_motivation_attention_behavior.py
"""
from consa import ConsaCodelet, CycleMind
from consa.attention import AttentionCodelet
from consa.behavior import BehaviorNetwork, BehaviorNetworkCodelet, Competence
from consa.memory import WorkingMemory
from consa.motivational import AppraisalCodelet, Drive, GoalCodelet, MoodCodelet, MotivationalCodelet
from consa.support import ask_choice, ask_list, ask_number, to_mermaid

GOAL_STATE = {"recharge": "charged", "greet someone": "greeted"}   # goal -> the task model's goal proposition

# Settings of this robot's personality and memory. They are choices, not facts: change them and rerun.
SETTINGS = dict(energy_urgent_at=0.7, social_priority=0.5, mood_rate=0.5, mood_gain=0.5,
                wm_capacity=10, wm_decay=0.2, sleep_every=5)


class GoalToState(ConsaCodelet):
    """Turns the chosen goal into the behaviour network's goal propositions."""
    reads, writes = ("goal",), ("goals",)

    def proc(self):
        self.put("goals", {GOAL_STATE[self.get("goal").name]})


class World(ConsaCodelet):
    """Applies the selected behaviour; the first docking attempt fails."""
    reads, writes = ("behavior", "state"), ("state", "event", "battery")

    def __init__(self, mind, net):
        super().__init__(mind)
        self.net, self.dock_tries = net, 0

    def proc(self):
        b, s = self.get("behavior"), set(self.get("state"))
        self.put("event", None)
        if b is None:
            return
        m = next(x for x in self.net.modules if x.name == b)
        if b == "dock":
            self.dock_tries += 1
            if self.dock_tries == 1:            # failure: appraised as goal-incongruent
                self.put("event", dict(goal_congruence=-1.0, novelty=0.8, coping=0.3))
                return
            self.put("battery", 1.0)
        self.put("state", self.net.apply(s, m))


class Sleep(ConsaCodelet):
    reads, writes = ("wm",), ("forgotten",)

    def proc(self):
        self.put("forgotten", (self.get("forgotten") or []) + self.get("wm").tick())


# The task model: the robot's skills, written once by whoever builds the robot (fixed on purpose,
# like safety rules). The behaviour network works out the order itself.
net = BehaviorNetwork([
    Competence("find_charger", (), {"charger_seen"}),
    Competence("go_to_charger", {"charger_seen"}, {"at_charger"}),
    Competence("dock", {"at_charger"}, {"charged"}),
    Competence("find_person", (), {"person_seen"}),
    Competence("greet", {"person_seen"}, {"greeted"}),
])
mind = CycleMind(["battery", "drives", "goal", "goals", "state", "behavior", "event", "emotion", "mood",
                  "features", "desired", "salience", "focus", "wm", "forgotten"],
                 stages=["motivate", "attend", "decide", "act", "feel"])
# The drives' goals must name goals of the task model below (GOAL_STATE), so you choose between them.
energy = Drive("energy", urgency_threshold=SETTINGS["energy_urgent_at"], goal=ask_choice("Goal when the battery is low", list(GOAL_STATE), example="recharge"))
social = Drive("social", priority=SETTINGS["social_priority"], goal=ask_choice("Goal when it wants company", list(GOAL_STATE), example="greet someone"))
mind.add(MotivationalCodelet(mind, energy, ("battery",), lambda b: 1 - b), "motivate")
battery = ask_number("Battery level at the start (0 to 1)", example=0.15, low=0, high=1)
social_level = ask_number("How much does the robot want company (0 to 1)?", example=0.6, low=0, high=1)
scene = ask_list("Things the robot can see", example="charger, sofa, person")
mind.add(MotivationalCodelet(mind, social, ("battery",), lambda b: social_level), "motivate")
mind.add(AttentionCodelet(mind), "attend")
mind.add(GoalCodelet(mind), "decide")
mind.add(GoalToState(mind), "decide")
mind.add(BehaviorNetworkCodelet(mind, net), "decide")
mind.add(World(mind, net), "act")
mind.add(AppraisalCodelet(mind), "feel")
mind.add(MoodCodelet(mind, rate=SETTINGS["mood_rate"], gain=SETTINGS["mood_gain"]), "feel")
mind.add(Sleep(mind), "sleep", every=SETTINGS["sleep_every"])

wm = WorkingMemory(capacity=SETTINGS["wm_capacity"], decay=SETTINGS["wm_decay"])
mind.write("wm", wm)
mind.write("battery", battery)
mind.write("state", set())
rng = __import__("random").Random(0)              # simulated camera features of what it sees
mind.write("features", {s: {"bright": round(rng.random(), 2), "size": round(rng.random(), 2)} for s in scene})
for c in range(14):
    mind.cycle()
    wm.put(f"cycle{c}", mind.read("behavior"))
    mood = mind.read("mood")
    print(f"cycle {c:2d}  goal={mind.read('goal').name:<14} behaviour={str(mind.read('behavior')):<14}"
          f" focus={mind.read('focus'):<8} mood={mood.label() if mood else '-':<8}"
          f" energy urgency={energy.activation:.2f}")
    if "charged" in mind.read("state"):
        break
print("forgotten during sleep stages:", mind.read("forgotten"))
print("\n" + to_mermaid(mind).split("\n")[0], "... (Mermaid diagram of the mind available via to_mermaid)")
