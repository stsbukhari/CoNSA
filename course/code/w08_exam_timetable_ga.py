"""Week 8 · An exam timetable evolved by a genetic algorithm, in the Create stage of a CoNSA mind.

Run it:   python w08_exam_timetable_ga.py
data/enrolments.csv (made up) lists which student sits which exam. A clash is one student
with two exams in the same slot. Evaluate counts clashes; Create runs the GA only when
there are clashes; the next cycle's Evaluate judges the new timetable.
"""
import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np
from consa import ConsaCodelet
from consa.cycle import bloom_mind, EVALUATE, CREATE
from consa.support import ask_number, ask_text

HERE = Path(__file__).parent
by_student = defaultdict(set)
for student, exam in list(csv.reader(open(HERE / ask_text("Enrolment file", "data/enrolments.csv"))))[1:]:
    by_student[student].add(exam)
EXAMS = sorted({e for s in by_student.values() for e in s})
SLOTS = int(ask_number("Number of exam slots", 4, 1))
POP = int(ask_number("Population size", 30, 2))
GENS = int(ask_number("Generations", 60, 1))
MUT = ask_number("Mutation rate per gene", 0.1, 0, 1)
SEED = int(ask_number("Random seed", 0))
ROUNDS = int(ask_number("How many times may Create evolve a new timetable?", 1, 1))
rng = np.random.default_rng(SEED)


def clashes(t, students):                  # t[i] = slot of EXAMS[i]
    return sum(t[EXAMS.index(a)] == t[EXAMS.index(b)]
               for exams in students.values() for a, b in combinations(sorted(exams), 2))


def tournament(P, f, k=2):
    i = rng.choice(len(P), k, replace=False)
    return P[i[np.argmax(f[i])]]


def ga(fitness):                           # tournament, uniform crossover, random-reset mutation, elitism
    P = rng.integers(0, SLOTS, (POP, len(EXAMS)))
    f = np.array([fitness(x) for x in P])
    for gen in range(GENS):
        kids = [P[np.argmax(f)].copy()]    # keep the best
        while len(kids) < POP:
            a, b = tournament(P, f), tournament(P, f)
            child = np.where(rng.random(len(EXAMS)) < 0.5, a, b)
            mutate = rng.random(len(EXAMS)) < MUT
            child[mutate] = rng.integers(0, SLOTS, mutate.sum())
            kids.append(child)
        P = np.array(kids)
        f = np.array([fitness(x) for x in P])
        if gen % max(1, GENS // 5) == 0:
            print(f"generation {gen + 1}: best clashes {-f.max():.0f}, mean {-f.mean():.1f}")
    return P[np.argmax(f)]


class CountClashes(ConsaCodelet):          # Evaluate
    reads, writes = ("timetable", "students"), ("clashes",)
    def proc(self):
        self.put("clashes", int(clashes(self.get("timetable"), self.get("students"))))


class Evolve(ConsaCodelet):                # Create: only when the timetable is not yet good
    reads, writes = ("clashes", "students", "rounds"), ("timetable", "rounds")
    def calculate_activation(self):
        self.activation = 1.0 if self.get("clashes") and self.get("rounds", 0) < ROUNDS else 0.0
    def proc(self):
        self.put("timetable", ga(lambda t: -clashes(t, self.get("students"))))
        self.put("rounds", self.get("rounds", 0) + 1)


m = bloom_mind(["timetable", "students", "clashes", "rounds"])
m.add(CountClashes(m), EVALUATE)
m.add(Evolve(m), CREATE)
m.write("students", dict(by_student))
m.write("timetable", rng.integers(0, SLOTS, len(EXAMS)))      # a random first timetable
for c in range(ROUNDS + 1):                 # judge, improve, judge again
    m.cycle()
    print(f"cycle {c + 1}: Evaluate counted {m.read('clashes')} clashes")
print({e: int(s) + 1 for e, s in zip(EXAMS, m.read("timetable"))})
