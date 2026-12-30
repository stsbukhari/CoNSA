"""Week 10 · A delivery route found by ant colony optimisation, in the Apply stage of a CoNSA mind.

Run it:   python w10_delivery_aco.py
data/stops.csv (made up) gives x, y in km; the first row is the depot. The colony builds
tours that leave the depot, visit every stop once and come back. The script also prints the
nearest-neighbour tour, a simple baseline, so you can see whether the colony did better.
"""
import csv
from pathlib import Path
import numpy as np
from consa import ConsaCodelet
from consa.cycle import bloom_mind, REMEMBER, APPLY
from consa.support import ask_number, ask_text

HERE = Path(__file__).parent
FILE = HERE / ask_text("Stops file", "data/stops.csv")
ANTS = int(ask_number("Ants", 20, 1))
ITERS = int(ask_number("Iterations", 100, 1))
ALPHA = ask_number("Pheromone weight alpha", 1.0, 0)
BETA = ask_number("Distance weight beta", 3.0, 0)
RHO = ask_number("Evaporation rate rho (0 to 1)", 0.5, 0, 1)
rng = np.random.default_rng(int(ask_number("Random seed", 0)))


def length(tour, D):
    return sum(D[a, b] for a, b in zip(tour, tour[1:] + tour[:1]))


def aco(P):                                # Ant System (Dorigo et al., 1996)
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    eta = 1 / (D + np.eye(len(P)))         # closeness; the diagonal is never used
    tau = np.ones_like(D)
    best, best_len = None, np.inf
    for it in range(ITERS):
        tours = []
        for _ in range(ANTS):
            tour, left = [0], set(range(1, len(P)))
            while left:
                i, cand = tour[-1], np.array(sorted(left))
                w = tau[i, cand] ** ALPHA * eta[i, cand] ** BETA
                j = int(rng.choice(cand, p=w / w.sum()))
                tour.append(j); left.remove(j)
            tours.append((length(tour, D), tour))
        tau *= 1 - RHO                     # evaporate, then deposit 1/length on each edge used
        for L, t in tours:
            for a, b in zip(t, t[1:] + t[:1]):
                tau[a, b] += 1 / L; tau[b, a] += 1 / L
        L, t = min(tours)
        if L < best_len:
            best, best_len = t, L
    return best, best_len, D


def nearest_neighbour(D):
    tour, left = [0], set(range(1, len(D)))
    while left:
        j = min(left, key=lambda k: D[tour[-1], k]); tour.append(j); left.remove(j)
    return tour


class Stops(ConsaCodelet):                 # Remember
    reads, writes = ("file",), ("names", "stops")
    def proc(self):
        rows = list(csv.reader(open(self.get("file"))))[1:]
        self.put("names", [r[0] for r in rows])
        self.put("stops", np.array([[float(r[1]), float(r[2])] for r in rows]))


class Route(ConsaCodelet):                 # Apply
    reads, writes = ("stops",), ("route", "km", "baseline_km")
    def proc(self):
        tour, km, D = aco(self.get("stops"))
        self.put("route", tour); self.put("km", round(km, 2))
        nn = length(nearest_neighbour(D), D)
        self.put("baseline_km", round(nn, 2))


m = bloom_mind(["file", "names", "stops", "route", "km", "baseline_km"])
m.add(Stops(m), REMEMBER)
m.add(Route(m), APPLY)
m.write("file", FILE)
m.cycle()
names = m.read("names")
print("route:", " -> ".join(names[i] for i in m.read("route") + [0]))
print("colony:", m.read("km"), "km | nearest neighbour:", m.read("baseline_km"), "km")
