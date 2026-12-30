"""Week 11 · Hospitals that train one model together with FedAvg, in the Create stage of a CoNSA mind.

Run it:   python w11_hospital_fedavg.py
Each hospital file (made up) predicts length of stay from age and BMI. Each hospital trains
a linear model on its own rows and sends only its weights and its row count. FedAvg waits
until all K hospitals have reported, then averages the weights by row count.
Because the data are simulated, the script can also fit all rows pooled for comparison;
a real federation could not do that.
"""
import csv
from pathlib import Path
import numpy as np
from consa import ConsaCodelet
from consa.cycle import bloom_mind, CREATE
from consa.support import ask_number, ask_text

HERE = Path(__file__).parent
FILES = [f.strip() for f in ask_text("Hospital files, separated by commas",
                                     "data/hospital_A.csv, data/hospital_B.csv, data/hospital_C.csv").split(",") if f.strip()]
ROUNDS = int(ask_number("Federated rounds", 200, 1))
LOCAL_STEPS = int(ask_number("Local gradient steps per round", 5, 1))
LR = ask_number("Learning rate", 0.01, 0)


def load(f):
    a = np.array(list(csv.reader(open(HERE / f)))[1:], dtype=float)
    return np.c_[np.ones(len(a)), a[:, :-1]], a[:, -1]       # bias column, features; target


class Site:
    def __init__(self, f):
        self.X, self.y = load(f)
        self.n = len(self.y)
    def train(self, w):                    # local gradient descent on squared error
        w = np.array(w, dtype=float)
        for _ in range(LOCAL_STEPS):
            w -= LR * 2 * self.X.T @ (self.X @ w - self.y) / self.n
        return w
    def mse(self, w):
        return float(np.mean((self.X @ w - self.y) ** 2))


SITES = [Site(f) for f in FILES]
K = len(SITES)


class FedAvg(ConsaCodelet):                # Create
    reads, writes = ("updates",), ("global",)
    def calculate_activation(self):        # 1.0 only when all K hospitals have reported
        self.activation = len(self.get("updates", [])) / K
    def proc(self):
        n = np.array([u["n"] for u in self.get("updates")])
        W = np.array([u["w"] for u in self.get("updates")])
        self.put("global", (n[:, None] * W).sum(0) / n.sum())


m = bloom_mind(["updates", "global"])
m.add(FedAvg(m, threshold=1.0), CREATE)
w = np.zeros(SITES[0].X.shape[1])
for r in range(ROUNDS):
    updates = []
    for site in SITES:                     # weights and counts only, never the rows
        updates.append(dict(n=site.n, w=site.train(w)))
        m.write("updates", list(updates)); m.cycle()
    w = m.read("global")
    if r % max(1, ROUNDS // 5) == 0 or r == ROUNDS - 1:
        print(f"round {r + 1}: weights {np.round(w, 3)}, error per hospital",
              [round(s.mse(w), 2) for s in SITES])
X = np.vstack([s.X for s in SITES]); y = np.concatenate([s.y for s in SITES])
print("pooled least squares (simulation only):", np.round(np.linalg.lstsq(X, y, rcond=None)[0], 3))
