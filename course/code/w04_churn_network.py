"""Week 4 · Will a customer leave? A small neural network trained here, used by a CoNSA mind.

Run it:   python w04_churn_network.py
The script trains a one-hidden-layer network with backpropagation on data/churn.csv
(made-up customers), reports accuracy on customers it did not train on, then lets a
CoNSA mind score a customer you describe (Understand) and decide on an offer (Apply).
"""
import csv
from pathlib import Path
import numpy as np
from consa import ConsaCodelet
from consa.cycle import bloom_mind, UNDERSTAND, APPLY
from consa.support import ask_number, ask_numbers, ask_text

HERE = Path(__file__).parent
rows = list(csv.reader(open(HERE / ask_text("Data file", "data/churn.csv"))))
names, data = rows[0][:-1], np.array(rows[1:], dtype=float)
HIDDEN = int(ask_number("Hidden units", 4, 1))
EPOCHS = int(ask_number("Training epochs", 2000, 1))
LR = ask_number("Learning rate", 0.1, 0)
SEED = int(ask_number("Random seed", 0))
TEST_SHARE = ask_number("Share of customers kept for testing (0 to 1)", 0.25, 0.05, 0.9)

rng = np.random.default_rng(SEED)
idx = rng.permutation(len(data))
n_test = int(len(data) * TEST_SHARE)
test, train = data[idx[:n_test]], data[idx[n_test:]]
mu, sd = train[:, :-1].mean(0), train[:, :-1].std(0) + 1e-9      # scale with training data only
X, y = (train[:, :-1] - mu) / sd, train[:, -1]

W1 = rng.normal(0, 0.5, (HIDDEN, X.shape[1])); b1 = np.zeros(HIDDEN)
W2 = rng.normal(0, 0.5, HIDDEN); b2 = 0.0
sig = lambda z: 1 / (1 + np.exp(-z))
for epoch in range(EPOCHS):                # full-batch gradient descent, cross-entropy loss
    H = np.tanh(X @ W1.T + b1)
    p = sig(H @ W2 + b2)
    g = (p - y) / len(y)                   # dLoss/dz at the output
    gW2, gb2 = H.T @ g, g.sum()
    gH = np.outer(g, W2) * (1 - H ** 2)
    W1 -= LR * gH.T @ X; b1 -= LR * gH.sum(0); W2 -= LR * gW2; b2 -= LR * gb2
    if epoch in (0, EPOCHS - 1):
        loss = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
        print(f"epoch {epoch + 1}: training loss {loss:.3f}")


def predict(x):
    return sig(np.tanh(W1 @ ((np.asarray(x) - mu) / sd) + b1) @ W2 + b2)


acc = np.mean([(predict(r[:-1]) >= 0.5) == r[-1] for r in test])
base = max(test[:, -1].mean(), 1 - test[:, -1].mean())
print(f"test accuracy {acc:.2f} on {len(test)} customers (always guessing the commoner answer: {base:.2f})")

TH = ask_number("Offer a discount when P(leave) is at least", 0.5, 0, 1)
ACTION = ask_text("What should the mind do then?", "offer a discount")


class Score(ConsaCodelet):                 # Understand: the network's estimate
    reads, writes = ("customer",), ("p_leave",)
    def proc(self):
        self.put("p_leave", float(predict(self.get("customer"))))


class Offer(ConsaCodelet):                 # Apply: fires only above the threshold
    reads, writes = ("p_leave",), ("action",)
    def calculate_activation(self):
        self.activation = self.get("p_leave", 0.0)
    def proc(self):
        self.put("action", ACTION)


m = bloom_mind(["customer", "p_leave", "action"])
m.add(Score(m), UNDERSTAND)
m.add(Offer(m, threshold=TH), APPLY)
m.write("customer", ask_numbers(f"Your customer ({', '.join(names)})", "1.0, 3, 2.5"))
m.cycle()
print("P(leave) =", round(m.read("p_leave"), 3), "| action:", m.read("action"))
