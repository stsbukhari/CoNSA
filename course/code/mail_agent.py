"""Weeks 4 and 11 · An email-triage agent whose network is trained by federated averaging.

Run it:   python mail_agent.py
Each user's assistant keeps that user's mail (made up by agentworlds.mail_stream) on the phone.
Users get mail from different kinds of sender, so their data differ (non-IID). FedAvg trains one
5-16-1 network: every round the assistants train locally for E steps and send back weights only.
The shared network then works inside a CoNSA mind:
  Remember   Inbox    the new message's five features
  Understand Score    p(urgent) from the shared network
  Apply      Triage   rule R_urgent: IF p_urgent(m) >= THRESH THEN flag_urgent(m)
"""
import numpy as np
from consa import ConsaCodelet
from consa.cycle import bloom_mind, REMEMBER, UNDERSTAND, APPLY
from consa.representation.rules import make_rule, forward_chain, explain
from consa.support import ask_number
from agentworlds import mail_stream, mail_kinds, FEATURES

K = int(ask_number("Number of users", 5, 1))
N = int(ask_number("Messages per user", 400, 10))
ROUNDS = int(ask_number("Communication rounds", 300, 1))
E = int(ask_number("Local steps per round (E)", 5, 1))
THRESH = ask_number("Flag as urgent when p(urgent) is at least", 0.5, 0, 1)
SEED = int(ask_number("Random seed", 0))

KINDS = mail_kinds()
SCALE = np.array([1.0, 72.0, 5.0, 1.0, 3.0])      # fixed feature ranges, so no user needs another's data
order = sorted(KINDS, key=lambda k: -KINDS[k][0])  # users differ by the kinds of sender they hear from
groups = [order[i * len(order) // K:(i + 1) * len(order) // K] for i in range(K)]


def data(kinds, n, seed):
    X, y, who = mail_stream(n, seed=seed, kinds={k: KINDS[k] for k in kinds})
    return X / SCALE, y.astype(float), who


users = [data(g, N, 1000 * (k + 1) + SEED) for k, g in enumerate(groups)]
sig = lambda z: 1 / (1 + np.exp(-z))


def init(seed, h=16):
    r = np.random.RandomState(seed)
    return [r.randn(len(FEATURES), h) * 0.5, np.zeros(h), r.randn(h) * 0.5, np.zeros(1)]


def predict(P, X):
    W1, b1, W2, b2 = P
    return sig(np.tanh(X @ W1 + b1) @ W2 + b2)


def step(P, X, y, lr=1.0):                         # one full-batch gradient step (week 4)
    W1, b1, W2, b2 = P
    h = np.tanh(X @ W1 + b1); d2 = (sig(h @ W2 + b2) - y) / len(y)
    dh = np.outer(d2, W2) * (1 - h ** 2)
    return [W1 - lr * X.T @ dh, b1 - lr * dh.sum(0), W2 - lr * h.T @ d2, b2 - lr * d2.sum()]


G = init(SEED)
for t in range(ROUNDS):                            # FedAvg: weights travel, mail does not
    new, sizes = [], []
    for X, y, _ in users:
        P = [w.copy() for w in G]
        for _ in range(E):
            P = step(P, X, y)
        new.append(P); sizes.append(len(y))
    G = [sum(n * P[i] for n, P in zip(sizes, new)) / sum(sizes) for i in range(len(G))]

why = "p(urgent) {:.2f} >= {}"
R_urgent = make_rule("R_urgent", lambda c: {
    ("flag_urgent", m, why.format(p, c["thresh"]))
    for m, p in c["scores"].items() if p >= c["thresh"]},
    "IF p_urgent(m) >= THRESH THEN flag_urgent(m)")


class Inbox(ConsaCodelet):                         # Remember
    reads, writes = ("message",), ("x",)
    def proc(self):
        self.put("x", np.asarray(self.get("message")["x"]))


class Score(ConsaCodelet):                         # Understand
    reads, writes = ("x", "weights"), ("p",)
    def proc(self):
        self.put("p", float(predict(self.get("weights"), self.get("x")[None])[0]))


class Triage(ConsaCodelet):                        # Apply: the network's output goes through a rule
    reads, writes = ("p", "message", "thresh"), ("flags", "why")
    def proc(self):
        mid = self.get("message")["id"]
        facts, firings = forward_chain(set(), [R_urgent], scores={mid: self.get("p")}, thresh=self.get("thresh"))
        self.put("flags", sorted(f[1] for f in facts if f[0] == "flag_urgent"))
        self.put("why", explain(firings) if firings else "no rule fired")


m = bloom_mind(["message", "x", "weights", "p", "thresh", "flags", "why"])
m.add(Inbox(m), REMEMBER); m.add(Score(m), UNDERSTAND); m.add(Triage(m), APPLY)
m.write("weights", G); m.write("thresh", THRESH)

Xt, yt, who = data(list(KINDS), 1500, 10 ** 6 + SEED)  # new mail from every kind of sender
right, shown = 0, False
for i in range(len(yt)):
    m.write("message", dict(id=f"msg_{i}", x=Xt[i])); m.cycle()
    flagged = len(m.read("flags")) > 0
    right += flagged == bool(yt[i])
    if i < 2 or (flagged and not shown):           # two messages, then the first one flagged
        print(f"msg_{i} from {who[i]}: p(urgent) {m.read('p'):.2f} | {m.read('why')}")
        shown = shown or flagged
print(f"accuracy on {len(yt)} new messages: {right / len(yt):.3f} "
      f"(always 'not urgent' scores {1 - yt.mean():.3f})")
