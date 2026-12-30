"""Small made-up worlds for the course's intelligent agents.

Nothing here is real data. Each world is a short, seeded simulation so that a whole class
gets the same numbers, and every setting can be changed by the caller.

    mail_stream   messages for an email-triage agent (is this message urgent?)
    Room          a room heated by a thermostat agent (comfort and energy over a day)
    sites         places a tour-planning agent has to visit
"""
import csv
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
FEATURES = ["sender_importance", "hours_waiting", "links", "deadline_score", "length_kwords"]


def mail_kinds(path=None):
    """Kinds of sender, read from a CSV file (kind, importance, links_mean, deadline_rate)."""
    rows = csv.DictReader(open(path or HERE / "data" / "mail_kinds.csv"))
    return {r["kind"]: (float(r["importance"]), float(r["links_mean"]), float(r["deadline_rate"])) for r in rows}


# The hidden urgency rule and its settings. Students may change any of them.
RULE = dict(deadline_after_h=4, deadline_before_h=48, deadline_min_importance=0.35,
            vip_importance=0.75, vip_within_h=12)


def urgent_rule(x, rule=None):
    """The rule that decides urgency (the agent never sees it, it only sees labels).
    Urgent if a deadline message from a fairly important sender has waited a while but not too
    long, or if a very important sender wrote recently. It is not linear in the features."""
    r = RULE if rule is None else rule
    imp, hours, links, dead, length = x
    deadline = dead > 0 and r["deadline_after_h"] < hours < r["deadline_before_h"] and imp > r["deadline_min_importance"]
    vip = imp > r["vip_importance"] and hours < r["vip_within_h"]
    return bool(deadline or vip)


def mail_stream(n, seed=0, kinds=None, noise=0.03, rule=None):
    """n messages: X has the five FEATURES, y is 1 for urgent. Senders are drawn from kinds."""
    table = mail_kinds() if kinds is None else kinds
    names = list(table)
    rng = np.random.default_rng(seed)
    X, y, who = [], [], []
    for _ in range(n):
        k = names[rng.integers(len(names))]
        imp0, links0, rate = table[k]
        x = [float(np.clip(imp0 * rng.uniform(0.8, 1.2), 0, 1)),
             float(rng.uniform(0, 72)),
             float(rng.poisson(links0)),
             float(rng.uniform(0.5, 1.0)) if rng.random() < rate else 0.0,
             float(rng.lognormal(-0.7, 0.6))]
        label = urgent_rule(x, rule)
        if rng.random() < noise:
            label = not label
        X.append(x); y.append(int(label)); who.append(k)
    return np.array(X), np.array(y), who


class Room:
    """A room that loses heat to the outside and gains it from a heater (power 0 to 1).

    Simple first-order model: dT/dt = (T_out - T) / tau + gain * power. Time step in minutes.
    """

    def __init__(self, setpoint=21.0, tau_h=5.0, gain_c_per_h=6.0, occupied=(7, 23), step_min=5, band=0.5):
        self.setpoint, self.tau, self.gain = setpoint, tau_h, gain_c_per_h
        self.occupied, self.step, self.band = occupied, step_min, band

    def outside(self, day_seed):
        rng = np.random.default_rng(day_seed)
        base, amp = rng.uniform(-4, 12), rng.uniform(3, 7)
        return lambda h: base + amp * math.sin((h - 9) / 24 * 2 * math.pi)

    def day(self, policy, day_seed):
        """Run 24 hours. policy(error_c, outside_c) -> power in [0, 1].
        Returns comfort (share of occupied time within the band) and energy (heater-hours)."""
        out = self.outside(day_seed)
        T, dt = out(0) + 8.0, self.step / 60
        inside = total = 0
        energy = 0.0
        for k in range(int(24 / dt)):
            h = k * dt
            p = float(np.clip(policy(self.setpoint - T, out(h)), 0, 1))
            T += dt * ((out(h) - T) / self.tau + self.gain * p)
            energy += p * dt
            if self.occupied[0] <= h < self.occupied[1]:
                total += 1
                inside += abs(T - self.setpoint) <= self.band
        return inside / total, energy

    def score(self, policy, days, energy_weight=0.01):
        """Mean comfort minus energy_weight times mean heater-hours, over the given day seeds."""
        r = [self.day(policy, d) for d in days]
        c = float(np.mean([a for a, _ in r])); e = float(np.mean([b for _, b in r]))
        return c - energy_weight * e, c, e


def sites(n, seed=0, size_km=10.0):
    """n places plus a start point (index 0) in a square of side size_km."""
    rng = np.random.default_rng(seed)
    return np.vstack([[size_km / 2, size_km / 2], rng.uniform(0, size_km, (n, 2))])


def _value(text):
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def shop_knowledge(path=None):
    """The shop agent's semantic network (head, relation, tail, weight) from a CSV file."""
    from consa.robotics.mini_kb import mini_kb
    return mini_kb(str(path or HERE / "data" / "shop_kb.csv"))


def shop_ontology(path=None):
    """The shop agent's product ontology: class, parent, slots as key=value;key=value."""
    from consa.representation.ontology import Ontology
    onto = Ontology()
    for r in csv.DictReader(open(path or HERE / "data" / "shop_ontology.csv")):
        slots = dict(kv.split("=", 1) for kv in r["slots"].split(";")) if r["slots"] else {}
        onto.cls(r["class"], parent=r["parent"] or None, **{k: _value(v) for k, v in slots.items()})
    return onto


def refund_rules():
    """Refund rules of the shop agent. Every limit is read from a frame: the order's product
    class gives return_days, returnable, needs_receipt and warranty_months; the agent's own
    frame gives refund_limit. No product or number is written in a rule."""
    from consa.representation.rules import make_rule

    def orders(ctx):
        return [f[1] for f in ctx["facts"] if f[0] == "decided"]

    def slot(ctx, o, name):
        return ctx["frames"][o].slot(name)

    r1 = make_rule("R1_window", lambda c: {("outside_window", o, f"{slot(c, o, 'days_since_purchase')} days > {slot(c, o, 'return_days')}-day window")
                   for o in orders(c) if slot(c, o, "days_since_purchase") > slot(c, o, "return_days")},
                   "IF decided(o) AND days(o) > return_days(o) THEN outside_window(o)")
    r2 = make_rule("R2_returnable", lambda c: {("not_returnable", o, "class says returnable = no")
                   for o in orders(c) if slot(c, o, "returnable") == "no"},
                   "IF decided(o) AND returnable(o) = no THEN not_returnable(o)")
    r3 = make_rule("R3_receipt", lambda c: {("missing_receipt", o, "receipt needed") for o in orders(c)
                   if slot(c, o, "needs_receipt") == "yes" and slot(c, o, "has_receipt") != "yes"},
                   "IF decided(o) AND needs_receipt(o) AND NOT has_receipt(o) THEN missing_receipt(o)")
    r4 = make_rule("R4_limit", lambda c: {("escalate", o, f"{slot(c, o, 'price')} > limit {c['agent'].slot('refund_limit')}")
                   for o in orders(c) if slot(c, o, "price") > c["agent"].slot("refund_limit")},
                   "IF decided(o) AND price(o) > refund_limit(agent) THEN escalate(o)")
    blocks = ("outside_window", "not_returnable", "missing_receipt")
    r5 = make_rule("R5_refuse", lambda c: {("refuse_refund", f[1], f[0]) for f in c["facts"] if f[0] in blocks},
                   "IF outside_window(o) OR not_returnable(o) OR missing_receipt(o) THEN refuse_refund(o)")
    r6 = make_rule("R6_repair", lambda c: {("offer_repair", f[1], f"{slot(c, f[1], 'months_since_purchase')} of {slot(c, f[1], 'warranty_months')} warranty months")
                   for f in c["facts"] if f[0] == "refuse_refund"
                   and slot(c, f[1], "months_since_purchase") <= slot(c, f[1], "warranty_months")},
                   "IF refuse_refund(o) AND months(o) <= warranty_months(o) THEN offer_repair(o)")
    return [r1, r2, r3, r4, r5, r6]
