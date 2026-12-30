"""Week 3 · Loan rules: production rules with forward chaining inside a CoNSA mind (Apply).

Run it:   python w03_loan_rules.py
You choose the rule settings and the applicant's numbers. explain() prints which rule fired
on which facts, so a reader can check the decision. Made-up case, not real lending advice.
"""
from consa import ConsaCodelet
from consa.cycle import bloom_mind, APPLY
from consa.representation.rules.production import make_rule, forward_chain, explain
from consa.support import ask_number

K = ask_number("Income must be at least K times the instalment; K =", 3, 0)
MAX_LOANS = ask_number("Most open loans allowed", 2, 0)


def affordable(ctx):                       # R1: IF income >= K x instalment THEN affordable
    a = ctx["case"]
    return {("affordable",)} if a["income"] >= K * a["instalment"] else set()


def not_overloaded(ctx):                   # R2: IF open loans <= MAX_LOANS THEN not_overloaded
    return {("not_overloaded",)} if ctx["case"]["open_loans"] <= MAX_LOANS else set()


def approve(ctx):                          # R3: IF affordable AND not_overloaded THEN approve
    f = ctx["facts"]
    return {("approve",)} if ("affordable",) in f and ("not_overloaded",) in f else set()


RULES = [make_rule("R1_affordable", affordable), make_rule("R2_not_overloaded", not_overloaded),
         make_rule("R3_approve", approve)]


class Decide(ConsaCodelet):                # Apply: run the rules to a fixed point
    reads, writes = ("case",), ("facts", "firings")
    def proc(self):
        facts, firings = forward_chain(set(), RULES, case=self.get("case"))
        self.put("facts", facts)
        self.put("firings", firings)


m = bloom_mind(["case", "facts", "firings"])
m.add(Decide(m), APPLY)
m.write("case", {"income": ask_number("Monthly income (thousand rupees)", 300, 0),
                 "instalment": ask_number("Monthly instalment (thousand rupees)", 90, 0),
                 "open_loans": ask_number("Open loans now", 1, 0)})
m.cycle()
print("facts:", sorted(m.read("facts")))
print(explain(m.read("firings")))
