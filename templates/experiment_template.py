"""Experiment template for CoNSA. Copy this file, then edit the four marked sections.

Run:  python experiment_template.py
Out:  results.csv (one row per request) and a summary printed per condition.
See docs/experiment_guide.md for the reporting checklist.
"""
import csv
import platform
import statistics

import consa
from consa.robotics import ReferenceAgent, ToyWorld
from consa.robotics.dataset import generate
from consa.robotics.mini_kb import mini_kb

# 1. QUESTION (one sentence, written before running) -------------------------------------------
QUESTION = "Does episodic recall improve accuracy for repeated situations?"

# 2. CONDITIONS: change one thing at a time --------------------------------------------------
CONDITIONS = {
    "full": {},
    "no_episodic": {"use_episodic": False},
}
ROBOT = "ur5"                       # "ur5", "mybuddy" or "baxter"

# 3. DATA AND SEEDS (decided in advance) --------------------------------------------------------
SEEDS = [0, 1, 2]
N_REQUESTS = 60


def data_for(seed):
    """Generated requests: labels follow the generator. Replace with real requests for claims about people."""
    return generate(N_REQUESTS, seed=seed)


# 4. MEASURES: one row per request -----------------------------------------------------------
def measure(request, table, out):
    return {
        "decided": out["decided_label"],
        "wanted": request["wanted"],
        "correct": int(out["decided_label"] == request["wanted"]),
        "outcome": out["outcome"],
        "decided_by": out["decided_by"],
    }


PRIMARY = "correct"                 # the measure that answers the question


def main(path="results.csv"):
    rows = []
    for seed in SEEDS:
        data = data_for(seed)
        for cond, kw in CONDITIONS.items():
            agent = ReferenceAgent(robot=ROBOT, net=mini_kb(), **kw)
            for i, (rq, table) in enumerate(data):
                out = agent.handle(rq, ToyWorld(table))
                rows.append(dict(seed=seed, condition=cond, request=i, **measure(rq, table, out)))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

    print(f"Question: {QUESTION}")
    print(f"CoNSA {consa.__version__}, Python {platform.python_version()}, robot {ROBOT}, "
          f"seeds {SEEDS}, {N_REQUESTS} requests per seed. Raw rows: {path}")
    for cond in CONDITIONS:
        per_seed = [statistics.mean(r[PRIMARY] for r in rows if r["condition"] == cond and r["seed"] == s)
                    for s in SEEDS]
        spread = statistics.stdev(per_seed) if len(per_seed) > 1 else 0.0
        print(f"  {cond:12} {PRIMARY} = {statistics.mean(per_seed):.3f} ± {spread:.3f} (sd over seeds)")
    return rows


if __name__ == "__main__":
    main()
