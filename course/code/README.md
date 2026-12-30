# Course code: run it yourself

One script per week of the Computational Intelligence course. Each one builds a small CoNSA
mind (codelets, memories and the Bloom cycle) for a problem from outside robotics, the same
mind that is shown on that week's "Beyond robotics" slides. The robot examples are in the
[tutorials](../../tutorials).

## Set up once

```
git clone https://github.com/stsbukhari/CoNSA.git
cd CoNSA
python -m pip install -e .
cd course/code
```

On Windows, use `py -m pip install -e .` if `python` is not found.

## Run a week

```
python w01_greenhouse_vent.py
```

Each script asks for its settings and inputs. Type your own answer, or press Enter to use
the example shown in brackets. To run with every example answer (for a quick check), set
`CONSA_EXAMPLES=1` first:

```
CONSA_EXAMPLES=1 python w01_greenhouse_vent.py        # macOS / Linux
set CONSA_EXAMPLES=1 && python w01_greenhouse_vent.py  # Windows cmd
```

| Week | Script | Method | Bloom stage(s) |
|---|---|---|---|
| 1 | `w01_greenhouse_vent.py` | codelets, activation and threshold | Remember, Apply |
| 2 | `w02_pharmacy_ontology.py` | ontology with inheritance, from a file | Understand |
| 3 | `w03_loan_rules.py` | production rules, forward chaining, explanation | Apply |
| 4 | `w04_churn_network.py` | neural network trained with backpropagation | Understand, Apply |
| 5 | `w05_rumour_reach.py` | message passing on a graph | Understand, Apply |
| 6 | `w06_fever_fuzzy.py` | fuzzy sets and the hedge "very" | Understand, Apply |
| 7 | `w07_sugeno_fan.py` | Sugeno fuzzy inference | Understand, Apply |
| 8 | `w08_exam_timetable_ga.py` | genetic algorithm | Evaluate, Create |
| 9 | `w09_car_pareto.py` | Pareto dominance | Remember, Evaluate |
| 10 | `w10_delivery_aco.py` | ant colony optimisation, with a baseline | Remember, Apply |
| 11 | `w11_hospital_fedavg.py` | federated averaging | Create |
| 12 | `w12_citation_check.py` | validity check of cited lines | Understand, Evaluate |
| 13 | `w13_vocabulary_actr.py` | ACT-R base-level activation | Remember, Evaluate |
| 14 | `w14_ablation.py` | paired ablation with a bootstrap interval | Understand, Apply |

## Change it

- Use your own data: every script asks for its data file. Copy a file in `data/`, change the
  rows, and give its name when asked.
- Every setting (thresholds, rates, seeds, rule tables) is asked for, not written in the code.
- Week 12 uses a simple word-overlap stand-in instead of a language model so that it runs on
  any laptop; the week 12 lab swaps in the toolkit's TinyLLM.

All data in `data/` are made up for teaching. They describe no real people, customers,
hospitals or products. The Bloom-based cognitive cycle follows Bukhari & Qazi (2021).
