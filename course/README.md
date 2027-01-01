# Computational Intelligence: lecture slides

Slides for a 14-week Masters course in Computational Intelligence (MSCS / MSAI, Spring 2027) at the
Faculty of Information Technology & Computer Science, University of Central Punjab, Lahore.
Instructor: Dr. Syed Tanweer Shah Bukhari.

The labs use the CoNSA toolkit: https://github.com/stsbukhari/CoNSA

Each file is an editable PowerPoint deck with speaker notes: text, tables, boxes and charts are
PowerPoint shapes. Worked examples on the board appear step by step, one click per step, and the
animation of each week is a short video that starts by itself and loops. The decks use Segoe UI and
Consolas, which come with Windows.

Each week is one 3-hour session, and all three hours are lecture and class activities. The third slide of
each deck gives the time plan: opening and recap, two theory parts with a short pair exercise each, a
10-minute break, the method inside a CoNSA agent and in other fields, then "Part 3 · On the board": an animation of the
method, a worked example small enough to solve on the board, and two class activities that students solve
themselves. The session ends with a quiz and an exit ticket. Answers to the quizzes, pair exercises and
class activities are not in the speaker notes here.

The examples are intelligent software agents: a shop assistant (weeks 2, 3 and 5), an email triage
assistant (weeks 4, 11 and 12), a thermostat (weeks 6 to 10) and a delivery planner (week 10). A short
card in some weeks shows that the same methods also run on robots; the robot material is in the
[tutorials](../tutorials) and [examples](../examples).

Students run the code at home. Every week has one script in [code/](code) that builds that week's CoNSA
mind (shop, mail, thermostat, greenhouse, pharmacy, loans, timetables, hospitals and more) and asks
for the student's own inputs; [code/README.md](code/README.md) explains how to install and run it. The
labs use the [tutorials](../tutorials) and [exercises](../exercises) in this repository. The example data
are made up, and the slides and scripts say so.

| Week | Topic | PowerPoint slides |
|---|---|---|
| 1 | [Introduction, CoNSA and the Bloom cycle](slides/CI_Week01_Introduction_CoNSA_and_the_Bloom_cycle.pptx) | 42 |
| 2 | [Knowledge representation I](slides/CI_Week02_Knowledge_representation_I.pptx) | 38 |
| 3 | [Knowledge representation II](slides/CI_Week03_Knowledge_representation_II.pptx) | 39 |
| 4 | [Neural networks](slides/CI_Week04_Neural_networks.pptx) | 38 |
| 5 | [Graph neural networks](slides/CI_Week05_Graph_neural_networks.pptx) | 37 |
| 6 | [Fuzzy sets](slides/CI_Week06_Fuzzy_sets.pptx) | 36 |
| 7 | [Fuzzy inference and ANFIS](slides/CI_Week07_Fuzzy_inference_and_ANFIS.pptx) | 36 |
| – | Midterm | |
| 8 | [Genetic algorithms](slides/CI_Week08_Genetic_algorithms.pptx) | 40 |
| 9 | [CMA-ES and multi-objective evolution](slides/CI_Week09_CMA_ES_and_multi_objective_evolution.pptx) | 38 |
| 10 | [Swarm intelligence: PSO and ACO](slides/CI_Week10_Swarm_intelligence_PSO_and_ACO.pptx) | 37 |
| 11 | [Federated learning for agents](slides/CI_Week11_Federated_learning_for_agents.pptx) | 40 |
| 12 | [Small language models in an agent](slides/CI_Week12_Small_language_models_in_an_agent.pptx) | 37 |
| 13 | [Cognitive architectures, from Soar to CoNSA](slides/CI_Week13_Cognitive_architectures_from_Soar_to_CoNSA.pptx) | 37 |
| 14 | [Advanced topics and project presentations](slides/CI_Week14_Advanced_topics_and_project_presentations.pptx) | 37 |

All results shown on the slides were computed for the lectures with the CoNSA toolkit and the course's
made-up agent worlds ([code/agentworlds.py](code/agentworlds.py)).
The Bloom-based cognitive cycle follows Bukhari & Qazi (2021), Electronics 10(18), 2216.
