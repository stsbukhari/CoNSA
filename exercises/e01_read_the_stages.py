"""E01 · Read the stages                                  level 1 (Remember) · 1 point · tutorial T08

Goal: find out which codelets ran in each Bloom stage of one request.

`result["stages"]` maps every stage name ("remember", "understand", ...) to a list of
(codelet name, note) pairs, one for each codelet that ran in that stage.

Check your work:  python exercises/check.py e01
Then answer: why did nothing run in "analyze" in this run? (Look at docs/bloom_cycle.md.)
"""
from consa.robotics import ReferenceAgent, ToyWorld
from consa.robotics.mini_kb import mini_kb

TABLE = [dict(name="cup_1", label="cup", distance_m=0.30, grasp_width_m=0.05),
         dict(name="book_1", label="book", distance_m=0.25, grasp_width_m=0.03)]


def run_once():
    """Run the reference agent once and return its result record (this part is done for you)."""
    agent = ReferenceAgent(robot="ur5", net=mini_kb())
    return agent.handle(dict(utterance="I am thirsty", time="morning", wanted="cup"), ToyWorld(TABLE))


def codelets_that_ran(result, stage):
    """Names of the codelets that ran in one stage, in order. Example: ['PerceptionCodelet']."""
    raise NotImplementedError("TODO")


def stages_where_nothing_ran(result):
    """The names of the stages in which no codelet ran."""
    raise NotImplementedError("TODO")
