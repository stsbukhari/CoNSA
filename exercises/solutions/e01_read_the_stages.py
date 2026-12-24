"""E01 · Read the stages (level 1: Remember). Solution."""
from consa.robotics import ReferenceAgent, ToyWorld
from consa.robotics.mini_kb import mini_kb

TABLE = [dict(name="cup_1", label="cup", distance_m=0.30, grasp_width_m=0.05),
         dict(name="book_1", label="book", distance_m=0.25, grasp_width_m=0.03)]


def run_once():
    """Run the reference agent once and return its result record."""
    agent = ReferenceAgent(robot="ur5", net=mini_kb())
    return agent.handle(dict(utterance="I am thirsty", time="morning", wanted="cup"), ToyWorld(TABLE))


def codelets_that_ran(result, stage):
    """Names of the codelets that ran in one stage, in order."""
    return [name for name, _note in result["stages"][stage]]


def stages_where_nothing_ran(result):
    """The stages in which no codelet ran."""
    return [st for st, items in result["stages"].items() if not items]
