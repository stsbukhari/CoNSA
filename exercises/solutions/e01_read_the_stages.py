"""E01 · Read the stages                                  level 1 (Remember) · 1 point · tutorial T08

Goal: find out which codelets ran in each Bloom stage of one request.

`result["stages"]` maps every stage name ("remember", "understand", ...) to a list of
(codelet name, note) pairs, one for each codelet that ran in that stage.

The checker makes up a new request and table each time it runs, so your functions must work for
any result record. To try your own, run this file: it asks for a request and objects.

Check your work:  python exercises/check.py e01
Then answer: in a run where the grasp works the first time, why does nothing run in "analyze"?
(Look at docs/bloom_cycle.md.)
"""
from consa.robotics import ReferenceAgent, ToyWorld, measured_table
from consa.robotics.mini_kb import mini_kb


def run_once(request, table, robot="ur5"):
    """Run the reference agent once and return its result record (this part is done for you)."""
    return ReferenceAgent(robot=robot, net=mini_kb()).handle(request, ToyWorld(table))


def codelets_that_ran(result, stage):
    """Names of the codelets that ran in one stage, in order. Example: ['PerceptionCodelet']."""
    return [name for name, _note in result["stages"][stage]]


def stages_where_nothing_ran(result):
    """The names of the stages in which no codelet ran."""
    return [st for st, items in result["stages"].items() if not items]


if __name__ == "__main__":
    from consa.support import ask_list, ask_text
    r = run_once(dict(utterance=ask_text("Your request", example="I want to read")),
                 measured_table(ask_list("Objects", example="book, cup, phone")))
    for st in r["stages"]:
        print(st, codelets_that_ran(r, st))
    print("nothing ran in:", stages_where_nothing_ran(r))
