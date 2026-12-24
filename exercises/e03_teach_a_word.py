"""E03 · Teach the robot a new word                       level 1 (Understand) · 1 point · tutorial T04

The robot knows nothing about painting, so for "I want to paint" it abstains. Add one or more
edges to its semantic network so that it chooses the marker from a table with a cup, a marker,
an apple and a book, without breaking "I am thirsty" (which must still give the cup).

net.add(head, relation, tail, weight) adds an edge. Use ConceptNet's relation names
(UsedFor, CapableOf, RelatedTo, AtLocation, CausesDesire, ...). Words are lower case.

Check your work:  python exercises/check.py e03
Then answer: what does the robot do for "I want to draw"? Why?
"""
from consa.robotics.mini_kb import mini_kb


def teach(net):
    """Add your edges to net and return it."""
    raise NotImplementedError("TODO")


def taught_net():
    return teach(mini_kb())
