"""E03 · Teach the robot a new word (level 1: Understand). Solution."""
from consa.robotics.mini_kb import mini_kb


def teach(net):
    """Add knowledge so that "I want to paint" makes the robot choose the marker."""
    net.add("paint", "UsedFor", "marker", 2.0)       # weak alternative: paint -> RelatedTo -> draw
    net.add("paint", "RelatedTo", "draw", 1.0)
    return net


def taught_net():
    return teach(mini_kb())
