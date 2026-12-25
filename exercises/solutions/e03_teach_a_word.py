"""E03 · Teach the robot a new word                       level 1 (Understand) · 1 point · tutorial T04

The robot's knowledge is a semantic network. A word it has never seen gives it no knowledge paths,
so it chooses nothing. Write `teach(net, word, label)`: add one or more edges so that a request
containing `word` makes the robot choose the object `label`, without changing what it does for
requests that do not contain the word.

net.add(head, relation, tail, weight) adds an edge. Use ConceptNet's relation names
(UsedFor, CapableOf, RelatedTo, AtLocation, CausesDesire, ...). Words are lower case.

The checker invents a new word and picks an object each time it runs, so the word and the object
come in as arguments. Try your own: python exercises/e03_teach_a_word.py

Check your work:  python exercises/check.py e03
Then answer: you taught "paint" -> marker. What does the robot do for "draw"? Why?
"""


def teach(net, word, label):
    """Add edges to net so that `word` points to the object `label`; return net."""
    net.add(word, "UsedFor", label, 2.0)
    return net


if __name__ == "__main__":
    from consa.robotics.ask import ask
    from consa.robotics.mini_kb import mini_kb
    from consa.support import ask_list, ask_text
    word = ask_text("A word the robot should learn", example="paint")
    objects = ask_list("Objects on the table", example="cup, marker, apple, book")
    label = ask_text("Which object should the word point to?", example=objects[1])
    ask(f"I want to {word}", objects, net=teach(mini_kb(), word, label))
