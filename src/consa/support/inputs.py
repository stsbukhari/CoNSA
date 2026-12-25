"""Ask the student for inputs in a notebook or terminal.

Every tutorial takes its sentences, objects and numbers from the person running it. When there is
no keyboard (an automatic test run, or CONSA_EXAMPLES=1), the example answer is used and printed,
so the notebook still runs from top to bottom.

    from consa.support.inputs import ask_text, ask_list, ask_number, ask_choice
    request = ask_text("Your request to the robot", example="my hands are sticky")
"""
from __future__ import annotations

import os


def _ask(question: str, example: str) -> str:
    if not os.environ.get("CONSA_EXAMPLES"):
        try:
            answer = input(f"{question} [Enter = {example}]: ").strip()
            return answer or example
        except Exception:                      # no keyboard here (e.g. an automatic run)
            pass
    print(f"{question}: {example}   (example answer; run the cell yourself to type your own)")
    return example


def ask_text(question: str, example: str) -> str:
    return _ask(question, example)


def ask_list(question: str, example: str) -> list[str]:
    """Comma-separated answer as a list of trimmed, lower-case items."""
    return [x.strip().lower() for x in _ask(question + " (comma separated)", example).split(",") if x.strip()]


def ask_number(question: str, example: float, low: float | None = None, high: float | None = None) -> float:
    while True:
        a = _ask(question, str(example))
        try:
            v = float(a)
        except ValueError:
            print(f"  '{a}' is not a number, try again")
            continue
        if (low is not None and v < low) or (high is not None and v > high):
            print(f"  please give a number between {low} and {high}")
            continue
        return v


def ask_numbers(question: str, example: str) -> list[float]:
    while True:
        try:
            return [float(x) for x in _ask(question + " (comma separated)", example).split(",") if x.strip()]
        except ValueError:
            print("  please give numbers separated by commas")


def ask_choice(question: str, options: list[str], example: str | None = None) -> str:
    example = example or options[0]
    while True:
        a = _ask(f"{question} ({' / '.join(options)})", example).lower()
        if a in options:
            return a
        print(f"  please answer one of: {', '.join(options)}")
