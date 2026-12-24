"""The graded exercises and the Bloom-cycle guide."""
import json
import os
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_model_solutions_pass_the_checker():
    p = subprocess.run([sys.executable, os.path.join(ROOT, "exercises", "check.py"), "all", "--solutions"],
                       capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "points: 15 of 15" in p.stdout


def test_starters_report_todo_without_crashing():
    p = subprocess.run([sys.executable, os.path.join(ROOT, "exercises", "check.py"), "all"],
                       capture_output=True, text=True, timeout=600)
    assert p.returncode == 1 and "points: 0 of 15" in p.stdout, p.stdout + p.stderr
    assert "ERROR" not in p.stdout, p.stdout


def test_cycle_guide_is_current():
    p = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "make_cycle_page.py"), "--check"],
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout + p.stderr + "\nrun: python tools/make_cycle_page.py"


def test_t11_notebook_runs():
    nb = json.load(open(os.path.join(ROOT, "tutorials", "T11_explore_the_cycle.ipynb"), encoding="utf-8"))
    src = "\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    exec(compile(src, "T11", "exec"), {})
