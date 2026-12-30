"""The weekly course scripts run end to end with their example answers."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

CODE = Path(__file__).resolve().parents[1] / "course" / "code"
SCRIPTS = sorted(CODE.glob("w[0-9][0-9]_*.py"))


def test_one_script_per_week():
    assert [p.name[:3] for p in SCRIPTS] == [f"w{i:02d}" for i in range(1, 15)]


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_script_runs(script, tmp_path):
    env = dict(os.environ, CONSA_EXAMPLES="1")
    r = subprocess.run([sys.executable, str(script)], cwd=tmp_path, env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]


AGENTS = ["thermostat_agent.py", "mail_agent.py"]


@pytest.mark.parametrize("name", AGENTS)
def test_agent_runs(name, tmp_path):
    env = dict(os.environ, CONSA_EXAMPLES="1")
    r = subprocess.run([sys.executable, str(CODE / name)], cwd=tmp_path, env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert ("comfort" in r.stdout) or ("accuracy" in r.stdout)


def test_agent_worlds_are_repeatable():
    sys.path.insert(0, str(CODE))
    from agentworlds import Room, mail_stream, sites
    X1, y1, _ = mail_stream(50, seed=3)
    X2, y2, _ = mail_stream(50, seed=3)
    assert (X1 == X2).all() and (y1 == y2).all()
    on_off = lambda e, o: 1.0 if e > 0 else 0.0
    assert Room().score(on_off, range(2)) == Room().score(on_off, range(2))
    assert sites(5, seed=1).shape == (6, 2)
