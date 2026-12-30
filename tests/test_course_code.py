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
