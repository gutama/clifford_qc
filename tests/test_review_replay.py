"""Regression checks for the S8 replay stream and optimized Python entry points."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

pytest.importorskip("scipy")

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper_calibrated_subspace"


def run_python(tmp_path, *args, optimize=""):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
    env["PYTHONOPTIMIZE"] = optimize
    return subprocess.run(
        [sys.executable, *args], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30
    )


@pytest.mark.parametrize(
    "script, args",
    [
        ("review_stress.py", ["guadalupe", "0", "200"]),
        ("review_reference.py", []),
        ("review_verify.py", []),
        ("review_summary.py", []),
        ("check_diagnostics.py", []),
        ("replay.py", ["cache"]),
    ],
)
def test_optimized_commands_stop_before_writing(tmp_path, script, args):
    for name in ("review_guadalupe_0.csv", "review_reference.csv"):
        (tmp_path / name).write_text("keep")
    if script == "review_reference.py":
        result = run_python(tmp_path, PAPER / script, *args, optimize="1")
    else:
        result = run_python(tmp_path, "-O", PAPER / script, *args)
    assert result.returncode != 0
    assert "require assertions" in result.stderr
    assert not (tmp_path / "cache").exists()
    assert (tmp_path / "review_guadalupe_0.csv").read_text() == "keep"
    assert (tmp_path / "review_reference.csv").read_text() == "keep"


def test_optimized_replay_consumes_permutation_and_checks_groups(tmp_path):
    # Bypass the CLI to exercise the shared replay function with assertions stripped.
    result = run_python(tmp_path, "-O", "-c", """
from pathlib import Path
from paper_calibrated_subspace.replay import digest, replay, trial

state = trial.setup("beh2", Path("."))
row = trial.trial(state, "beh2", 1600)
data = replay(state, row)
if digest(data["hist"]) != row["register"]:
    raise ValueError("register shifted")
try:
    replay(state, dict(row, groups=[]))
except ValueError as exc:
    if "permutation mismatch" not in str(exc):
        raise
else:
    raise ValueError("accepted mismatched groups")
""")
    assert result.returncode == 0, result.stderr
