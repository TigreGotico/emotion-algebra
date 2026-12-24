"""Every script under examples/ must run to completion without error.

Each example is executed in a subprocess so a crash in one does not affect
the others, and so the examples are exercised exactly as an end user would
run them (``python examples/<name>.py``).
"""
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
EXAMPLE_SCRIPTS = sorted(EXAMPLES_DIR.glob("*.py"))


def _installed(cwd):
    """True when emotion_algebra is installed. A broken install still counts."""
    probe = subprocess.run(
        [sys.executable, "-I", "-c", "import importlib.util as u, sys; sys.exit(u.find_spec('emotion_algebra') is None)"],
        capture_output=True, cwd=cwd,
    )
    return probe.returncode == 0


@pytest.mark.parametrize("script", EXAMPLE_SCRIPTS, ids=lambda p: p.name)
def test_example_runs_cleanly(script, tmp_path):
    if not _installed(tmp_path):
        pytest.skip("needs the installed package")
    result = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=tmp_path,
    )
    assert result.returncode == 0, (
        f"{script.name} exited {result.returncode}\n"
        f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
    )


def test_examples_directory_is_not_empty():
    assert EXAMPLE_SCRIPTS, "no example scripts found under examples/"
