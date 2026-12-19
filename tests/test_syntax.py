"""Every project file compiles on the Python running the tests.

The Tests workflow runs this on Python 3.10 to 3.13, so syntax only newer versions accept (e.g. a
backslash inside an f-string expression, 3.12+) fails here, not on the live app. The other fast
tests never import fpl_dashboard.py, so this is what checks the app's own file.
"""
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".venv", ".git", "__pycache__", ".claude", ".cache"}


def project_files() -> list[Path]:
    """The .py files git tracks (so a local, git-ignored config.py doesn't change the count); every
    .py file outside SKIP when git isn't available."""
    try:
        out = subprocess.run(["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        return sorted(ROOT / f for f in out.split() if f)
    except (OSError, subprocess.CalledProcessError):
        return sorted(f for f in ROOT.rglob("*.py") if not SKIP & set(f.relative_to(ROOT).parts))


FILES = project_files()


def test_there_are_files_to_check():
    assert any(f.name == "fpl_dashboard.py" for f in FILES) and len(FILES) > 20


@pytest.mark.parametrize("path", FILES, ids=lambda f: str(f.relative_to(ROOT)))
def test_file_compiles(path: Path):
    compile(path.read_text(encoding="utf-8"), str(path), "exec")
