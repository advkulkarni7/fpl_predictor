"""No error is swallowed silently: no bare `except:` and no `except Exception` whose block neither logs, prints,
warns, shows nor raises (Phase 3 audit: 25 of them hid failures such as the match-odds fetch; audit A14-08: the first
version missed a block that set or returned a default, such as `return 0.0` or `squad_violations = []`).
Catch the specific errors, log the details, and show users one plain line."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".venv", ".git", "__pycache__", ".claude", ".cache", "tests",
        "ui_audit"}   # the layout-check harness: its polls retry, and each failure goes in its results file
BROAD = re.compile(r"^(\s*)except(\s+(Exception|BaseException)(\s+as\s+\w+)?)?\s*:\s*(\S.*)?$")
SAYS = re.compile(r"\b(log|logger|logging|_log)\.\w+\(|\braise\b|\bprint\(|\bst\.(error|warning|info|caption|markdown|"
                  r"write|html|toast)\(|\b\w*warn\w*\(|\bnote\w*\(")


def silent_excepts() -> list[str]:
    """file:line for each broad except whose block says nothing about the error."""
    found = []
    for f in sorted(ROOT.rglob("*.py")):
        if SKIP & set(f.relative_to(ROOT).parts):
            continue
        lines = f.read_text(encoding="utf-8").split("\n")
        for i, line in enumerate(lines):
            m = BROAD.match(line)
            if not m or (m.group(2) is None and "except:" not in line):
                continue
            indent, block, j = len(m.group(1)), [m.group(5) or ""], i + 1
            while j < len(lines) and (not lines[j].strip() or len(lines[j]) - len(lines[j].lstrip()) > indent):
                block.append(lines[j].split("#")[0])
                j += 1
            if not SAYS.search("\n".join(block)):
                found.append(f"{f.relative_to(ROOT)}:{i + 1}")
    return found


def test_no_broad_except_swallows_errors_silently():
    assert silent_excepts() == []


def test_the_check_sees_a_default_set_or_returned(tmp_path, monkeypatch):
    """The cases the first version missed (audit A14-08), and what passes."""
    (tmp_path / "m.py").write_text(
        "try:\n    x = 1\nexcept Exception:\n    return 0.0\n"                       # line 3: missed before
        "try:\n    x = 1\nexcept Exception:\n    squad = []\n\nnext_line = 1\n"        # line 7: missed before
        "try:\n    x = 1\nexcept Exception:\n    pass\n"                               # line 13
        "try:\n    x = 1\nexcept ValueError:\n    x = 0\n"                             # a specific error: fine
        "try:\n    x = 1\nexcept Exception as exc:\n    log.warning('x: %s', exc)\n    x = 0\n"
        "try:\n    x = 1\nexcept Exception:\n    raise\n", encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "ROOT", tmp_path)
    assert silent_excepts() == ["m.py:3", "m.py:7", "m.py:13"]
