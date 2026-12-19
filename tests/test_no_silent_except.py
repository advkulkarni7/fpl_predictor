"""No error is swallowed silently: no bare `except:` and no `except Exception` whose body only
passes, continues or returns (Phase 3 audit: 25 of them hid failures such as the match-odds fetch).
Catch the specific errors, log the details, and show users one plain line."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".venv", ".git", "__pycache__", ".claude", ".cache", "tests"}
BROAD = re.compile(r"^\s*except(\s+(Exception|BaseException)(\s+as\s+\w+)?)?\s*:\s*(\S.*)?$")
SILENT = {"pass", "continue", "return", "return None", "return {}", "return []", "return ''", 'return ""'}


def silent_excepts() -> list[str]:
    """file:line for each broad except whose whole body is one silent statement."""
    found = []
    for f in sorted(ROOT.rglob("*.py")):
        if SKIP & set(f.relative_to(ROOT).parts):
            continue
        lines = f.read_text(encoding="utf-8").split("\n")
        for i, line in enumerate(lines):
            m = BROAD.match(line)
            if not m or (m.group(1) is None and "except:" not in line):
                continue
            body = (m.group(4) or "").strip() or (lines[i + 1].strip() if i + 1 < len(lines) else "")
            nxt = lines[i + 2].strip() if i + 2 < len(lines) else ""
            one_line = not nxt or len(lines[i + 2]) - len(lines[i + 2].lstrip()) <= len(line) - len(line.lstrip())
            if body.split("#")[0].strip() in SILENT and (m.group(4) or one_line):
                found.append(f"{f.relative_to(ROOT)}:{i + 1}")
    return found


def test_no_broad_except_swallows_errors_silently():
    assert silent_excepts() == []
