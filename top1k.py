"""What the top 1,000 managers own, start and captain (standard library only: the data job's step runs it before
installing anything). Display only: no projection, transfer, captain or chip call reads it.

The data job (jobs/collect_top1k.py) reads the top 1,000 of FPL's overall league and their picks once a gameweek,
after its deadline, and saves data/top1k.json:
    {"gw": 16, "fetched_at": "...Z", "league": 314, "managers": 1000,
     "players": {"<element id>": {"owned": 63.2, "started": 58.1, "captained": 9.0}, ...}}
(percent of the managers whose picks were read; a player none of them owns isn't listed). The app shows it only
while it is this gameweek's (fresh): once the next deadline passes, nothing until the next file.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

TOP1K_FILE = "top1k.json"
OVERALL_LEAGUE_ID = 314     # FPL's "Overall" classic league (an entry's leagues.classic, short_name "overall")
TOP_N = 1000
PAGE_SIZE = 50              # the league's standings come 50 to a page: 20 pages for the top 1,000
XI_POSITIONS = 11           # picks 1-11 start; 12-15 are the bench (a Bench Boost doesn't make them starters)
PCT_DECIMALS = 1            # stored; pages show whole percents


def _ts(value) -> datetime | None:
    """An ISO time as an aware datetime, or None."""
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def count(picks_by_manager: list[list[dict]]) -> dict[int, dict]:
    """{element: {"owned", "started", "captained"}} as percents of the managers given: owned = in his 15, started =
    in his XI (positions 1-11), captained = his captain (a Triple Captain too). Each manager counts once per
    player."""
    n = len(picks_by_manager)
    if not n:
        return {}
    tally: dict[int, list[int]] = {}
    for picks in picks_by_manager:
        seen: dict[int, list[bool]] = {}
        for p in picks:
            el = int(p["element"])
            got = seen.setdefault(el, [True, False, False])
            got[1] = got[1] or int(p.get("position", XI_POSITIONS + 1)) <= XI_POSITIONS
            got[2] = got[2] or bool(p.get("is_captain"))
        for el, got in seen.items():
            t = tally.setdefault(el, [0, 0, 0])
            for k in range(3):
                t[k] += int(got[k])
    return {el: {key: round(100.0 * t[k] / n, PCT_DECIMALS) for k, key in enumerate(("owned", "started", "captained"))}
            for el, t in tally.items()}


def last_deadline_gw(bootstrap: dict, now: datetime) -> int | None:
    """The gameweek whose deadline passed most recently (None before GW1's)."""
    passed = [int(e["id"]) for e in bootstrap.get("events", [])
              if (d := _ts(e.get("deadline_time"))) is not None and d <= now]
    return max(passed) if passed else None


def due(bootstrap: dict, saved: dict | None, now: datetime) -> int | None:
    """The gameweek to fetch now, or None: once per gameweek, after its deadline (the saved file already holds the
    last deadline's gameweek, or no deadline has passed yet)."""
    gw = last_deadline_gw(bootstrap, now)
    if gw is None or (saved or {}).get("gw") == gw:
        return None
    return gw


def load(path: str | Path) -> dict:
    """The saved file, or {} when it's missing or unreadable."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) and isinstance(data.get("players"), dict) else {}


def fresh(data: dict, bootstrap: dict, now: datetime) -> dict:
    """The file when it holds the last deadline's gameweek, else {} (missing, or older than the last deadline:
    pages then show nothing)."""
    gw = last_deadline_gw(bootstrap, now)
    return data if data and gw is not None and data.get("gw") == gw else {}


def whole_pct(value: float) -> int:
    """A percent as a whole number that never rounds a few managers away: 99.8 is 99, not 100; 0.3 is 0."""
    v = float(value)
    return min(round(v), 99) if v < 100 else 100


def pct_text(value: float) -> str:
    """A whole percent: '<1%' and '>99%' when a few managers are the difference. Every top 1,000 figure the app
    shows: the cards, the player page and Players' column (audit A4-04: it showed 99 for 99.8%)."""
    v = float(value)
    return "<1%" if 0 < v < 0.5 else (">99%" if 99.5 <= v < 100 else f"{whole_pct(v)}%")


def _row(data: dict, pid) -> dict:
    return (data.get("players") or {}).get(str(int(pid)), {}) if data else {}


def owned_pct(data: dict, pid) -> float | None:
    """The percent of the top 1,000 who own him (0 when none do), or None without a fresh file."""
    return float(_row(data, pid).get("owned", 0.0)) if data else None


def captain_line(data: dict, pids: list, names: dict) -> str:
    """Home's captain card: 'Top 1,000 (GW16): Haaland 78% · Palmer 9%', for the top captain options, or ''."""
    if not data or not pids:
        return ""
    parts = [f"{names.get(int(p), p)} {pct_text(_row(data, p).get('captained', 0.0))}" for p in pids]
    return f"Top 1,000 (GW{int(data['gw'])}): " + " \u00b7 ".join(parts)


def owned_line(data: dict, pid) -> str:
    """The player panel: 'Owned by 63% of the top 1,000 (GW16)', or ''."""
    if not data:
        return ""
    return f"Owned by {pct_text(_row(data, pid).get('owned', 0.0))} of the top 1,000 (GW{int(data['gw'])})"


def page_line(data: dict, pid) -> str:
    """The player page: 'Top 1,000 (GW16): owned 63% · started 58% · captained 9%', or ''."""
    if not data:
        return ""
    r = _row(data, pid)
    return (f"Top 1,000 (GW{int(data['gw'])}): owned {pct_text(r.get('owned', 0.0))} \u00b7 "
            f"started {pct_text(r.get('started', 0.0))} \u00b7 captained {pct_text(r.get('captained', 0.0))}")
