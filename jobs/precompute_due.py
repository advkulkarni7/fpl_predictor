"""Is a precompute run due? Run by the precompute workflow before installing anything (stdlib only).

GitHub starts scheduled workflows on a best-effort basis: in Dec 2026 most of the 6-hourly runs were
never created (1-2 a day, none failed). So the workflow is scheduled hourly and this check decides:

  run if  the data files are older than MAX_AGE_HOURS
      or  a deadline has passed since they were made (FPL's current GW is past theirs)
      or  the next deadline is within PRE_DEADLINE_HOURS and they are older than MIN_GAP_HOURS
      or  there is no readable data/pipeline_meta.json
  a manual run (FORCE=true) always runs.

Writes run=true/false and prior=<last season, e.g. 2025-26> (the cache key for v2's prior-season
files, from fpl_season like fpl_model_v2) to $GITHUB_OUTPUT and prints the reason.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import fpl_season  # noqa: E402

META_PATH = Path(__file__).resolve().parent.parent / "data" / "pipeline_meta.json"
BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
MAX_AGE_HOURS = 5.5          # the old every-6-hours cadence
PRE_DEADLINE_HOURS = 3.0     # before a deadline, refresh hourly for late team news
MIN_GAP_HOURS = 0.75


def _ts(value) -> datetime | None:
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def decide(meta: dict | None, events: list | None, now: datetime) -> tuple[bool, str]:
    generated = _ts((meta or {}).get("generated_at"))
    if generated is None:
        return True, "no readable data/pipeline_meta.json"
    age_h = (now - generated).total_seconds() / 3600.0
    if age_h >= MAX_AGE_HOURS:
        return True, f"data is {age_h:.1f} h old"
    if events:
        current = next((e["id"] for e in events if e.get("is_current")), None)
        data_gw = (meta or {}).get("current_gw")
        if current is not None and data_gw is not None and int(current) > int(data_gw):
            return True, f"the GW{current} deadline passed after the data was made (GW{data_gw})"
        upcoming = [d for d in (_ts(e.get("deadline_time")) for e in events if not e.get("finished")) if d and d > now]
        if upcoming:
            to_deadline_h = (min(upcoming) - now).total_seconds() / 3600.0
            if to_deadline_h <= PRE_DEADLINE_HOURS and age_h >= MIN_GAP_HOURS:
                return True, f"deadline in {to_deadline_h:.1f} h, data {age_h:.1f} h old"
    return False, f"data is {age_h:.1f} h old, no deadline within {PRE_DEADLINE_HOURS:.0f} h"


def _events() -> list | None:
    try:
        req = urllib.request.Request(BOOTSTRAP_URL, headers={"User-Agent": "fpl-precompute-check"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.load(r).get("events")
    except Exception as exc:   # FPL down or updating: decide on the data's age alone
        print(f"Could not read FPL events: {exc}")
        return None


def main() -> int:
    events = _events()
    if os.environ.get("FORCE", "").lower() == "true":
        run, reason = True, "manual run"
    else:
        try:
            meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = None
        run, reason = decide(meta, events, datetime.now(timezone.utc))
    prior = fpl_season.prior_season_of(events) if events else "unknown"
    print(f"Run due: {run} ({reason}); prior season {prior}")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as f:
            f.write(f"run={'true' if run else 'false'}\nprior={prior}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
