"""Is a precompute run due? Run by the precompute workflow before installing anything (stdlib only).

GitHub starts scheduled workflows on a best-effort basis: in Dec 2026 most of the 6-hourly runs were
never created (1-2 a day, none failed). So the workflow is scheduled hourly and this check decides:

  run if  there is no readable data/pipeline_meta.json
      or  a deadline has passed since the projections were made (FPL's current GW is past theirs)
      or  something they're made from changed since (projection_inputs: player prices, player status or
          chance of playing, fixtures newly counted as played, a return date in FPL's news, a fixture's GW or
          kick-off, a player's club, a club's penalty takers), or they recorded no fingerprint of it yet
      or  the next deadline is within PRE_DEADLINE_HOURS and they are older than MIN_GAP_HOURS
      or  they are older than MAX_AGE_HOURS (the backstop)
  a manual run (FORCE=true) always runs.

When the change check fails for any reason (FPL doesn't answer, a fingerprint can't be read), the time rules
alone decide, as before it existed: it never stops the projections. Each run's decision and why go in the run's
summary and log, and wait in the runner's temp folder (NOTE_FILE); a run that changes nothing commits nothing.
When the run commits something anyway (projections, news, the top 1,000), the commit step adds the decision to
pipeline_meta.json's projections_check first (`precompute_due.py --note`). The fingerprint is written by the
projections' run and stays until a run redoes them.

Writes run=true/false and prior=<last season, e.g. 2025-26> (the cache key for v2's prior-season
files, from fpl_season like fpl_model_v2) to $GITHUB_OUTPUT and prints the reason.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import fpl_season  # noqa: E402
import projection_inputs  # noqa: E402

META_PATH = Path(__file__).resolve().parent.parent / "data" / "pipeline_meta.json"
BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
FIXTURES_URL = "https://fantasy.premierleague.com/api/fixtures/"
MAX_AGE_HOURS = 5.5          # the old every-6-hours cadence: now the backstop
PRE_DEADLINE_HOURS = 3.0     # before a deadline, refresh hourly for late team news
MIN_GAP_HOURS = 0.75
FETCH_TIMEOUT_S = 20         # each FPL call's limit: a slow answer counts as no answer
NO_FINGERPRINT = "the last projections recorded no fingerprint of their inputs yet"
NOTE_FILE = "projections_check.json"   # this run's decision, in the runner's temp folder until a commit takes it


def github_warning(title: str, message: str) -> str:
    """A GitHub Actions warning line (an annotation on the run) with its text escaped as GitHub's workflow commands
    need: a '%', a line break or (in the title) ':' and ',' in the text would otherwise cut or change it (audit A13-05)."""
    esc = lambda s: str(s).replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")   # noqa: E731
    return f"::warning title={esc(title).replace(':', '%3A').replace(',', '%2C')}::{esc(message)}"


def _ts(value) -> datetime | None:
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def change_check(meta: dict | None, latest: dict | None, error: str | None) -> tuple[list[str] | None, str]:
    """What changed in the projections' inputs since the last projections: (the changes, in plain words, [] for
    none, or None when the check can't say; the check's note). latest: FPL's fingerprint now
    (projection_inputs.fingerprint), None with error when it couldn't be made. A meta with no fingerprint yet (the
    projections were made before this check existed) counts as a change, so the next run records one; one its run
    couldn't record, or any other failure, leaves the time rules to decide."""
    if error is not None or latest is None:
        return None, f"failed ({error or 'no fingerprint from FPL'}): the 5.5-hour rule decides"
    old = (meta or {}).get(projection_inputs.INPUTS_META_KEY)
    if old is None:
        return [NO_FINGERPRINT], "no fingerprint yet: redoing the projections records one"
    try:
        changed = projection_inputs.changes(old, latest)
    except (KeyError, TypeError, ValueError) as exc:
        return None, f"failed ({exc}): the 5.5-hour rule decides"
    return changed, (("; ".join(changed) + " since the last projections") if changed
                     else "no change since the last projections")


def decide(meta: dict | None, events: list | None, now: datetime,
           changed: list[str] | None = None) -> tuple[bool, str]:
    """(run the projections?, why). changed: change_check's changes since the last projections ([] none; None when
    the check failed or wasn't made: then the time rules alone decide, as before the check existed)."""
    generated = _ts((meta or {}).get("generated_at"))
    if generated is None:
        return True, "no readable data/pipeline_meta.json"
    age_h = (now - generated).total_seconds() / 3600.0
    to_deadline_h = None
    if events:
        current = next((e["id"] for e in events if e.get("is_current")), None)
        data_gw = (meta or {}).get("current_gw")
        if current is not None and data_gw is not None and int(current) > int(data_gw):
            return True, f"the GW{current} deadline passed after the data was made (GW{data_gw})"
        upcoming = [d for d in (_ts(e.get("deadline_time")) for e in events if not e.get("finished")) if d and d > now]
        if upcoming:
            to_deadline_h = (min(upcoming) - now).total_seconds() / 3600.0
    if changed:
        if changed == [NO_FINGERPRINT]:
            return True, NO_FINGERPRINT
        return True, "since the last projections: " + "; ".join(changed)
    if to_deadline_h is not None and to_deadline_h <= PRE_DEADLINE_HOURS and age_h >= MIN_GAP_HOURS:
        return True, f"deadline in {to_deadline_h:.1f} h, data {age_h:.1f} h old"
    if age_h >= MAX_AGE_HOURS:
        return True, f"data is {age_h:.1f} h old"
    times = f"data is {age_h:.1f} h old, no deadline within {PRE_DEADLINE_HOURS:.0f} h"
    if changed is None:
        return False, times
    return False, f"nothing the projections use changed since they were made; {times}"


def _get_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "fpl-precompute-check"})
    with urllib.request.urlopen(req, timeout=FETCH_TIMEOUT_S) as r:
        return json.load(r)


def _read_meta() -> dict | None:
    try:
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return meta if isinstance(meta, dict) else None


def note_path() -> Path:
    """Where this run's decision waits for a commit: the runner's temp folder (RUNNER_TEMP), else the system's."""
    return Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / NOTE_FILE


def write_note(note: dict, meta_path: Path | None = None) -> bool:
    """Put this run's decision in pipeline_meta.json's projections_check (meta_path: META_PATH by default), the
    file's other keys (the fingerprint among them) left as they are; True if written. No readable file: nothing to
    add it to (the run is due, and the projections write a new one)."""
    meta_path = meta_path or META_PATH
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"pipeline_meta.json not updated ({type(exc).__name__})")
        return False
    if not isinstance(meta, dict):
        return False
    if meta.get(projection_inputs.CHECK_META_KEY) == note:
        return False
    meta[projection_inputs.CHECK_META_KEY] = note
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
    return True


def add_note() -> int:
    """`precompute_due.py --note`, run by a commit step that has something to commit anyway: this run's decision
    (note_path) into pipeline_meta.json. It never fails the commit: a missing or unreadable note is only printed."""
    try:
        note = json.loads(note_path().read_text(encoding="utf-8"))
        print(f"Decision on the projections {'added to' if write_note(note) else 'already in'} pipeline_meta.json")
    except (OSError, ValueError) as exc:
        print(f"No decision on the projections to add ({type(exc).__name__}: {exc})")
    return 0


def main(argv: list[str] | None = None) -> int:
    """The due check (no arguments), or with --note this run's decision into pipeline_meta.json (add_note)."""
    if "--note" in (sys.argv[1:] if argv is None else argv):
        return add_note()
    now = datetime.now(timezone.utc)
    meta = _read_meta()
    events = None
    try:
        boot = _get_json(BOOTSTRAP_URL)
        events = boot.get("events")
        latest, error = projection_inputs.fingerprint(boot["elements"], _get_json(FIXTURES_URL)), None
    except Exception as exc:   # FPL down or updating, or an answer it can't read: the time rules decide
        latest, error = None, f"{type(exc).__name__}: {exc}"
        print(f"Change check failed: {error}")
    try:
        changed, check = change_check(meta, latest, error)
    except Exception as exc:   # whatever goes wrong in the check, it never stops the projections
        changed, check = None, f"failed ({type(exc).__name__}: {exc}): the 5.5-hour rule decides"
        print(f"Change check failed: {check}")
    if os.environ.get("FORCE", "").lower() == "true":
        run, reason = True, "manual run"
    else:
        run, reason = decide(meta, events, now, changed)
    try:    # kept for a commit step: pipeline_meta.json changes only when the run commits something anyway
        note_path().write_text(json.dumps({"at": now.isoformat(), "redo": run, "reason": reason, "check": check}),
                               encoding="utf-8")
    except OSError as exc:     # the note is a record: a file that can't be written never stops the run
        print(f"Decision not kept for the commit ({type(exc).__name__}: {exc})")
    prior = fpl_season.prior_season_of(events) if events else "unknown"
    print(f"Run due: {run} ({reason}); change check: {check}; prior season {prior}")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as f:
            f.write(f"run={'true' if run else 'false'}\nprior={prior}\n")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(f"## Projections\n{'Redoing' if run else 'Not redoing'} them: {reason}.\n\nChange check: {check}.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
