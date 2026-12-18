"""The precompute workflow's 'is a run due?' check (jobs/precompute_due.py)."""
import importlib.util
from datetime import datetime, timedelta, timezone
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "precompute_due", Path(__file__).resolve().parents[1] / "jobs" / "precompute_due.py")
due = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(due)

NOW = datetime(2026, 12, 18, 6, 0, tzinfo=timezone.utc)


def meta(hours_old, gw=15):
    return {"generated_at": (NOW - timedelta(hours=hours_old)).isoformat(), "current_gw": gw}


def events(current=15, next_deadline_in_h=29.0):
    nxt = (NOW + timedelta(hours=next_deadline_in_h)).isoformat().replace("+00:00", "Z")
    return [{"id": current, "is_current": True, "finished": True, "deadline_time": "2026-12-12T13:30:00Z"},
            {"id": current + 1, "is_current": False, "finished": False, "deadline_time": nxt}]


def test_recent_data_far_from_a_deadline_is_skipped():
    run, reason = due.decide(meta(2.0), events(), NOW)
    assert not run, reason


def test_data_over_five_and_a_half_hours_old_runs():
    assert due.decide(meta(5.6), events(), NOW)[0]


def test_hourly_before_a_deadline():
    assert due.decide(meta(1.0), events(next_deadline_in_h=2.5), NOW)[0]
    assert not due.decide(meta(0.5), events(next_deadline_in_h=2.5), NOW)[0], "not twice in one hour"


def test_a_deadline_passed_since_the_data_was_made():
    run, reason = due.decide(meta(1.0, gw=15), events(current=16), NOW)
    assert run and "GW16" in reason


def test_missing_meta_runs_and_api_down_falls_back_to_age():
    assert due.decide(None, events(), NOW)[0]
    assert not due.decide(meta(2.0), None, NOW)[0]
    assert due.decide(meta(6.0), None, NOW)[0]
