"""The precompute workflow's 'is a run due?' check (jobs/precompute_due.py)."""
import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import projection_inputs as pi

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


# ── Redo the projections when something they use changed (projection_inputs' fingerprint) ──────────

def players(**changes):
    """bootstrap-static elements: three players; changes={id: {field: value}}."""
    base = {i: {"id": i, "now_cost": 50 + i, "status": "a", "chance_of_playing_next_round": None} for i in (1, 2, 3)}
    for pid, fields in changes.items():
        base[int(pid[1:])].update(fields)
    return list(base.values())


def fixtures(played=(1, 2)):
    return [{"id": f, "event": 16, "finished": False, "finished_provisional": f in played,
             "team_h_score": 1 if f in played else None, "team_a_score": 0 if f in played else None,
             "stats": [{"identifier": "bps"}] if f in played else []} for f in (1, 2, 3)]


def made_from(elements, fx, hours_old=2.0):
    """The meta of projections made hours_old ago from these inputs."""
    return {**meta(hours_old), pi.INPUTS_META_KEY: pi.fingerprint(elements, fx)}


def check(m, elements, fx):
    """change_check, then decide: (run, reason, check note)."""
    changed, note = due.change_check(m, pi.fingerprint(elements, fx), None)
    return (*due.decide(m, events(), NOW, changed), note)


def test_each_change_makes_the_projections_due():
    m = made_from(players(), fixtures())
    price = check(m, players(p2={"now_cost": 53}), fixtures())
    status = check(m, players(p3={"status": "d", "chance_of_playing_next_round": 75}), fixtures())
    chance = check(m, players(p3={"chance_of_playing_next_round": 0}), fixtures())
    played = check(m, players(), fixtures(played=(1, 2, 3)))
    assert price[0] and "player prices changed" in price[1], price
    assert status[0] and "status or chance of playing" in status[1], status
    assert chance[0] and "status or chance of playing" in chance[1], chance
    assert played[0] and "1 more fixture counted as played" in played[1], played


def test_no_change_means_not_due():
    run, reason, note = check(made_from(players(), fixtures()), players(), fixtures())
    assert not run and "nothing the projections use changed" in reason and note.startswith("no change"), reason


def test_the_five_and_a_half_hour_backstop_still_applies():
    run, reason, _ = check(made_from(players(), fixtures(), hours_old=5.6), players(), fixtures())
    assert run and "5.6 h old" in reason


def test_projections_from_before_the_check_record_a_fingerprint_once():
    run, reason, note = check(meta(2.0), players(), fixtures())          # no fingerprint in the meta yet
    assert run and reason == due.NO_FINGERPRINT and "records one" in note


def test_a_failed_change_check_falls_back_to_the_five_and_a_half_hour_rule():
    m = made_from(players(), fixtures())
    changed, note = due.change_check(m, None, "URLError: FPL is updating")
    assert changed is None and note.startswith("failed (URLError") and "5.5-hour rule" in note
    assert not due.decide(m, events(), NOW, changed)[0]
    assert due.decide({**m, "generated_at": meta(6.0)["generated_at"]}, events(), NOW, changed)[0]
    for broken in ({"error": "KeyError: 'elements'"}, {"prices": "x"}, "garbage"):   # a fingerprint its run couldn't make
        changed, note = due.change_check({**m, pi.INPUTS_META_KEY: broken}, pi.fingerprint(players(), fixtures()), None)
        assert changed is None and note.startswith("failed"), note


def test_the_job_notes_its_decision_and_never_stops_when_fpl_doesnt_answer(tmp_path, monkeypatch):
    def down(url):
        raise OSError("FPL is down")
    meta_file, out = tmp_path / "pipeline_meta.json", tmp_path / "out"
    monkeypatch.setattr(due, "_get_json", down)
    monkeypatch.setattr(due, "META_PATH", meta_file)
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.delenv("FORCE", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    for hours, due_now in ((2.0, False), (6.0, True)):
        fp = pi.fingerprint(players(), fixtures())
        made = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()      # main() reads the real clock
        meta_file.write_text(json.dumps({"generated_at": made, "current_gw": 15, pi.INPUTS_META_KEY: fp}),
                             encoding="utf-8")
        assert due.main() == 0
        written = json.loads(meta_file.read_text(encoding="utf-8"))
        assert written[pi.INPUTS_META_KEY] == fp                       # the fingerprint carried over
        assert written[pi.CHECK_META_KEY]["redo"] is due_now
        assert written[pi.CHECK_META_KEY]["check"].startswith("failed (OSError: FPL is down)")
        assert f"run={'true' if due_now else 'false'}" in out.read_text().splitlines()[-2]


def test_the_projections_run_keeps_the_due_steps_note():
    import precompute
    note = {"at": NOW.isoformat(), "redo": True, "reason": "player prices changed", "check": "..."}
    kept = precompute.carry_notes({"generated_at": "now", pi.INPUTS_META_KEY: {"prices": "new"}},
                                  {pi.CHECK_META_KEY: note, pi.INPUTS_META_KEY: {"prices": "old"}})
    assert kept[pi.CHECK_META_KEY] == note and kept[pi.INPUTS_META_KEY] == {"prices": "new"}
