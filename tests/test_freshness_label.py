"""The data label says when projections were made before the last deadline (I-DL-3), with the age in
hours and minutes; the 30 h stale rule stays."""
from datetime import datetime, timedelta, timezone

import pytest

from ui_html import age_text, freshness_label, last_passed_deadline

NOW = datetime(2026, 12, 19, 16, 30, tzinfo=timezone.utc)
DEADLINE = datetime(2026, 12, 19, 11, 0, tzinfo=timezone.utc)        # GW16, passed


@pytest.mark.parametrize("minutes,text", [(0, "0m"), (47.4, "47m"), (60, "1h 0m"), (347, "5h 47m"),
                                          (11 * 60 + 5, "11h 5m"), (31 * 60 + 2, "31h 2m")])
def test_age_in_hours_and_minutes(minutes, text):
    assert age_text(minutes) == text


def test_made_before_the_last_deadline_waits_for_new_projections():
    made = NOW - timedelta(hours=11, minutes=5)                         # 05:25, before the 11:00 deadline
    assert freshness_label(made, NOW, DEADLINE, 30) == ("Waiting for new projections \u00b7 updated 11h 5m ago", "waiting")


def test_made_after_the_last_deadline_is_fresh():
    made = NOW - timedelta(hours=4, minutes=37)                         # 11:53, after the deadline
    assert freshness_label(made, NOW, DEADLINE, 30) == ("Projections fresh \u00b7 updated 4h 37m ago", "fresh")
    assert freshness_label(made, NOW, None, 30)[1] == "fresh"           # no deadline passed yet


def test_over_30_hours_is_still_stale():
    made = NOW - timedelta(hours=31, minutes=2)
    assert freshness_label(made, NOW, DEADLINE, 30) == ("Projections stale \u00b7 updated 31h 2m ago", "stale")


@pytest.mark.smoke
@pytest.mark.parametrize("before_deadline", [True, False])
def test_top_bar_says_waiting_when_the_data_predates_the_last_deadline(before_deadline, tmp_path, monkeypatch,
                                                                       fresh_streamlit_cache):
    import json
    import re
    import shutil

    from streamlit.testing.v1 import AppTest

    import ui_html
    from conftest import ROOT, TEAM_ID
    # batch 4 (audit A1-01): this skipped on most days (no real deadline in the last 29 h). The app now sees FPL's
    # events plus one deadline 2 h before its own clock, so a run made before that deadline is 2.5 h old: waiting,
    # not stale, on any day. The events the app passes are checked to be FPL's.
    seen = []

    def recent_deadline(events, now):
        seen.append(events)
        return last_passed_deadline(list(events or []) + [{"id": 0, "deadline_time": (now - timedelta(hours=2))
                                                           .isoformat()}], now)
    monkeypatch.setattr(ui_html, "last_passed_deadline", recent_deadline)
    now = datetime.now(timezone.utc)
    made = now - timedelta(hours=2, minutes=30) if before_deadline else now - timedelta(minutes=1)
    d = tmp_path / "data"
    shutil.copytree(ROOT / "data", d)
    meta = json.loads((d / "pipeline_meta.json").read_text(encoding="utf-8"))
    meta["generated_at"] = made.isoformat()
    (d / "pipeline_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setenv("FPL_DATA_DIR", str(d))
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert seen and all(e.get("deadline_time") for e in seen[0]) and len(seen[0]) >= 38   # FPL's 38 GWs
    text = " ".join(str(m.value) for m in at.markdown)
    word = "Waiting for new projections" if before_deadline else "Projections fresh"
    assert re.search(rf"{word} \u00b7 updated (\d+h )?\d+m ago", text), text[:300]
    assert not re.search(r"Data (Fresh|Stale)|\(\d+m\)", text)


def test_last_passed_deadline_from_bootstrap_events():
    events = [{"id": 15, "deadline_time": "2026-12-13T11:00:00Z"}, {"id": 16, "deadline_time": "2026-12-19T11:00:00Z"},
              {"id": 17, "deadline_time": "2026-12-26T11:00:00Z"}]
    assert last_passed_deadline(events, NOW) == DEADLINE
    assert last_passed_deadline(events, DEADLINE - timedelta(minutes=1)) == datetime(2026, 12, 13, 11, 0, tzinfo=timezone.utc)
    assert last_passed_deadline([], NOW) is None
