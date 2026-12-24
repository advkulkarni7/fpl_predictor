"""Finish phase 2 (code health): failures said plainly, one version of each rule and constant. Each test fails on the
code before."""
import json
import re
import shutil

import pytest
import requests

import floodlit
import fpl_phase1_model as p1
import ui_html
from conftest import ROOT


# ── A8-03: about 50 s before "FPL isn't answering" ───────────────────────────────────────────────────────────────

def test_a_teams_own_calls_give_up_within_20_seconds(monkeypatch):
    calls = []

    def slow(url, timeout):
        calls.append(timeout)
        raise requests.exceptions.Timeout("slow")
    monkeypatch.setattr(p1, "_http_get", slow)
    monkeypatch.setattr(p1.time, "sleep", lambda s: calls.append(("wait", s)))
    for fetch in (lambda: p1.fetch_entry(1), lambda: p1.fetch_entry_history(1), lambda: p1.fetch_transfers(1),
                  lambda: p1.fetch_my_team(1, 16)):
        calls.clear()
        with pytest.raises(requests.exceptions.Timeout):
            fetch()
        tries = [c for c in calls if not isinstance(c, tuple)]
        waits = [c[1] for c in calls if isinstance(c, tuple)]
        assert tries == [p1.TEAM_TIMEOUT_SECONDS] * 2 and sum(tries) + sum(waits) <= 20, calls
    calls.clear()
    with pytest.raises(requests.exceptions.Timeout):        # the shared calls keep the longer limits
        p1.fetch_bootstrap()
    assert [c for c in calls if not isinstance(c, tuple)] == [p1.API_TIMEOUT_SECONDS] * 3


def test_homes_placeholder_says_when_fpl_is_slow_and_stops_once_it_answers():
    loading, done, plain = (ui_html.plan_wait_html(6, x) for x in (True, False, None))
    assert f"<span class='fl-slow'>{ui_html.FPL_SLOW_TEXT}</span>" in loading
    assert f"<span class='fl-slow fl-slow-done'>{ui_html.FPL_SLOW_TEXT}</span>" in done      # its room kept
    assert "fl-slow" not in plain
    css = floodlit.CSS
    assert f"animation: fl-appear 0s linear {floodlit.FPL_SLOW_S}s forwards" in css and ".fl-slow.fl-slow-done" in css
    src = (ROOT / "fpl_dashboard.py").read_text(encoding="utf-8")
    assert "plan_wait_html(planner.HORIZON, loading=True)" in src and "plan_wait_html(planner.HORIZON, loading=False)" in src


# ── A14-05: one free-transfer calculation ────────────────────────────────────────────────────────────────────────

def test_the_notice_and_the_money_card_count_free_transfers_one_way():
    made = [{"event": 17, "element_out": 1, "element_in": 9, "element_out_cost": 50, "element_in_cost": 50, "time": "a"},
            {"event": 16, "element_out": 2, "element_in": 8, "time": "b"}]
    assert p1.free_transfers_left(2, made, 17) == 1 and p1.free_transfers_left(5, made, 18) == 5
    assert p1.free_transfers_left(0, made, 17) == 0
    assert p1.apply_pending_transfers([1, 2], 0.0, 2, made, 17)["free_transfers"] == 1
    src = (ROOT / "fpl_dashboard.py").read_text(encoding="utf-8")
    assert "free_transfers_left(estimate_free_transfers(hist)" in src and "np.clip(estimate_free_transfers" not in src


# ── A14-01, A14-02, A14-04: failures shown as what they are (pages on fixed data, no network) ────────────────────

def _home_and_transfers(team: int = 5558831):
    from test_pages_offline import _open, _raw
    return _raw(_open(team, "Home")), _raw(_open(team, "Transfer Planner"))


def _card(raw: str) -> str:
    return re.search(r"kpi-label'>Transfer</div>.*?</div></div>", raw, re.S).group(0)


def test_a_transfer_card_that_fails_says_so_and_makes_no_call(offline_app, monkeypatch):
    """A14-01: it read 'HOLD · No strong move', a call the app never makes, with nothing saying it failed."""
    import planner

    def boom(*a, **k):
        raise RuntimeError("broken")
    monkeypatch.setattr(planner, "transfer_call", boom)
    from test_pages_offline import _open, _raw
    card = _card(_raw(_open(54837, "Home")))
    assert f"home-decision-value'>{ui_html.NO_CALL}<" in card and ui_html.TRANSFER_CALL_FAILED in card
    assert "HOLD" not in card and "No strong move" not in card


def test_without_the_week_by_week_plan_there_is_no_call_and_one_line_says_why(offline_app, monkeypatch):
    """A14-02: a failed plan fell back to an older next-GW rule on Home, Transfers and the AI Analyst, unsaid."""
    import planner

    def fails(*a, **k):
        raise ValueError("no plan")
    monkeypatch.setattr(planner, "plan_team", fails)
    import streamlit as st
    st.cache_resource.clear()                # the plan store (an earlier test's plan would be used)
    home, transfers = _home_and_transfers(54837)
    st.cache_resource.clear()                # and none of these failures kept for the next test
    for raw in (home, transfers):
        card = _card(raw)
        assert f"home-decision-value'>{ui_html.NO_CALL}<" in card and ui_html.NO_PLAN_TEXT in card, card
        assert not re.search(r"USE NOW|BORDERLINE|>ROLL<", card)


def test_data_whose_time_cant_be_read_is_of_unknown_age(offline_app, offline_data, tmp_path, monkeypatch):
    """A14-04: without pipeline_meta.json's time the age came from the CSV's file date, which a checkout resets."""
    data = tmp_path / "data"
    shutil.copytree(offline_data, data)
    (data / "pipeline_meta.json").write_text("{not json", encoding="utf-8")
    monkeypatch.setenv("FPL_DATA_DIR", str(data))
    from test_pages_offline import _open
    at = _open(54837, "Transfer Planner")
    text = " ".join(str(m.value) for m in at.markdown)
    assert "Data age unknown" in text and "Projections fresh" not in text
