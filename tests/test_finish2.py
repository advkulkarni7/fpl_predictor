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


def test_a_module_that_fails_to_load_is_said_on_the_page_not_a_crash(offline_app, monkeypatch):
    """A14-13 (C-27): the page crashed (in the modules that import the back end, then the free-transfer estimate)
    before its own 'couldn't start' line."""
    import builtins

    from streamlit.testing.v1 import AppTest

    import backend_reload
    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "fpl_phase3_constraints":
            raise ImportError("simulated")
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", fake)
    # the app's retry reloads every back-end module: not in the test process, where it would leave other modules
    # holding the old classes (precompute's HistoryFetchError: test_fpl_updating failed after this test on GitHub)
    monkeypatch.setattr(backend_reload, "reload_stale", lambda *a, **k: [])
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=120)
    at.session_state["cfg_team_id"] = 5558831
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    assert [e.value for e in at.error] == ["The app couldn't start. Please reload the page in a minute."]


# ── A14-06: one version of each rule ─────────────────────────────────────────────────────────────────────────────

def _source(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def test_fpls_squad_rules_hits_and_free_transfers_are_defined_once():
    import chip_planner
    import fpl_phase3_constraints as p3
    import planner
    import season_record
    import transfer_maths as tm
    assert tm.SQUAD_QUOTA == {"Goalkeeper": 2, "Defender": 5, "Midfielder": 5, "Forward": 3} and tm.SQUAD_SIZE == 15
    assert planner.SQUAD_QUOTA is chip_planner._SQUAD_QUOTA is p3.POSITION_LIMITS is tm.SQUAD_QUOTA
    assert planner.XI_LIMITS is chip_planner._POS_LIMITS is tm.XI_LIMITS
    assert sorted(tm.FORMATIONS) == [(1, 3, 4, 3), (1, 3, 5, 2), (1, 4, 3, 3), (1, 4, 4, 2), (1, 4, 5, 1),
                                     (1, 5, 2, 3), (1, 5, 3, 2), (1, 5, 4, 1)]
    assert p3.MAX_PER_CLUB == tm.MAX_PER_CLUB == 3 and p3.SQUAD_SIZE == tm.SQUAD_SIZE
    assert p1.HIT == season_record.HIT_PTS == tm.HIT == 4 and p1.MAX_FREE_TRANSFERS == tm.MAX_FREE_TRANSFERS == 5
    assert "FT_MIN, FT_MAX = 0, tm.MAX_FREE_TRANSFERS" in _source("fpl_dashboard.py")


def test_the_captain_score_has_one_range_bonus(offline_data):
    """It was 0.15 written twice: in the data job's captain score and in transfer_maths.CAP_EV_RANGE."""
    import pandas as pd

    import transfer_maths as tm
    assert not re.search(r"\b0\.15\b", _source("fpl_phase2_fixtures.py"))
    df = pd.read_csv(offline_data / "player_fixture_scores.csv")
    old = (2.0 * df["expected_pts"] + (df["pts_high"] - df["pts_low"]) * 0.15).round(2)   # the copy it replaced
    assert tm.captain_ev(df["expected_pts"], df["pts_low"], df["pts_high"]).equals(old)
    assert (old - df["captain_ev"]).abs().max() < 0.006                                     # what the data holds


def test_one_differential_by_projected_points_and_no_made_up_score():
    """'Differential' was under 10% owned for the captain and under 15% on Players and Season, and Players ranked a
    blended 'Differential Score'."""
    import pandas as pd

    import fpl_phase3_constraints as p3
    import transfer_maths as tm
    assert p3.DIFFERENTIAL_THRESH == tm.DIFFERENTIAL_OWNERSHIP == 10.0
    others = pd.DataFrame({"player_id": [1, 2, 3, 4], "player_name": list("ABCD"), "pts_horizon": [20.0, 30.0, 25.0, 40.0],
                           "likely_starter": [True, True, True, True], "combined_score": [9.0, 1.0, 5.0, 9.0]})
    boot = {"elements": [{"id": 1, "selected_by_percent": "5"}, {"id": 2, "selected_by_percent": "9.9"},
                         {"id": 3, "selected_by_percent": "12"}, {"id": 4, "selected_by_percent": "40"}]}
    out = p3.get_differential_picks(others, boot)
    assert list(out["player_name"]) == ["B", "A"] and "differential_score" not in out.columns
    src = _source("fpl_dashboard.py")
    assert "differential_score" not in src and "< 15" not in src and "Differential Score" not in src


def test_one_signed_number_with_a_real_minus_and_never_minus_zero():
    import chip_planner  # noqa: F401  (every module loaded: none keeps its own formatter)
    import planner
    import season_record
    assert [ui_html.signed(x) for x in (1.25, -0.4, -0.04, 0, 6.84)] == ["+1.2", "\u22120.4", "+0.0", "+0.0", "+6.8"]
    assert [ui_html.signed(x, 0) for x in (3, -2, 0)] == ["+3", "\u22122", "0"]
    assert [ui_html.money_delta(x) for x in (1.94, -0.44, 0.0, -0.04)] == ["+\u00a31.9M", "\u2212\u00a30.4M",
                                                                           "\u00a30.0M", "\u00a30.0M"]
    assert ui_html.money_delta(0.123, 2) == "+\u00a30.12M" and ui_html.signed("x") == "+0.0"
    assert not hasattr(planner, "_signed1") and not hasattr(season_record, "signed")
    assert not hasattr(ui_html, "_signed_1")
    assert not re.search(r"def _signed|def _money_delta|(?<!%)\{\w[^{}]*:\+\.\d?f\}", _source("fpl_dashboard.py"))


def test_the_projections_are_written_once_and_read_from_one_file():
    """data/fpl_predictions.csv held the same projections as player_fixture_scores.csv (the app's), as a fallback."""
    assert "fpl_predictions" not in _source("fpl_dashboard.py") and "fpl_predictions" not in _source("precompute.py")
    wf = _source(".github/workflows/precompute.yaml")
    assert "git rm -q --ignore-unmatch data/fpl_predictions.csv" in wf
    assert wf.count("fpl_predictions") == 1


def test_price_watch_history_goes_on_from_the_one_file(tmp_path, monkeypatch):
    """analysis/exp_price_watch.py read the history of fpl_predictions.csv: after it goes, player_fixture_scores.csv's."""
    import subprocess
    import sys

    sys.path.insert(0, str(ROOT / "analysis"))
    import exp_price_watch as pw
    repo = tmp_path / "repo"
    (repo / "data").mkdir(parents=True)
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}

    def git(*args, when=None):
        e = dict(__import__("os").environ, **env, **({"GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when} if when else {}))
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, env=e)

    def snap(name, price):
        (repo / "data" / name).write_text("player_id,price,selected_pct,transfers_in_event,transfers_out_event,x\n"
                                          f"1,{price},5.0,10,2,0\n", encoding="utf-8")
    git("init", "-q")
    for i, (old, new, rm) in enumerate([(5.0, 5.0, False), (5.1, 5.1, False), (None, 5.2, True), (None, 5.3, False)]):
        if old is not None:
            snap("fpl_predictions.csv", old)
        snap("player_fixture_scores.csv", new)
        if rm:
            git("rm", "-q", "data/fpl_predictions.csv")
        git("add", "-A")
        git("commit", "-q", "-m", f"run {i}", when=f"2026-12-2{i}T18:00:00+00:00")
    monkeypatch.setattr(pw, "ROOT", repo)
    monkeypatch.setattr(pw, "CACHE", tmp_path / "cache.csv")
    s = pw.snapshots().sort_values("time")
    assert list(s["price"]) == [5.0, 5.1, 5.2, 5.3] and s["time"].dt.day.tolist() == [20, 21, 22, 23]


# ── A14-07: windows tied; the backup model's column says the weeks it sums ─────────────────────────────────────

def test_the_windows_are_tied_and_the_backup_column_says_five_weeks(offline_app, tmp_path, monkeypatch, offline_data):
    """On the backup model (model v2 failed) the weeks filled are the 5 fixture weeks: the column said '6-GW pts'."""
    import fpl_model_v2
    import fpl_phase2_fixtures
    import planner
    import transfer_maths as tm
    from test_backup_data import backup_files
    assert fpl_model_v2.DETAIL_WEEKS == planner.HORIZON == tm.HORIZON_GWS
    assert fpl_phase2_fixtures.FIXTURE_LOOKAHEAD == tm.FIXTURE_WINDOW_GWS
    for name, src in (("fpl_model_v2.py", r"DETAIL_WEEKS\s*=\s*tm\.HORIZON_GWS"),
                      ("fpl_phase2_fixtures.py", r"FIXTURE_LOOKAHEAD\s*=\s*tm\.FIXTURE_WINDOW_GWS")):
        assert re.search(src, _source(name)), name
    monkeypatch.setenv("FPL_DATA_DIR", str(backup_files(tmp_path, offline_data)))
    from test_pages_offline import _open
    at = _open(54837, "Scout")
    cols = {str(c) for d in at.dataframe for c in d.value.columns}
    assert f"{tm.FIXTURE_WINDOW_GWS}-GW pts" in cols and f"{tm.HORIZON_GWS}-GW pts" not in cols, cols


# ── A14-11: settings in the code, config.py for keys only ───────────────────────────────────────────────────────

def test_no_setting_comes_from_a_local_config_file():
    import subprocess
    tracked = subprocess.run(["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    readers = [f for f in tracked.split() if not f.startswith("tests/")
               and re.search(r"^\s*(from config import|import config\b)", _source(f), re.M)]
    assert readers == ["fpl_phase7_analyst.py"]                    # its keys only (KEY_NAMES, the provider)
    names = re.findall(r"^([A-Z_]+)\s*=", _source("config.example.py"), re.M)
    assert names == ["GROQ_API_KEY"]
