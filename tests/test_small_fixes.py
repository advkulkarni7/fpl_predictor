"""Small back-end fixes (audit #23): the Free Hit points at a blank, the one-match head-to-head
bonuses are gone, modules don't set up file logging at import, and Refresh refetches only this
user's team."""
import subprocess
import sys

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import fpl_phase1_model as p1
import fpl_phase2_fixtures as p2
from conftest import ROOT, TEAM_ID, goto

BOOT = {"teams": [{"id": t} for t in range(1, 5)], "chips": None}


def fixtures(rows):
    return pd.DataFrame(rows, columns=["event", "team_h", "team_a"])


def test_free_hit_points_at_the_blank_not_the_double():
    fx = fixtures([(16, 1, 2), (16, 3, 4),                    # GW16 normal
                   (17, 1, 2), (17, 3, 4), (17, 1, 3),        # GW17: 1 and 3 have doubles
                   (18, 1, 2),                                # GW18: 3 and 4 blank
                   (19, 1, 2), (19, 3, 4), (20, 1, 2), (20, 3, 4)])
    s = p2.build_chip_status(BOOT, fx, current_gw=15, chips_played=[])
    assert s["free_hit_recommendation"] == 18
    assert s["bgw_gws"] == [{"gw": 18, "bgw_teams": 2}]
    assert [d["gw"] for d in s["dgw_gws"]] == [17]


def test_no_blank_no_free_hit_recommendation():
    fx = fixtures([(g, h, a) for g in range(16, 21) for h, a in [(1, 2), (3, 4)]] + [(17, 1, 3)])
    s = p2.build_chip_status(BOOT, fx, current_gw=15, chips_played=[])
    assert s["free_hit_recommendation"] is None and s["dgw_gws"]


def test_head_to_head_history_bonuses_are_gone():
    assert not hasattr(p2, "build_opponent_scoring_map") and not hasattr(p2, "build_cs_probability_map")
    run = pd.DataFrame([{"team_id": 1, "team_name": "A", "gw": 16, "opponent": "B", "opponent_id": 2,
                         "difficulty": 3.0, "difficulty_def": 3.0, "is_home": 1, "is_blank": False, "is_double": False}])
    pred = pd.DataFrame({"player_id": [1], "team_id": [1], "position": ["Defender"],
                         "expected_pts": [4.0], "predicted_pts": [3.0], "price": [5.0]})
    out = p2.build_player_fixture_scores(pred, run, 15, {}, gw_lookahead=1)
    assert not {"opp_scoring_bonus", "cs_history_bonus", "adj_predicted_pts"} & set(out.columns)


def test_importing_modules_sets_up_no_file_logging(tmp_path):
    code = ("import logging, fpl_phase1_model, fpl_phase2_fixtures, fpl_phase3_constraints, chip_planner, "
            "transfer_maths, fpl_phase7_analyst; "
            "print([type(h).__name__ for h in logging.getLogger().handlers])")
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, check=True,
                         env={"PYTHONPATH": str(ROOT), **{k: v for k, v in __import__('os').environ.items()
                                                          if k != "PYTHONPATH"}})
    assert "FileHandler" not in out.stdout, out.stdout
    assert not list(tmp_path.glob("*.log")), "importing wrote a log file"


@pytest.mark.smoke
def test_refresh_refetches_only_this_users_team(monkeypatch, fresh_streamlit_cache):
    other = 1                                             # any other valid team
    calls = []
    real_get = p1._http_get

    def counting_get(url, *a, **kw):
        calls.append(url)
        return real_get(url, *a, **kw)

    monkeypatch.setattr(p1, "_http_get", counting_get)

    def session(team):
        at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
        at.session_state["cfg_team_id"] = team
        at.session_state["entry_gate_done"] = True
        at.run()
        assert not at.exception, [str(e.value) for e in at.exception]
        return at

    mine, theirs = session(TEAM_ID), session(other)
    goto(mine, "Settings")    # Refresh is on Settings (step B: no sidebar)
    mine.run()
    calls.clear()
    mine.button(key="sidebar_refresh_data").click().run()
    assert any(f"entry/{TEAM_ID}/" in u for u in calls), "my team is refetched"
    calls.clear()
    theirs.run()                                          # the other user's next rerun: still cached
    assert not any(f"entry/{other}/" in u for u in calls), calls
