"""FPL sends some numbers as text ("0.45"): fetched history rows must hold numbers, as the cached rows do.

On 30 Dec FPL added Ezenwata (CHE), who had played in GW18. His fetched rows held expected_goals_conceded as
text next to Chelsea's cached rows (numbers, read back from the cache file), and build_custom_difficulty
stopped every data run: TypeError: '>=' not supported between instances of 'float' and 'str'.
"""
import logging

import numpy as np
import pandas as pd

import fpl_phase1_model as p1
from fpl_phase2_fixtures import build_custom_difficulty

TEXT_NUMBERS = ["influence", "creativity", "threat", "ict_index", "expected_goals", "expected_assists",
                "expected_goal_involvements", "expected_goals_conceded"]


def boot(new_player=False):
    players = [(1, 1), (2, 1), (3, 2)] + ([(5, 1)] if new_player else [])
    return {"teams": [{"id": 1, "name": "A"}, {"id": 2, "name": "B"}],
            "element_types": [{"id": 2, "singular_name": "Defender"}],
            "events": [{"id": 1, "deadline_time": "2026-08-20T17:30:00Z", "data_checked": True}],
            "elements": [{"id": i, "first_name": "P", "second_name": str(i), "element_type": 2, "team": t,
                          "now_cost": 45, "status": "a", "selected_by_percent": "1.0"} for i, t in players]}


def fpl_rows(pid, xgc="1.23", threat="4.0"):
    """One GW1 row as FPL's element-summary sends it: the text numbers as text."""
    team = 2 if pid == 3 else 1
    return [{"round": 1, "fixture": 1, "kickoff_time": "2026-08-22T15:00:00Z", "was_home": team == 1,
             "opponent_team": 2 if team == 1 else 1, "total_points": 2, "minutes": 90, "goals_scored": 0,
             "assists": 0, "clean_sheets": 0, "goals_conceded": 1, "bonus": 0, "saves": 0, "yellow_cards": 0,
             "value": 45, "influence": "10.2", "creativity": "3.1", "threat": threat, "ict_index": "1.7",
             "expected_goals": "0.05", "expected_assists": "0.02", "expected_goal_involvements": "0.07",
             "expected_goals_conceded": xgc}]


def fixtures():
    played = {"started": True, "finished": True, "finished_provisional": True, "team_h_score": 1,
              "team_a_score": 0, "stats": [{"identifier": "goals_scored"}]}
    return pd.DataFrame([{"id": 1, "event": 1, "team_h": 1, "team_a": 2,
                          "kickoff_time": "2026-08-22T15:00:00Z", **played}])


def fake_fpl(monkeypatch, rows_by_player):
    monkeypatch.setattr(p1, "fetch_player_history", lambda pid, retries=1: rows_by_player[pid])
    monkeypatch.setattr(p1.time, "sleep", lambda s: None)


def test_a_new_players_text_row_next_to_cached_number_rows_for_his_club_and_match(monkeypatch, tmp_path):
    rows = {pid: fpl_rows(pid) for pid in (1, 2, 3, 5)}
    fake_fpl(monkeypatch, rows)
    # Players 1-3 come from the cache file: written and read back, so their text numbers are numbers.
    path = tmp_path / "player_history_cache.csv"
    p1._fetch_fresh_history(boot()).to_csv(path, index=False)
    cached = pd.read_csv(path)
    assert cached["expected_goals_conceded"].dtype == float
    # Player 5 is new to FPL, in club A, and played fixture 1: fetched now, next to club A's cached rows.
    full, n = p1.update_history_incremental(cached, boot(new_player=True), fixtures())
    assert n == 1
    assert set(full[full.fixture == 1]["player_id"]) == {1, 2, 3, 5}
    difficulty = build_custom_difficulty(full, boot(new_player=True))      # raised the TypeError before the fix
    assert set(difficulty) == {1, 2}
    for col in TEXT_NUMBERS:
        assert pd.api.types.is_float_dtype(full[col]), col


def test_every_number_fpl_sends_as_text_is_a_number_and_real_text_stays_text(monkeypatch):
    rows = {1: fpl_rows(1)}
    rows[1][0]["some_new_fpl_field"] = "2.5"       # a field FPL might add later, also sent as text
    fake_fpl(monkeypatch, rows)
    b = boot()
    b["elements"] = b["elements"][:1]
    fresh = p1._fetch_fresh_history(b)
    for col in TEXT_NUMBERS + ["some_new_fpl_field"]:
        assert pd.api.types.is_float_dtype(fresh[col]), col
    assert fresh.loc[0, "expected_goals_conceded"] == 1.23
    assert fresh.loc[0, "some_new_fpl_field"] == 2.5
    assert fresh.loc[0, "kickoff_time"] == "2026-08-22T15:00:00Z"    # text stays text
    assert fresh["was_home"].dtype == bool


def test_a_value_that_isnt_a_number_is_left_missing_and_logged_never_zero(monkeypatch, caplog):
    rows = {1: fpl_rows(1, xgc="n/a", threat="")}
    fake_fpl(monkeypatch, rows)
    b = boot()
    b["elements"] = b["elements"][:1]
    with caplog.at_level(logging.WARNING, logger=p1.log.name):
        fresh = p1._fetch_fresh_history(b)                          # doesn't stop the run
    assert np.isnan(fresh.loc[0, "expected_goals_conceded"])         # missing, not 0
    assert np.isnan(fresh.loc[0, "threat"])
    assert fresh.loc[0, "influence"] == 10.2                         # the row's other numbers are kept
    text = caplog.text
    assert "player 1" in text and "expected_goals_conceded" in text and "'n/a'" in text
    assert "threat" in text
