"""Which fixtures count as played (fpl_season.counted_fixture_ids), the same everywhere: a match FPL marks
finished_provisional counts once its score and stats are in, before it is "finished"; a match still in play, or
one without its stats, counts nowhere. Model v2's team table and player rows hold exactly the same fixtures, and
the data job's history refresh fetches and keeps the same ones."""
import warnings

import pandas as pd
import pytest

import fpl_model_v2 as v2
import fpl_phase1_model as p1
from fpl_season import counted_fixture_ids
from test_history_cache import _fake_api, boot as cache_boot

STATS = [{"identifier": "goals_scored", "a": [], "h": [{"value": 1, "element": 2}]}]


def _fixture(fid, gw, h, a, state):
    """One FPL fixture record: 'finished', 'provisional' (finished_provisional only), 'no_stats' (provisional,
    stats not in yet), 'in_play' or 'upcoming'."""
    played = state != "upcoming"
    return {"id": fid, "event": gw, "team_h": h, "team_a": a, "kickoff_time": f"2026-09-{gw * 7:02d}T15:00:00Z",
            "started": played, "finished": state == "finished",
            "finished_provisional": state in ("finished", "provisional", "no_stats"),
            "team_h_score": 1 if played else None, "team_a_score": 0 if played else None,
            "stats": STATS if played and state != "no_stats" else []}


def test_counted_fixture_ids_takes_provisional_and_finished_matches_with_their_stats():
    fx = [_fixture(1, 1, 1, 2, "finished"), _fixture(2, 2, 2, 1, "provisional"), _fixture(3, 3, 1, 2, "in_play"),
          _fixture(4, 3, 2, 1, "no_stats"), _fixture(5, 4, 1, 2, "upcoming")]
    assert counted_fixture_ids(fx) == {1, 2}
    assert counted_fixture_ids(pd.DataFrame(fx)) == {1, 2}          # a DataFrame of the same records
    csv = pd.DataFrame(fx).assign(stats=lambda d: d["stats"].map(lambda s: str(s) if s else "[]"))
    assert counted_fixture_ids(csv) == {1, 2}                       # stats as text, as in a saved CSV


# ── Model v2: hand-worked season ──────────────────────────────────────────────────────────────────────────────
# Two clubs, each with a GK, a FWD and a MID playing 90 minutes. Fixture 1 finished, 2 finished_provisional,
# 3 in play, 4 provisional without stats yet, 5 next week. The history (as FPL's element-summary gives it,
# mid-gameweek) holds rows for 1-4.
XG = {1: {"F1": 0.6, "M1": 0.2, "F2": 0.3, "M2": 0.1},
      2: {"F1": 0.4, "M1": 0.4, "F2": 0.9, "M2": 0.3},
      3: {"F1": 0.5, "M1": 0.0, "F2": 0.2, "M2": 0.0},
      4: {"F1": 0.7, "M1": 0.7, "F2": 0.7, "M2": 0.7}}
SAVES = {1: {"G1": 2, "G2": 3}, 2: {"G1": 5, "G2": 1}, 3: {"G1": 3, "G2": 1}, 4: {"G1": 6, "G2": 6}}
PLAYERS = {"G1": (1, 1, 1), "F1": (2, 4, 1), "M1": (3, 3, 1), "G2": (4, 1, 2), "F2": (5, 4, 2), "M2": (6, 3, 2)}


def _season(tmp_path):
    fx = pd.DataFrame([_fixture(1, 1, 1, 2, "finished"), _fixture(2, 2, 2, 1, "provisional"),
                       _fixture(3, 3, 1, 2, "in_play"), _fixture(4, 3, 2, 1, "no_stats"),
                       _fixture(5, 4, 1, 2, "upcoming")])
    boot = {"teams": [{"id": t, "name": f"Club{t}"} for t in (1, 2)],
            "events": [{"id": g, "deadline_time": f"2026-09-{g * 7 - 1:02d}T10:00:00Z"} for g in (1, 2, 3, 4)],
            "elements": [{"id": pid, "element_type": et, "first_name": "P", "second_name": name, "team": t}
                         for name, (pid, et, t) in PLAYERS.items()]}
    hist = []
    for f in fx[fx["started"]].itertuples():
        for name, (pid, et, t) in PLAYERS.items():
            hist.append({"player_id": pid, "fixture": f.id, "round": f.event, "was_home": t == f.team_h,
                         "kickoff_time": f.kickoff_time, "minutes": 90, "starts": 1,
                         "expected_goals": XG[f.id].get(name, 0.0), "expected_assists": 0.0,
                         "expected_goals_conceded": 1.0, "total_points": 2, "goals_scored": 0, "assists": 0,
                         "saves": SAVES[f.id].get(name, 0), "bonus": 0, "yellow_cards": 0, "red_cards": 0,
                         "defensive_contribution": 0})
    prior = tmp_path / "vaastav_2025-26"        # last season: other players, so no last-season terms below
    prior.mkdir()
    pd.DataFrame({"id": [1, 2], "name": ["Club1", "Club2"]}).to_csv(prior / "teams.csv", index=False)
    pd.DataFrame({"id": [1], "event": [1], "finished": [True], "team_h": [1], "team_a": [2], "team_h_score": [1],
                  "team_a_score": [1], "kickoff_time": ["2026-04-01T15:00:00Z"]}).to_csv(prior / "fixtures.csv",
                                                                                        index=False)
    pd.DataFrame([{"name": "Old Timer", "position": "FWD", "team": "Club1", "fixture": 1, "minutes": 90,
                   "expected_goals": 0.5, "expected_assists": 0.1, "starts": 1, "bonus": 0, "saves": 0,
                   "yellow_cards": 0, "red_cards": 0, "kickoff_time": "2026-04-01T15:00:00Z", "goals_scored": 0,
                   "assists": 0}]).to_csv(prior / "gws__merged_gw.csv", index=False)
    return boot, fx, pd.DataFrame(hist), prior


@pytest.fixture
def season(tmp_path):
    warnings.filterwarnings("ignore")
    boot, fx, hist, prior = _season(tmp_path)
    return v2.load_live_data(boot, fx, hist, prior)


def test_a_provisional_fixture_is_in_both_tables(season):
    assert set(season.tm["fixture"]) == set(season.pm["fixture"]) == {1, 2}


def test_a_fixture_in_play_or_without_stats_is_in_neither_table(season):
    for fid in (3, 4):
        assert fid not in set(season.tm["fixture"]) and fid not in set(season.pm["fixture"])


def test_rates_match_a_hand_worked_example(season):
    """Fixtures 1 and 2 only, each weighted W_RECENT (both are in the last RECENT_GWS weeks), so the weight
    cancels in each ratio but not in the pseudo-exposure.
    Keepers: G1 faced Club2's xG 0.4 + 1.2 = 1.6 and made 2 + 5 = 7 saves; G2 faced 0.8 + 0.8 = 1.6, 4 saves.
      prior = (14 + 8) / (3.2 + 3.2) = 3.4375 saves per xG faced; k = SAVE_PSEUDO_XG = 6 (last season: none of them)
      G1 = (14 + 6 x 3.4375) / (3.2 + 6) = 34.625 / 9.2;  G2 = (8 + 20.625) / 9.2 = 28.625 / 9.2
    Forwards: F1 0.6 + 0.4 = 1.0 xG of Club1's 0.8 + 0.8 = 1.6; F2 0.3 + 0.9 = 1.2 of Club2's 0.4 + 1.2 = 1.6.
      prior = (2.0 + 2.4) / (3.2 + 3.2) = 0.6875;  k = SHARE_PSEUDO_EXPOSURE = 2
      F1 = (2.0 + 2 x 0.6875) / (3.2 + 2) = 3.375 / 5.2;  F2 = (2.4 + 1.375) / 5.2 = 3.775 / 5.2"""
    assert v2.W_RECENT == 2.0 and v2.SHARE_PSEUDO_EXPOSURE == 2.0 and v2.SAVE_PSEUDO_XG == 6.0
    rates = v2.player_rates(season, season.deadlines[4], 4)
    assert rates.loc[1, "save_ratio"] == pytest.approx(34.625 / 9.2)
    assert rates.loc[4, "save_ratio"] == pytest.approx(28.625 / 9.2)
    assert rates.loc[2, "share_xg"] == pytest.approx(3.375 / 5.2)
    assert rates.loc[5, "share_xg"] == pytest.approx(3.775 / 5.2)


# ── The data job's history refresh ────────────────────────────────────────────────────────────────────────────
HIST_FX = pd.DataFrame([_fixture(1, 1, 1, 3, "finished"), _fixture(2, 2, 2, 3, "finished"),
                        _fixture(3, 3, 1, 2, "provisional"), _fixture(4, 4, 3, 1, "in_play")])


def test_history_refresh_fetches_a_provisional_fixture_and_keeps_no_match_in_play(monkeypatch):
    """Club A (players 1, 2) and B (3) have played fixture 3, provisional; A is now playing C in fixture 4."""
    calls = []
    rounds = {1: [1, 2], 2: [1, 2], 3: [1, 2], 4: [1, 2]}
    _fake_api(monkeypatch, rounds, calls)
    cached = p1._fetch_fresh_history(cache_boot())
    calls.clear()
    rounds.update({1: [1, 2, 3, 4], 2: [1, 2, 3, 4], 3: [1, 2, 3]})
    full, n = p1.update_history_incremental(cached, cache_boot(checked=False), HIST_FX)
    assert sorted(calls) == [1, 2, 3] and n == 3          # A and B; C's counted matches are cached and finished
    assert full[full.player_id == 1]["round"].tolist() == [1, 2, 3]
    assert 4 not in set(full["fixture"])                  # the match in play is left out


def test_full_history_fetch_keeps_no_match_in_play(monkeypatch, tmp_path):
    rounds = {1: [1, 2, 3, 4], 2: [1, 2, 3, 4], 3: [1, 2, 3], 4: [1, 2, 4]}
    _fake_api(monkeypatch, rounds, [])
    monkeypatch.setattr(p1, "CACHE_FILE", str(tmp_path / "player_history_cache.csv"))
    monkeypatch.setattr(p1, "check_cache_staleness", lambda *a: False)
    monkeypatch.setattr(p1, "fetch_current_gw", lambda b: 4)
    df = p1.build_player_history_df(cache_boot(checked=False), fixtures_df=HIST_FX)
    assert set(df["fixture"]) == {1, 2, 3}
    assert set(pd.read_csv(tmp_path / "player_history_cache.csv")["fixture"]) == {1, 2, 3}
