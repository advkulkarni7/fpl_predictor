"""The data job's per-fixture details for the next 6 GWs (overnight 21 Dec, step 4): fpl_model_v2.fixture_details,
the opponents' recent defence, the players' last scores, and the file's size cap (precompute.capped_csv). Fixed
data only."""
import numpy as np
import pandas as pd
import pytest

import fpl_model_v2 as mv
import precompute


def _rows() -> tuple[pd.DataFrame, pd.DataFrame]:
    """GW 17: fixture 1, team 10 (home) v 20; a striker (7), a keeper (8) and a player who won't play (9)."""
    lam = pd.DataFrame({"id": [1], "event": [17], "team_h": [10], "team_a": [20], "kickoff": [pd.Timestamp("2026-12-26")],
                        "lam_h": [1.8], "lam_a": [0.9]})
    r = pd.DataFrame({"player_id": [7, 8, 9], "fixture": [1, 1, 1], "was_home": [True, True, False], "team": [10, 10, 20],
                      "pos": ["FWD", "GKP", "MID"], "lam_for": [1.8, 1.8, 0.9], "lam_against": [0.9, 0.9, 1.8],
                      "p_start": [0.9, 0.95, 0.0], "p_app": [0.95, 0.96, 0.01], "p_goal": [0.45, 0.0, 0.0],
                      "p_assist": [0.2, 0.01, 0.0], "xg": [0.6, 0.0, 0.0], "xa": [0.2, 0.01, 0.0],
                      "exp_saves": [1.0, 2.4, 0.5], "xpts": [6.1, 4.2, 0.0],
                      **{c: [0.5, 0.4, 0.0] for c in mv.POINT_PARTS}})
    r["xpts"] = r[list(mv.POINT_PARTS)].sum(axis=1)
    return r, lam


def test_each_player_fixture_gets_the_models_numbers():
    r, lam = _rows()
    defence = pd.DataFrame({"gc": [9], "xgc": [8.4], "games": [6]}, index=pd.Index([20], name="team"))
    scores = pd.Series({7: "2 8 1 6 13"})
    d = mv.fixture_details(r, lam, 17, defence, scores)
    assert list(d["player_id"]) == [7, 8]                                  # 9 won't play: left out
    s = d[d.player_id == 7].iloc[0]
    assert (s.gw, s.fixture, s.team, s.opp, s.home) == (17, 1, 10, 20, 1)
    assert s.team_xg == 1.8 and s.team_xga == 0.9 and s.team_cs == pytest.approx(round(float(mv.cs_prob(0.9)), 3))
    assert (s.p_score, s.p_assist, s.opp_gc6, s.opp_xgc6, s.opp_games6, s.last5) == (0.45, 0.2, 9, 8.4, 6, "2 8 1 6 13")
    assert s.exp_saves == 0.0 and d[d.player_id == 8].iloc[0].exp_saves == 2.4          # saves for keepers only
    assert s.xpts == pytest.approx(sum(s[c] for c in mv.POINT_PARTS))                    # the parts add up
    assert d[d.player_id == 8].iloc[0].last5 == ""                                       # no history yet


def test_an_unknown_opponents_defence_is_left_blank():
    r, lam = _rows()
    d = mv.fixture_details(r, lam, 17, pd.DataFrame(columns=["gc", "xgc", "games"]), pd.Series(dtype=str))
    assert d["opp_gc6"].isna().all() and d["opp_xgc6"].isna().all()
    assert mv.fixture_details(pd.DataFrame(), lam, 17, pd.DataFrame(), pd.Series(dtype=str)).empty


def test_recent_defence_is_the_last_n_games():
    tm = pd.DataFrame({"team": [20] * 8, "kickoff": pd.date_range("2026-10-01", periods=8, freq="7D"),
                       "conceded": [5, 5, 1, 1, 1, 1, 1, 1], "xg_opp": [3.0, 3.0] + [0.5] * 6})
    d = mv.team_recent_defence(tm, n=6)
    assert (d.loc[20, "gc"], d.loc[20, "xgc"], d.loc[20, "games"]) == (6, 3.0, 6)        # the two old games left out
    assert mv.team_recent_defence(pd.DataFrame()).empty


def test_last_scores_are_the_last_n_matches_oldest_first():
    pm = pd.DataFrame({"player_id": [7] * 6 + [8], "kickoff": pd.date_range("2026-10-01", periods=7, freq="7D"),
                       "total_points": [1, 2, 8, 1, 6, 13, 3]})
    s = mv.last_scores(pm, n=5)
    assert s[7] == "2 8 1 6 13" and s[8] == "3"
    assert mv.last_scores(pd.DataFrame()).empty


def test_the_file_stays_under_its_cap_by_leaving_out_the_lowest_scorers():
    df = pd.DataFrame({"player_id": np.repeat(np.arange(50), 6), "gw": np.tile(np.arange(17, 23), 50),
                       "xpts": np.repeat(np.arange(50, 0, -1), 6) / 10.0, "pad": "x" * 40})
    full = df.to_csv(index=False)
    text, left_out = precompute.capped_csv(df, len(full.encode("utf-8")) + 10)
    assert text == full and left_out == 0
    cap = len(full.encode("utf-8")) // 2
    text, left_out = precompute.capped_csv(df, cap)
    kept = pd.read_csv(pd.io.common.StringIO(text))
    assert len(text.encode("utf-8")) <= cap and left_out > 0
    assert set(kept["player_id"]) == set(range(50 - left_out))               # the highest scorers kept
    assert len(kept) == 6 * (50 - left_out)                                  # each kept player with all his weeks
