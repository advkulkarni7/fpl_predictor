"""January movers, new arrivals, double and blank gameweeks (wrap-up items 6 and 7)."""
import types

import numpy as np
import pandas as pd
import pytest

import fpl_model_v2 as v2
import transfer_maths as tm
from test_transfer_maths import base_squad, make_players


# ── Item 6: a player who changes club ───────────────────────────────────────

def _vaastav_dir(tmp_path):
    """Minimal last-season files so load_live_data can run."""
    d = tmp_path / "vaastav_2025-26"
    d.mkdir()
    pd.DataFrame({"id": [1, 2], "name": ["A", "B"]}).to_csv(d / "teams.csv", index=False)
    pd.DataFrame({"id": [1], "event": [1], "finished": [True], "team_h": [1], "team_a": [2], "team_h_score": [1],
                  "team_a_score": [0], "kickoff_time": ["2026-04-01T15:00:00Z"]}).to_csv(d / "fixtures.csv", index=False)
    pd.DataFrame({"name": ["P 1"], "position": ["MID"], "team": ["A"], "fixture": [1], "minutes": [90],
                  "expected_goals": [0.3], "expected_assists": [0.1], "starts": [1], "bonus": [0], "saves": [0],
                  "yellow_cards": [0], "red_cards": [0], "kickoff_time": ["2026-04-01T15:00:00Z"],
                  "goals_scored": [0], "assists": [0]}).to_csv(d / "gws__merged_gw.csv", index=False)
    return d


def test_old_matches_stay_with_the_old_club(tmp_path):
    """FPL's history has no club column: each match is credited to the side the player was on."""
    boot = {"teams": [{"id": t, "name": n} for t, n in [(1, "A"), (2, "B"), (3, "C")]],
            "events": [{"id": g, "deadline_time": f"2026-09-{g:02d}T10:00:00Z"} for g in (1, 2, 3, 4)],
            "elements": [{"id": 1, "element_type": 3, "first_name": "P", "second_name": "1", "team": 3}]}
    fx = pd.DataFrame({"id": [1, 2, 3, 4], "event": [1, 2, 3, 4], "finished": [True, True, True, False],
                       "team_h": [1, 2, 3, 3], "team_a": [2, 3, 1, 2], "team_h_score": [1, 0, 2, None],
                       "team_a_score": [1, 1, 0, None], "kickoff_time": [f"2026-09-{g:02d}T15:00:00Z" for g in (1, 2, 3, 4)]})
    # fixture 1: home for A; fixture 2 (B v C): away, so C; fixture 3 (C v A): home, so C
    hist = pd.DataFrame({"player_id": [1, 1, 1], "fixture": [1, 2, 3], "was_home": [True, False, True],
                         "round": [1, 2, 3], "minutes": [90, 90, 90], "kickoff_time": fx.kickoff_time[:3],
                         "expected_goals": [0.2, 0.3, 0.4], "expected_assists": [0, 0, 0],
                         "expected_goals_conceded": [1, 1, 1], "starts": [1, 1, 1], "total_points": [2, 2, 2]})
    d = v2.load_live_data(boot, fx, hist, _vaastav_dir(tmp_path))
    assert d.pm.sort_values("fixture")["team"].tolist() == [1, 3, 3]   # A, then C after the move


def test_new_arrival_without_history_gets_position_prior_share():
    """No Premier League history: no exposure, so his shares are exactly the position priors."""
    data = types.SimpleNamespace(
        pm=pd.DataFrame({"player_id": [1, 1], "kickoff": pd.to_datetime(["2026-09-01", "2026-09-08"], utc=True),
                         "round": [1, 2], "minutes": [90, 90], "team": [1, 1], "fixture": [1, 2],
                         "expected_goals": [0.5, 0.5], "expected_assists": [0.1, 0.1], "saves": [0, 0],
                         "bonus": [0, 0], "yellow_cards": [0, 0], "red_cards": [0, 0], "defensive_contribution": [0, 0],
                         "pos": ["MID", "MID"]}),
        tm=pd.DataFrame({"fixture": [1, 2], "team": [1, 1], "xg": [1.5, 1.5], "xg_opp": [1.0, 1.0]}),
        ls_player=pd.DataFrame(columns=["ls_xg", "ls_expo", "ls_xa", "ls_expo_a", "ls_dc_app60", "ls_dc_hits",
                                        "ls_apps", "ls_bonus", "ls_min", "ls_yc", "ls_rc"]),
        players=pd.DataFrame({"pos": ["MID", "MID"]}, index=[1, 99]))
    rates = v2.player_rates(data, pd.Timestamp("2026-09-20", tz="UTC"), 3)
    assert 99 not in rates.index                          # no history: no row of his own
    rows = pd.DataFrame({"player_id": [1, 99], "pos": ["MID", "MID"]})
    r = v2.fill_new_players(rows.join(rates.drop(columns="pos"), on="player_id"), rates).set_index("player_id")
    assert r.loc[99, "share_xg"] == pytest.approx(rates.loc[1, "prior_xg"]) and r.loc[99, "share_xg"] > 0
    assert r.loc[99, "bonus_rate"] == pytest.approx(rates.loc[1, "bonus_rate"])


# ── Item 7: doubles and blanks ──────────────────────────────────────────────

def test_transfer_maths_counts_a_double_and_a_blank():
    """A double scores both games in that week's best XI; a blank scores zero."""
    weeks = {100: [5.0, 10.0, 0.0, 5.0, 5.0]}            # GW2 double (two 5s), GW3 blank
    sq = base_squad()
    pool = make_players(100, {"Midfielder": [5.0]}, weeks=weeks)
    cols = ["expected_pts", "proj_gw2", "proj_gw3", "proj_gw4", "proj_gw5"]
    s = tm.single_moves(sq, pool, bank=1.0, cols=cols)
    row = s[(s["out_name"] == "P11") & (s["in_name"] == "P100")].iloc[0]
    sq2 = tm.apply_moves(sq, pool, [row])
    gain_by_week = tm.xi_points(sq2, cols) - tm.xi_points(sq, cols)
    assert gain_by_week[1] > gain_by_week[0] > 0          # the double week is worth more
    # blank week: he scores 0, so the XI loses the sold midfielder's 4.0 to the next-best starter
    sq_blank = sq2.copy()
    assert gain_by_week[2] < 0
    assert gain_by_week[2] == pytest.approx(
        tm.xi_points(sq[sq.player_name != "P11"].assign(proj_gw3=lambda d: d["proj_gw3"]).pipe(
            lambda d: pd.concat([d, pool.assign(proj_gw3=0.0)])), ["proj_gw3"])[0] - tm.xi_points(sq, ["proj_gw3"])[0])


def test_xi_picker_benches_blank_players_and_takes_doubles():
    import fpl_phase4_optimizer as p4
    sq = base_squad().assign(combined_score=1.0, predicted_pts=1.0, team_name=lambda d: "T" + d["player_id"].astype(str))
    sq["is_blank_next_gw"] = False
    top = sq.loc[sq["expected_pts"].idxmax(), "player_id"]
    sq.loc[sq["player_id"] == top, "is_blank_next_gw"] = True   # best player has no fixture
    dbl = sq[(sq.position == "Midfielder")].nsmallest(1, "expected_pts")["player_id"].iloc[0]
    sq.loc[sq["player_id"] == dbl, "expected_pts"] = 12.0      # two fixtures this week
    r = p4.optimize_xi_ilp(sq)
    xi = set(r["starting_xi"]["player_id"])
    assert top not in xi and dbl in xi


def test_chip_planner_prefers_the_double_week_for_bench_boost():
    import chip_planner as cp
    rows = []
    for i in range(15):
        pos = ["Goalkeeper"] * 2 + ["Defender"] * 5 + ["Midfielder"] * 5 + ["Forward"] * 3
        r = {"player_id": i + 1, "player_name": f"P{i}", "position": pos[i], "team_name": f"T{i}", "price": 5.0,
             "expected_pts": 4.0, "gw17_difficulty": 3, "gw17_opponent": "X", "gw18_difficulty": 3,
             "gw18_opponent": "X & Y" if i >= 11 else "X", "gw19_difficulty": 3, "gw19_opponent": "X"}
        rows.append(r)
    team = pd.DataFrame(rows)
    for gw in (17, 18, 19):
        team[f"gw{gw}_double"] = team[f"gw{gw}_opponent"].str.contains("&")
    pts = {gw: cp.project_gw_points(team, gw, 17) for gw in (17, 18, 19)}
    # the bench (players 12-15) has a double in GW18: their GW18 projection doubles
    bench = team["player_id"] >= 12
    assert (pts[18][bench] > pts[17][bench] * 1.5).all()
    assert np.allclose(pts[19][bench], pts[17][bench])


def _synthetic_season(tmp_path):
    """4 clubs x 5 players (GK, DEF, MID, FWD starters + a MID sub), GW1-3 played; in GW4 club 1 has
    two fixtures and club 4 none. Plus a tiny last season with the same clubs."""
    teams = [1, 2, 3, 4]
    types_ = [1, 2, 3, 4, 3]
    els, pid = [], 1
    for t in teams:
        for j, et in enumerate(types_):
            els.append({"id": pid, "element_type": et, "first_name": "P", "second_name": f"{t}{j}", "team": t,
                        "chance_of_playing_next_round": None, "status": "a", "penalties_order": None})
            pid += 1
    games = {1: [(1, 2), (3, 4)], 2: [(1, 3), (2, 4)], 3: [(1, 4), (2, 3)], 4: [(1, 2), (3, 1)]}
    fx, hist, fid = [], [], 1
    for gw, pairs in games.items():
        for h, a in pairs:
            ko = f"2026-09-{gw * 7:02d}T{12 + fid % 5:02d}:00:00Z"
            done = gw <= 3
            fx.append({"id": fid, "event": gw, "finished": done, "team_h": h, "team_a": a,
                       "team_h_score": 1 if done else None, "team_a_score": 0 if done else None, "kickoff_time": ko})
            if done:
                for e in els:
                    if e["team"] not in (h, a):
                        continue
                    sub = e["second_name"].endswith("4")
                    mins = (0 if (fid + e["id"]) % 2 else 25) if sub else 90
                    hist.append({"player_id": e["id"], "fixture": fid, "was_home": e["team"] == h, "round": gw,
                                 "kickoff_time": ko, "minutes": mins, "starts": 0 if sub else 1,
                                 "expected_goals": 0.3 if e["element_type"] == 4 else 0.1, "expected_assists": 0.1,
                                 "expected_goals_conceded": 1.0, "total_points": 2, "goals_scored": 0, "assists": 0,
                                 "clean_sheets": 0, "goals_conceded": 1, "saves": 2 if e["element_type"] == 1 else 0,
                                 "bonus": 0, "bps": 10, "yellow_cards": 0, "red_cards": 0, "defensive_contribution": 5})
            fid += 1
    boot = {"teams": [{"id": t, "name": f"Club{t}"} for t in teams],
            "events": [{"id": g, "deadline_time": f"2026-09-{g * 7 - 1:02d}T10:00:00Z"} for g in games],
            "elements": els}
    d = tmp_path / "vaastav_2025-26"
    d.mkdir()
    pd.DataFrame({"id": teams, "name": [f"Club{t}" for t in teams]}).to_csv(d / "teams.csv", index=False)
    pd.DataFrame({"id": [1, 2], "event": [1, 1], "finished": [True, True], "team_h": [1, 3], "team_a": [2, 4],
                  "team_h_score": [2, 1], "team_a_score": [1, 1],
                  "kickoff_time": ["2026-04-01T15:00:00Z"] * 2}).to_csv(d / "fixtures.csv", index=False)
    pd.DataFrame([{"name": f"P {e['second_name']}", "position": {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}[e["element_type"]],
                   "team": f"Club{e['team']}", "fixture": 1 if e["team"] in (1, 2) else 2, "minutes": 90,
                   "expected_goals": 0.2, "expected_assists": 0.1, "starts": 1, "bonus": 0, "saves": 0,
                   "yellow_cards": 0, "red_cards": 0, "kickoff_time": "2026-04-01T15:00:00Z", "goals_scored": 0,
                   "assists": 0} for e in els]).to_csv(d / "gws__merged_gw.csv", index=False)
    return boot, pd.DataFrame(fx), pd.DataFrame(hist), d


def test_v2_projects_a_double_and_a_blank_gameweek(tmp_path):
    """Through v2's own projections (live path, as production): club 1 plays twice in GW4, club 4 not at all."""
    import warnings
    warnings.filterwarnings("ignore")
    boot, fx, hist, prior = _synthetic_season(tmp_path)
    d = v2.load_live_data(boot, fx, hist, prior)
    m = v2.ModelV2(d)
    r, _ = m.predict_gw(4, live=True, as_of_gw=4)
    per = r.groupby(["player_id", "team"]).agg(n=("fixture", "size"), x=("xpts", "sum")).reset_index()
    assert (per[per.team == 1].n == 2).all()            # two rows each for the double
    assert 4 not in set(per.team)                        # blank: no rows, so 0 for the week
    single = r[r.team == 1].groupby("player_id")["xpts"].max()
    t = per[per.team == 1].set_index("player_id").x
    assert (t > 1.5 * single.reindex(t.index)).all()     # a double is close to two games
    # the weekly projection table (project_live's aggregation) keeps the double as one summed value
    week = r.groupby("player_id")["xpts"].sum().reindex([e["id"] for e in boot["elements"]]).fillna(0.0)
    assert (week[[e["id"] for e in boot["elements"] if e["team"] == 4]] == 0).all()
