"""Finish phase 3 (model and planner): each kept change, and each fix, fails on the code before."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest
import requests

import precompute
from conftest import ROOT


# ── A5-01, A5-02: a club-match's start chances add up to a team ─────────────────────────────────────────────────

def _club_rows(pos, p_start, team=1, fixture=10):
    p_start = np.array(p_start, dtype=float)
    return pd.DataFrame({"player_id": range(len(p_start)), "pos": pos, "team": team, "fixture": fixture,
                         "p_start": p_start, "p_app": np.minimum(p_start + 0.1, 1.0), "p_60": p_start * 0.9})


def test_a_clubs_outfield_start_chances_add_to_ten_and_keepers_to_one():
    """Audit A5-01 (Fulham GW17 7.6 outfield starters, Nott'm Forest 11.6) and A5-02 (Brentford GW17: Kelleher
    suspended 0, Valdimarsson 0.58, Balcombe 0.01, so 0.59 of a keeper; GW18 on 1.10)."""
    import fpl_model_v2 as mv
    assert (mv.CLUB_OUTFIELD_STARTERS, mv.CLUB_KEEPERS) == (10.0, 1.0)
    fulham = _club_rows(["DEF"] * 6 + ["MID"] * 6 + ["FWD"] * 4, [0.9, 0.85, 0.8, 0.7, 0.3, 0.1, 0.9, 0.8, 0.7, 0.4,
                                                                  0.2, 0.05, 0.7, 0.2, 0.0, 0.0])
    gk17 = _club_rows(["GKP"] * 3, [0.0, 0.58, 0.01], team=2, fixture=11)
    gk18 = _club_rows(["GKP"] * 3, [0.52, 0.58, 0.01], team=2, fixture=12)
    out = mv.scale_club_starts(pd.concat([fulham, gk17, gk18], ignore_index=True), mv.CLUB_OUTFIELD_STARTERS,
                               mv.CLUB_KEEPERS)
    sums = out.groupby("fixture")["p_start"].sum()
    assert abs(sums[10] - 10.0) < 1e-6 and abs(sums[11] - 1.0) < 1e-6 and abs(sums[12] - 1.0) < 1e-6
    assert out["p_start"].max() <= 1.0 and (out["p_app"] >= out["p_start"]).all() and (out["p_60"] <= out["p_app"]).all()
    f = out.loc[:15, "p_start"].values / fulham["p_start"].replace(0, np.nan).values
    assert np.nanmax(f) > 1.2                                   # Fulham's starters scaled up, ...
    assert out.loc[[14, 15], "p_start"].tolist() == [0.0, 0.0]  # ... a player out stays out (FPL's flag comes first)
    assert out.loc[16, "p_start"] == 0.0 and out.loc[17, "p_start"] > 0.95     # Valdimarsson takes Kelleher's place
    assert abs(out.loc[1, "p_60"] / out.loc[1, "p_start"] - 0.9) < 1e-9       # his 60 minutes move with his start


def test_the_club_scaling_comes_after_fplss_flags_in_the_live_projections():
    import inspect

    import fpl_model_v2 as mv
    src = inspect.getsource(mv.ModelV2.predict_gw)
    assert src.index("rows[c] *= ch") < src.index("scale_club_starts(")


# ── A5-03: a keeper's save rate from a tiny sample ──────────────────────────────────────────────────────────────

def _keeper_data(ls_saves: float):
    """Three keepers: two with 10 games, one (id 3) with one 57-minute game and 5 saves; last season id 3 made
    ls_saves saves against 10 xG faced."""
    import types
    rows = []
    for pid, games, saves in ((1, 10, 3), (2, 10, 2), (3, 1, 5)):
        for g in range(games):
            rows.append({"player_id": pid, "fixture": 100 * pid + g, "team": pid, "round": g + 1, "pos": "GKP",
                         "kickoff": pd.Timestamp("2026-09-01", tz="UTC") + pd.Timedelta(days=7 * g),
                         "minutes": 57 if pid == 3 else 90, "saves": saves, "expected_goals": 0.0,
                         "expected_assists": 0.0, "defensive_contribution": 0, "bonus": 0, "yellow_cards": 0,
                         "red_cards": 0})
    pm = pd.DataFrame(rows)
    tm = pd.DataFrame({"fixture": pm["fixture"], "team": pm["team"], "xg": 1.2, "xg_opp": 1.5})
    ls = pd.DataFrame({c: 0.0 for c in ("ls_xg", "ls_xa", "ls_expo", "ls_expo_a", "ls_min", "ls_starts", "ls_apps",
                                         "ls_app60", "ls_dc_app60", "ls_dc_hits", "ls_bonus", "ls_saves", "ls_expo_c",
                                         "ls_yc", "ls_rc", "ls_matches")}, index=pd.Index([3], name="player_id"))
    ls.loc[3, ["ls_saves", "ls_expo_c"]] = ls_saves, 10.0
    return types.SimpleNamespace(pm=pm, tm=tm, ls_player=ls,
                                 players=pd.DataFrame({"pos": "GKP"}, index=pd.Index([1, 2, 3], name="player_id")))


def test_a_keepers_save_rate_from_one_game_is_shrunk_with_last_season():
    """Audit A5-03: Valdimarsson (one 57-minute game, 5 saves) was at 3.13 saves per xG faced against a median of
    1.96. Now 6 xG of the keepers' average and last season's saves at W_LAST (PLAN's proposal)."""
    import fpl_model_v2 as mv
    assert (mv.SAVE_PSEUDO_XG, mv.SAVE_LAST_SEASON) == (6.0, True)
    before = pd.Timestamp("2027-01-01", tz="UTC")
    low, high = (mv.player_rates(_keeper_data(s), before, 20).loc[3, "save_ratio"] for s in (10.0, 40.0))
    avg = mv.player_rates(_keeper_data(10.0), before, 20).loc[[1, 2], "save_ratio"].mean()
    assert low < high                                       # last season's saves count
    one_game = 5 / (1.5 * 57 / 90)                          # his raw rate: 5.3 saves per xG faced
    assert abs(low - avg) < 0.5 * abs(one_game - avg)        # pulled most of the way to the keepers' average


# ── A2-06: a plan the cards quote close to the chosen one is solved precisely ─────────────────────────────────────

def _plan(total: float, precise: bool, slack: float, moves=()):
    import planner
    week = planner.Week(gw=17, chip=None, moves=list(moves), free_transfers=1, hit=0, points=50.0, xi=[], captain=None,
                        squad=[])
    return planner.Plan(weeks=[week], total=total, objective=total, ft_end=1, bound=total + slack, precise=precise)


def test_a_runner_up_within_two_points_is_solved_precisely(monkeypatch):
    """Audit A2-06 (1662143): the roll plan, solved only to the fast 0.5% gap, played a week 1.1 pts below its best,
    so its total and its gap to the chosen plan on the cards were off. Settled calls left it so."""
    import planner
    calls = []

    def fake(*args, week1=None, precise=True, **kw):
        calls.append((week1, precise))
        if week1 == "use":
            return _plan(100.0, precise, 0.1, moves=[(1, 2)])
        return _plan(99.4 if precise else 98.3, precise, 0.05 if precise else 1.2)   # roll: 1.1 short when fast
    monkeypatch.setattr(planner, "plan_weeks", fake)
    monkeypatch.setattr(planner, "SPECULATE_FREE", False)
    squad = pd.DataFrame({"player_id": [1]})
    r = planner.roll_or_use(squad, squad, 0.0, 1, {}, 17)
    assert r["call"] == "use" and not r["close"]            # settled on the fast solves: roll can't reach 100
    assert r["roll"].total == 99.4 and r["roll"].precise and r["quoted"] == ["roll"] and r["resolved"] == []
    far = []                                                  # a plan more than 2 pts behind keeps its fast solve

    def fake_far(*args, week1=None, precise=True, **kw):
        far.append((week1, precise))
        return _plan(100.0, precise, 0.1, moves=[(1, 2)]) if week1 == "use" else _plan(95.0, precise, 1.2)
    monkeypatch.setattr(planner, "plan_weeks", fake_far)
    assert planner.roll_or_use(squad, squad, 0.0, 1, {}, 17)["roll"].total == 95.0 and ("roll", True) not in far


# ── A8-04: the team-free projections in FPL's short names when FPL is down ──────────────────────────────────────

def test_the_data_job_stores_fpls_short_names():
    df = pd.DataFrame({"player_id": [1, 2], "player_name": ["Bart Verbruggen", "Someone New"], "team_id": [5, 6],
                       "team_name": ["Brighton", "Unknown FC"]})
    boot = {"elements": [{"id": 1, "web_name": "Verbruggen"}], "teams": [{"id": 5, "short_name": "BHA"}]}
    out = precompute.add_short_names(df, boot)
    assert list(out["player_short"]) == ["Verbruggen", "Someone New"] and list(out["team_short"]) == ["BHA", "Unknown FC"]
    assert "web_name" not in out.columns           # transfer_maths._name would prefer it over the app's own names


def test_with_fpl_down_the_projections_show_short_names(offline_app, offline_data, tmp_path, monkeypatch):
    """Audit A8-04: FPL timing out showed 'Bart Verbruggen … David Raya Martín' (the short names came from the
    bootstrap that failed)."""
    import fpl_phase1_model as p1
    data = tmp_path / "data"
    shutil.copytree(offline_data, data)
    boot = json.loads(json.loads(__import__("gzip").decompress(
        (ROOT / "tests" / "fixtures" / "offline" / "fpl" / "bootstrap-static.json.gz").read_bytes()))["body"])
    f = data / "player_fixture_scores.csv"
    p = pd.read_csv(f)
    web = {e["id"]: e["web_name"] for e in boot["elements"]}
    p["player_short"] = p["player_id"].map(web)          # as the data job now writes it (add_short_names)
    p["team_short"] = p["team_id"].map({t["id"]: t["short_name"] for t in boot["teams"]})
    p.to_csv(f, index=False)
    monkeypatch.setenv("FPL_DATA_DIR", str(data))

    def down(url, timeout):
        raise requests.exceptions.Timeout("FPL down")
    monkeypatch.setattr(p1, "_http_get", down)
    monkeypatch.setattr(p1.time, "sleep", lambda s: None)      # FPL's retry pauses
    from test_pages_offline import _open, _raw
    at = _open(5558831, "Home")
    raw = _raw(at)
    text = raw + " " + " ".join(str(v) for d in at.dataframe for v in d.value.to_numpy().ravel())
    assert "Top projected players next GW" in raw, raw[:500]
    assert "Verbruggen" in text and "Bart Verbruggen" not in text
