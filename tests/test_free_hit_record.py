"""Item 7: how a Free Hit did afterwards. FPL's scoring of a finished GW (tm.actual_points), the prices
at a deadline (chip_planner.prices_at), the season's name (fpl_season), and the look back on a Free
Hit GW (chip_planner.free_hit_review)."""
from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("highspy")

import chip_planner
import fpl_season
import tracking
import transfer_maths as tm
from test_free_hit_squad import FIXED_BUDGET, _fixed_pool

GW = 20


def _lineup(ids_pos: list[tuple[int, str]]) -> pd.DataFrame:
    return pd.DataFrame([{"player_id": i, "position": p} for i, p in ids_pos])


XI = _lineup([(1, "Goalkeeper")] + [(10 + k, "Defender") for k in range(3)] + [(20 + k, "Midfielder") for k in range(5)]
             + [(30, "Forward"), (31, "Forward")])
BENCH = _lineup([(40, "Defender"), (41, "Midfielder"), (42, "Forward"), (2, "Goalkeeper")])


def _live(points: dict | None = None, absent: set | None = None) -> dict:
    ids = [1, 2, 10, 11, 12, 20, 21, 22, 23, 24, 30, 31, 40, 41, 42]
    return {i: {"points": (points or {}).get(i, 2), "minutes": 0 if i in (absent or set()) else 90} for i in ids}


def test_actual_points_count_the_xi_and_the_captain_once_more():
    r = tm.actual_points(XI, BENCH, 30, 31, _live({30: 10}))
    assert r == {"points": 10 * 2 + 10 + 10, "autosubs": 0, "captain_played": True}   # 10 others at 2, 30 twice


def test_the_vice_captain_doubles_when_the_captain_plays_no_minutes():
    r = tm.actual_points(XI, BENCH, 30, 31, _live({31: 6}, absent={30}))
    # 30 is out (0 pts): the first bench player who played comes on (40, 2 pts), the vice's 6 count twice
    assert r == {"points": 1 * 2 + 3 * 2 + 5 * 2 + 6 + 2 + 6, "autosubs": 1, "captain_played": False}


def test_autosubs_keep_a_legal_formation_and_the_goalkeeper_for_the_goalkeeper():
    # a defender out with 3 at the back: only the bench defender may come on, even behind others
    bench = _lineup([(41, "Midfielder"), (40, "Defender"), (42, "Forward"), (2, "Goalkeeper")])
    r = tm.actual_points(XI, bench, 30, 31, _live({40: 5}, absent={10}))
    assert r["autosubs"] == 1 and r["points"] == 2 * 9 + 2 + 5 + 2           # 40's 5 in, the captain's 2 again
    r = tm.actual_points(XI, bench, 30, 31, _live({2: 7}, absent={1}))
    assert r["autosubs"] == 1 and r["points"] == 2 * 10 + 7 + 2
    # neither captain nor vice plays: no one's points count twice
    r = tm.actual_points(XI, bench, 30, 31, _live(absent={30, 31, 41, 42, 40}))
    assert r == {"points": 2 * 9, "autosubs": 0, "captain_played": False}


def test_prices_at_a_time_come_from_the_last_cost_logged_before_it():
    history = pd.DataFrame({"run": [2612180900, 2612180900, 2612200130, 2612200130], "player_id": [1, 2, 1, 2],
                            "cost": [50, 60, 51, None], "pct": [0, 0, None, 12]})
    assert chip_planner.prices_at(history, pd.Timestamp("2026-12-19T12:00Z")) == {1: 5.0, 2: 6.0}
    assert chip_planner.prices_at(history, pd.Timestamp("2026-12-20T01:30Z")) == {1: 5.1, 2: 6.0}   # at the run itself
    assert chip_planner.prices_at(history, pd.Timestamp("2026-12-17T12:00Z")) == {}                 # before the history
    assert chip_planner.prices_at(history, "2026-12-19T12:00:00+00:00") == {1: 5.0, 2: 6.0}       # a snapshot's text time
    assert chip_planner.prices_at(None, pd.Timestamp("2026-12-19T12:00Z")) == {}


def test_the_seasons_name_comes_from_its_first_deadline():
    events = [{"id": 1, "deadline_time": "2026-08-14T17:30:00Z"}]
    assert fpl_season.season_of(events) == "2026-27"
    assert tracking.season_of({"events": events}) == "2026-27"                 # one version for both


def test_a_finished_free_hit_gw_with_known_actual_points():
    """_fixed_pool at the deadline: the suggested squad is the two £9.5M forwards' XI (32 captain, the
    wider range; 33 vice) with a bench of 2, two defenders and 34. Your own squad (the 15 below) starts
    GK 1, four defenders, five midfielders and the star 30 (captain). Actual points: GK 6, defenders 2,
    midfielders 3, 32 out (0 minutes), 33 scores 8, 30 scores 5, 34 and the other defenders 2."""
    snap = _fixed_pool().assign(pts_low=0.0, pts_high=lambda d: d["expected_pts"] * 2, chance_of_playing=100)
    snap.loc[snap["player_id"] == 32, "pts_high"] = 20.0                         # 32 the Cap EV pick
    prices = dict(zip(snap["player_id"], snap["price"]))
    snap = snap.drop(columns="price")
    pts = {1: 6, 2: 1, 30: 5, 31: 1, 32: 0, 33: 8, 34: 2}
    pts.update({10 + k: 2 for k in range(5)})
    pts.update({20 + k: 3 for k in range(5)})
    live = {i: {"points": p, "minutes": 0 if i == 32 else 90} for i, p in pts.items()}
    own = {1, 2, 30, 31, 34} | set(range(10, 15)) | set(range(20, 25))
    r = chip_planner.free_hit_review(snap, prices, FIXED_BUDGET, GW, own, live)
    # suggested: GK 6 + 3 DEF 6 + 5 MID 15 + 33's 8 + a bench sub for 32 (2) + the vice 33 again (8)
    assert r["suggested"] == pytest.approx(6 + 6 + 15 + 8 + 2 + 8)
    # yours: GK 6 + 4 DEF 8 + 5 MID 15 + 30's 5, twice as captain
    assert r["own"] == pytest.approx(6 + 8 + 15 + 5 + 5)
    pool = snap.assign(price=snap["player_id"].map(prices),
                       captain_ev=lambda d: (2 * d["expected_pts"] + 0.15 * (d["pts_high"] - d["pts_low"])).round(2))
    pick = chip_planner.free_hit_pick(pool, GW, GW, FIXED_BUDGET)
    mine = tm.expected_points(chip_planner.gw_view(pool[pool["player_id"].isin(own)], GW, GW), "_p")
    assert pick.captain["player_id"] == 32 and pick.vice["player_id"] == 33
    assert r["suggested_projected"] == pytest.approx(round(pick.total, 1))
    assert r["own_projected"] == pytest.approx(round(mine["expected_total"], 1))
    assert r["predicted_gain"] == pytest.approx(round(pick.total - mine["expected_total"], 1))
    assert r["gw"] == GW


def test_the_record_table_has_each_free_hit_an_average_and_the_baseline():
    import ui_html
    rows = [{"gw": 3, "yours": 69, "review": None},
            {"gw": 17, "yours": 70, "review": {"suggested": 72.0, "own": 61.0, "predicted_gain": 6.8}},
            {"gw": 33, "yours": 58, "review": {"suggested": 60.0, "own": 59.0, "predicted_gain": -0.04}}]
    out = ui_html.free_hit_record_html(rows, 64.21)
    assert "\n" not in out and out.count("<tr>") == 1 + 3 + 1 + 1        # head, 3 GWs, average, backtest
    assert "GW17" in out and ">72<" in out and ">+6.8<" in out and ">+0.0<" in out and "-0.0" not in out
    assert ">65.7<" in out and ">66<" in out and ">60<" in out and ">+3.4<" in out   # averages (3 scores, 2 reviews)
    assert ">64.2<" in out                                                      # the backtest's baseline
    assert ui_html.free_hit_record_html(rows[:1], 64.21).count("<tr>") == 3     # no average for one


def test_no_review_without_prices_for_that_deadline():
    snap = _fixed_pool().drop(columns="price")
    assert chip_planner.free_hit_review(snap, {}, FIXED_BUDGET, GW, set(), {}) is None


@pytest.mark.smoke
def test_season_tracker_has_the_free_hit_record():
    from streamlit.testing.v1 import AppTest

    from conftest import ROOT, TEAM_ID
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    at.session_state["nav_page_radio"] = "Season Tracker"
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    text = " ".join(str(m.value) for m in at.markdown) + " ".join(str(i.value) for i in at.info)
    assert "Free Hit record" in text
    assert ("Your first Free Hit score appears here" in text) or ("Your Free Hit" in text)
