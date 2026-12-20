"""Use Chips page back-end: every squad shown is legal; play-or-hold rows; bench upgrades."""
import pandas as pd
import pytest

pytest.importorskip("highspy")

import chip_planner
import planner
import transfer_maths as tm
from test_planner import NEXT, players, squad

XI_LIMITS = {"Goalkeeper": (1, 1), "Defender": (3, 5), "Midfielder": (2, 5), "Forward": (1, 3)}


def market():
    """A pool with stars clustered in two clubs, so the club limit and the budget both bind."""
    pool = players(100, {"Goalkeeper": [6.0, 5.0, 2.0], "Defender": [7.0, 6.5, 6.0, 5.5, 2.0, 1.5],
                         "Midfielder": [9.0, 8.0, 7.5, 7.0, 2.5, 2.0], "Forward": [10.0, 8.5, 3.0, 2.5]},
                   6, price=6.0)
    stars = pool["expected_pts"] >= 6.5                   # 8 players: four in each of two clubs
    pool.loc[stars, "team_name"] = ["Big", "Big2"] * 4
    pool.loc[pool["expected_pts"] >= 8.0, "price"] = 11.0
    return pool


def test_free_hit_squad_is_legal():
    sq = squad(6)
    pool = market()
    budget = chip_planner.free_hit_budget(sq, 1.0)
    pick = chip_planner.free_hit_pick(pd.concat([sq, pool], ignore_index=True), NEXT, NEXT, budget)
    xi = pick.xi
    assert len(pick.squad) == 15 and pick.squad["player_id"].is_unique
    assert len(xi) == 11 and xi["player_id"].is_unique
    for pos, (lo, hi) in XI_LIMITS.items():
        assert lo <= (xi["position"] == pos).sum() <= hi
    assert pick.squad["team_name"].value_counts().max() <= tm.MAX_PER_CLUB
    assert pick.squad["price"].sum() <= budget + 1e-6
    from test_free_hit_squad import best_xi_value
    assert pick.points == pytest.approx(best_xi_value(pd.concat([sq, pool], ignore_index=True), budget, NEXT))


def test_wildcard_squad_is_legal():
    sq = squad(6)
    pool = market()
    p = planner.plan_weeks(sq, pool, 2.0, 1, {"Wildcard": 38}, NEXT, week1="wildcard",
                           chip_weeks={"Wildcard": NEXT})
    assert p.first.chip == "Wildcard"
    allp = pd.concat([sq, pool]).set_index("player_id")
    new = allp.loc[p.first.squad]
    assert len(new) == 15
    assert new["position"].value_counts().to_dict() == planner.SQUAD_QUOTA
    assert new["team_name"].value_counts().max() <= tm.MAX_PER_CLUB
    kept = [i for i in p.first.squad if i in set(sq["player_id"])]
    sold = [i for i in sq["player_id"] if i not in set(p.first.squad)]
    spent = new.loc[[i for i in p.first.squad if i not in kept], "price"].sum()
    assert spent <= 2.0 + allp.loc[sold, "sell_price"].sum() + 1e-6


def test_chip_calls_rows():
    have = {"Wildcard": 38, "Bench Boost": 19, "Triple Captain": 19, "Free Hit": 19}
    wk = lambda gw, chip=None: planner.Week(gw, chip, [], 1, 0, 50.0, [], 1, [])
    use = planner.Plan([wk(NEXT, "Triple Captain"), wk(NEXT + 1, "Bench Boost")], 100.0, 101.0, 1)
    roll = planner.Plan([wk(NEXT), wk(NEXT + 1)], 98.0, 99.0, 1)
    wc = planner.Plan([wk(NEXT, "Wildcard"), wk(NEXT + 1)], 97.0, 98.0, 1)
    result = {"use": use, "roll": roll, "wildcard": wc, "no_wc": use, "call": "use", "close": False}
    chip_plan = {"plan": [{"chip": "Triple Captain", "gw": NEXT, "gain": 7.0},
                          {"chip": "Bench Boost", "gw": NEXT + 1, "gain": 10.0},
                          {"chip": "Free Hit", "gw": None, "hold_value": 8.7, "expires_gw": 19}]}
    rows = {r["chip"]: r for r in planner.chip_calls(result, chip_plan, have)}
    # the schedule's figure, which chip_plan_after restates with the plan's squad (test_chip_figures.py)
    assert rows["Triple Captain"]["call"] == f"Play GW{NEXT}" and rows["Triple Captain"]["reason"] == "+7.0 pts"
    assert rows["Bench Boost"]["reason"] == "+10.0 pts"
    assert rows["Free Hit"]["call"] == "Hold" and "+8.7" in rows["Free Hit"]["reason"]
    assert rows["Wildcard"]["call"] == "Hold" and "97.0" in rows["Wildcard"]["reason"] and "100.0" in rows["Wildcard"]["reason"]
    assert [r["chip"] for r in planner.chip_calls(result, chip_plan, {"Bench Boost": 19})] == ["Bench Boost"]


def test_bench_upgrades_pick_the_best_affordable_legal_move():
    sq = squad(1)                                     # bench: GK2 (id 2), DEF 7, MID 12, FWD 15 at 1 pt
    pool = players(100, {"Midfielder": [4.0, 9.0], "Forward": [3.0]}, 1, price=5.0)
    pool.loc[pool["player_id"] == 101, "price"] = 50.0          # the best one is unaffordable
    ups = planner.bench_upgrades(sq, pool, 0.5, "expected_pts")
    assert [(u["out_id"], u["in_id"]) for u in ups] == [(12, 100), (15, 102)]
    assert ups[0]["gain"] == pytest.approx(3.0) and ups[0]["cost"] == 0.0
