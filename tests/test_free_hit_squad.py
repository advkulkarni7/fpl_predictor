"""The Free Hit squad (chip_planner.free_hit_pick): the best XI, the best bench the money left buys,
Home's captain and vice-captain; and its figure, main's: the best XI with its top scorer twice."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("highspy")

import chip_planner
import transfer_maths as tm

GW = 17
QUOTA = {"Goalkeeper": 2, "Defender": 5, "Midfielder": 5, "Forward": 3}
XI_LIMITS = {"Goalkeeper": (1, 1), "Defender": (3, 5), "Midfielder": (2, 5), "Forward": (1, 3)}


def market(seed: int = 7, clubs: int = 20) -> pd.DataFrame:
    """A league-sized pool: per club 2 GK, 6 DEF, 6 MID, 4 FWD with prices and points that rise
    together (with noise), plus a Cap EV (2 x points + 0.15 x the high-low gap)."""
    rng = np.random.default_rng(seed)
    rows, pid = [], 1
    for c in range(clubs):
        for pos, n, lo, hi in (("Goalkeeper", 2, 4.0, 6.0), ("Defender", 6, 3.9, 7.0),
                               ("Midfielder", 6, 4.5, 13.0), ("Forward", 4, 4.5, 15.0)):
            for _ in range(n):
                price = round(float(rng.uniform(lo, hi)), 1)
                pts = max(0.0, round(float((price - 3.5) * 0.6 + rng.normal(0, 0.8)), 2))
                gap = round(float(rng.uniform(2, 10)), 2)
                rows.append({"player_id": pid, "player_name": f"P{pid}", "position": pos, "team_name": f"Club{c}",
                             "price": price, "expected_pts": pts, "pts_low": max(0.0, pts - gap / 2),
                             "pts_high": pts + gap / 2})
                pid += 1
    df = pd.DataFrame(rows)
    df["captain_ev"] = (2 * df["expected_pts"] + 0.15 * (df["pts_high"] - df["pts_low"])).round(2)
    return df


def best_xi_value(pool: pd.DataFrame, budget: float, gw: int = GW) -> float:
    """Main's Free Hit figure: the best XI within the budget less the bench reserve, top scorer twice."""
    view = chip_planner.gw_view(pool.reset_index(drop=True), gw, gw)
    best = chip_planner.free_hit_xi(view[view["_p"] > chip_planner.FH_XI_MIN_PTS], "_p",
                                    budget=budget - chip_planner.FH_BENCH_RESERVE)
    return round(float(best["_p"].sum() + best["_p"].max()), 2)


def assert_legal(pick: chip_planner.FreeHitPick, budget: float) -> None:
    sq = pick.squad
    assert len(sq) == 15 and sq["player_id"].is_unique
    assert sq["position"].value_counts().to_dict() == QUOTA
    assert sq["team_name"].value_counts().max() <= tm.MAX_PER_CLUB
    assert float(sq["price"].sum()) <= budget + 1e-6
    assert pick.cost == pytest.approx(float(sq["price"].sum()), abs=0.05)
    assert len(pick.xi) == 11 and len(pick.bench) == 4
    for pos, (lo, hi) in XI_LIMITS.items():
        assert lo <= (pick.xi["position"] == pos).sum() <= hi
    assert set(pick.xi["player_id"]) | set(pick.bench["player_id"]) == set(sq["player_id"])
    assert pick.bench.iloc[-1]["position"] == "Goalkeeper"           # FPL's bench: goalkeeper last


@pytest.mark.parametrize("budget", [100.0, 85.0])
def test_the_free_hit_squad_is_legal(budget):
    pool = market()
    pick = chip_planner.free_hit_pick(pool, GW, GW, budget)
    assert_legal(pick, budget)
    # the XI leaves the bench reserve; the bench gets all the money left
    assert float(pick.xi["price"].sum()) <= budget - chip_planner.FH_BENCH_RESERVE + 1e-6


def test_captain_and_vice_follow_homes_rule():
    pool = market(seed=11)
    pick = chip_planner.free_hit_pick(pool, GW, GW, 100.0)
    xi = pick.xi
    # Home's rule (tm.pick_xi): the starter with the top Cap EV, and tm.vice_captain for the vice
    assert pick.captain["player_id"] == xi.loc[tm.captain_score(xi, "_p").idxmax(), "player_id"]
    assert pick.vice["player_id"] == tm.vice_captain(xi, pick.captain["player_id"], "_p")["player_id"]
    assert pick.vice["player_id"] != pick.captain["player_id"]
    # the figure is the best XI's with its top scorer twice (main's); the listed XI when no more money was left
    assert pick.points == pytest.approx(best_xi_value(pool, 100.0), abs=0.01)
    if pick.extra_reserve == 0:
        assert pick.points == pytest.approx(float(xi["_p"].sum()) + float(xi["_p"].max()), abs=0.01)


FIXED_BUDGET = 79.0   # goalkeepers 8.5 + defenders 22.5 + midfielders 25.0 = 56.0, so 23.0 for 3 forwards


def _fixed_pool() -> pd.DataFrame:
    """Every position but forward is settled (exactly the 2 GK, 5 DEF and 5 MID a squad needs); £23.0M
    buys three forwards: a £14.0M star (9 pts) with £5.0M (3 pts) and £4.0M (0.3 pts) ones, or two
    £9.5M forwards (7 pts each) with the £4.0M one."""
    rows = []

    def add(i, pos, club, price, pts):
        rows.append({"player_id": i, "player_name": f"P{i}", "position": pos, "team_name": club,
                     "price": price, "expected_pts": pts})
    add(1, "Goalkeeper", "A", 4.5, 4.0)
    add(2, "Goalkeeper", "B", 4.0, 1.0)
    for k in range(5):
        add(10 + k, "Defender", f"D{k}", 4.5, 4.0)
    for k in range(5):
        add(20 + k, "Midfielder", f"M{k}", 5.0, 4.5)
    add(30, "Forward", "F1", 14.0, 9.0)      # the star
    add(31, "Forward", "F2", 5.0, 3.0)
    add(32, "Forward", "F3", 9.5, 7.0)
    add(33, "Forward", "F4", 9.5, 7.0)
    add(34, "Forward", "F5", 4.0, 0.3)
    return pd.DataFrame(rows)


def test_the_xi_is_the_best_by_points_and_the_bench_the_best_the_money_left_buys():
    """The XI gets £79.0M less the £17.0M reserve: the two £9.5M forwards (GK 4 + 3 DEF 12 + 5 MID 22.5
    + 14 = 52.5) beat the star (51.5). That leaves £17.0M: the £4.0M goalkeeper, two £4.5M defenders and
    the £4.0M forward projected 0.3 (players under 0.5 can sit on the bench; the £5.0M one doesn't fit)."""
    pick = chip_planner.free_hit_pick(_fixed_pool(), GW, GW, FIXED_BUDGET)
    assert_legal(pick, FIXED_BUDGET)
    assert {32, 33} <= set(pick.xi["player_id"]) and 30 not in set(pick.squad["player_id"])
    assert set(pick.bench["player_id"]) == {2, 34} | (set(range(10, 15)) - set(pick.xi["player_id"]))
    assert pick.cost == pytest.approx(79.0) and (pick.bench["_p"] < 0.5).any()
    assert pick.points == pytest.approx(52.5 + 7.0, abs=0.01)          # a £9.5M forward captained


def test_a_bigger_reserve_when_no_bench_fits_what_the_xi_leaves(monkeypatch):
    """With no reserve the XI spends nearly everything and no legal bench fits: the XI leaves more,
    step by step, until one does (2025/26 GW5 of the replay needed one £0.5M step)."""
    monkeypatch.setattr(chip_planner, "FH_BENCH_RESERVE", 0.0)
    monkeypatch.setattr(chip_planner, "FH_RESERVE_STEP", 4.0)
    pick = chip_planner.free_hit_pick(market(), GW, GW, 100.0)
    assert_legal(pick, 100.0)
    assert pick.extra_reserve > 0
    # the figure stays the best XI's (main's), whatever XI the list ends up with
    view = chip_planner.gw_view(market(), GW, GW)
    best = chip_planner.free_hit_xi(view[view["_p"] > chip_planner.FH_XI_MIN_PTS], "_p", budget=100.0)
    assert pick.points == pytest.approx(round(float(best["_p"].sum() + best["_p"].max()), 2))
    # no step large enough: no squad rather than an XI with no bench
    monkeypatch.setattr(chip_planner, "FH_RESERVE_TRIES", 0)
    assert chip_planner.free_hit_pick(market(), GW, GW, 100.0).squad.empty


def test_the_figure_is_not_rounded():
    """The chip weeks compare Free Hit figures to a tenth: rounding the figure first (59.5008 -> 59.5) moved
    a replayed Free Hit week (2026/27 from GW10). It is main's exact sum, as main's planner has it."""
    pool = _fixed_pool()
    pool.loc[pool["player_id"] == 32, "expected_pts"] = 7.0004
    pick = chip_planner.free_hit_pick(pool, GW, GW, FIXED_BUDGET)
    view = chip_planner.gw_view(pool, GW, GW)
    best = chip_planner.free_hit_xi(view[view["_p"] > chip_planner.FH_XI_MIN_PTS], "_p",
                                    budget=FIXED_BUDGET - chip_planner.FH_BENCH_RESERVE)
    assert pick.points == float(best["_p"].sum()) + float(best["_p"].max())   # exactly
    assert pick.points != round(pick.points, 2)


def test_no_squad_fits_gives_an_empty_pick():
    pick = chip_planner.free_hit_pick(_fixed_pool(), GW, GW, 30.0)
    assert pick.squad.empty and pick.captain is None and pick.points == 0.0


def test_the_budget_is_the_squads_selling_value_plus_bank():
    sq = market().head(15).assign(sell_price=5.0)
    assert chip_planner.free_hit_budget(sq, 1.5) == pytest.approx(15 * 5.0 + 1.5)


def test_the_free_hit_figure_is_the_best_xi_against_yours_captain_twice():
    """Main's Free Hit figure, the one Home, My Squad and Use Chips show: the best XI the money buys with
    its top scorer twice, against your own best XI scored the same way (tm.lineup), never below 0."""
    pool = market(seed=9)
    own = chip_planner.free_hit_pick(pool, GW, GW, 80.0).squad.drop(columns="_p")   # a legal 15 of your own
    pick = chip_planner.free_hit_pick(pool, GW, GW, 100.0)
    fh = chip_planner.gw_chip_values(own, GW, GW, pick.points)["Free Hit"]
    _, mine = tm.lineup(own.assign(_p=own["expected_pts"]), "_p")
    assert fh["best"] == pytest.approx(pick.points) and fh["own"] == pytest.approx(mine)
    assert fh["gain"] == pytest.approx(round(max(0.0, pick.points - mine), 1)) and fh["gain"] > 0
    assert chip_planner.gw_chip_values(pick.squad.drop(columns="_p"), GW, GW, 0.0)["Free Hit"]["gain"] == 0.0


def test_a_later_gw_uses_that_gws_points_start_chance_and_blanks():
    pool = market(seed=3)
    pool["proj_gw17"], pool["proj_gw18"] = pool["expected_pts"], pool["expected_pts"] * 0.5
    pool["start_gw17"], pool["start_gw18"] = 0.9, 0.4
    pool["gw18_opponent"] = np.where(pool["team_name"] == "Club0", "BLANK", "Opp")
    view = chip_planner.gw_view(pool, 18, 17)
    assert view["_p"].tolist() == pytest.approx((pool["expected_pts"] * 0.5).tolist())
    assert tm.start_chance(view.assign(is_blank_next_gw=False)).iloc[0] == pytest.approx(0.4)
    assert view.loc[view["team_name"] == "Club0", "is_blank_next_gw"].all()
    assert not view.loc[view["team_name"] != "Club0", "is_blank_next_gw"].any()
