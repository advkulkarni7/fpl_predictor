"""The Free Hit squad (chip_planner.free_hit_pick): the best XI, the best bench the money left buys,
Home's captain and vice-captain, scored with the armband and autosubs."""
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
    # the points count that captain twice
    assert pick.points == pytest.approx(float(xi["_p"].sum()) + float(pick.captain["_p"]), abs=0.01)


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
    # no step large enough: no squad rather than an XI with no bench
    monkeypatch.setattr(chip_planner, "FH_RESERVE_TRIES", 0)
    assert chip_planner.free_hit_pick(market(), GW, GW, 100.0).squad.empty


def test_a_given_xi_is_kept_when_scoring():
    """tm.expected_points with xi_ids scores that XI even when a bench player projects more (the Free
    Hit's XI is picked within less money than the whole squad has)."""
    pick = chip_planner.free_hit_pick(market(seed=4), GW, GW, 100.0)
    sq = pick.squad.copy()
    best_bench = sq.index[sq["player_id"] == pick.bench.iloc[0]["player_id"]][0]
    sq.loc[best_bench, "_p"] = 20.0                                    # better than any starter now
    kept = tm.expected_points(sq, "_p", xi_ids=pick.xi["player_id"])
    assert set(kept["starting_xi"]["player_id"]) == set(pick.xi["player_id"])
    assert set(tm.expected_points(sq, "_p")["starting_xi"]["player_id"]) != set(pick.xi["player_id"])


def test_no_squad_fits_gives_an_empty_pick():
    pick = chip_planner.free_hit_pick(_fixed_pool(), GW, GW, 30.0)
    assert pick.squad.empty and pick.captain is None and pick.points == 0.0


def test_the_budget_is_the_squads_selling_value_plus_bank():
    sq = market().head(15).assign(sell_price=5.0)
    assert chip_planner.free_hit_budget(sq, 1.5) == pytest.approx(15 * 5.0 + 1.5)


def _with_minutes(pool: pd.DataFrame, seed: int = 5) -> pd.DataFrame:
    """Each player's chance of starting (p_plays_full, which tm.start_chance falls back to)."""
    rng = np.random.default_rng(seed)
    return pool.assign(p_plays_full=rng.uniform(0.4, 1.0, len(pool)).round(2))


def test_the_free_hit_total_is_the_xi_plus_armband_plus_autosubs():
    pick = chip_planner.free_hit_pick(_with_minutes(market(seed=5)), GW, GW, 100.0)
    xi, bench, cap, vice = pick.xi, pick.bench, pick.captain, pick.vice
    play_c = float(tm.play_chance(pd.DataFrame([cap])).iloc[0])
    armband = float(cap["_p"]) + (1.0 - play_c) * float(vice["_p"])       # the vice doubles if the captain doesn't play
    auto = tm.autosub_points(xi, bench, "_p")
    assert play_c < 1.0 and auto > 0
    assert pick.armband == pytest.approx(armband, abs=1e-3)
    assert pick.autosub_points == pytest.approx(auto, abs=1e-3)
    assert pick.total == pytest.approx(float(xi["_p"].sum()) + armband + auto, abs=0.01)
    # the bench is in autosub order: no other order of the three outfield players adds more
    import itertools
    out, gk = bench.iloc[:3], bench.iloc[3:]
    for perm in itertools.permutations(range(3)):
        assert tm.autosub_points(xi, pd.concat([out.iloc[list(perm)], gk]), "_p") <= auto + 1e-9


def _row(pts: float, start: float, blank: bool = False) -> pd.Series:
    return pd.Series({"player_id": 1, "position": "Forward", "expected_pts": pts, "p_plays_full": start,
                      "is_blank_next_gw": blank})


def test_armband_points_follow_fpls_vice_captain_rule():
    # a captain sure to start: only his points once more
    assert tm.armband_points(_row(6.0, 1.0), _row(5.0, 1.0)) == pytest.approx(6.0)
    # a 50% starter plays 1 - 0.5 x 0.58 = 71% of the time; the other 29% the vice's points double
    assert tm.armband_points(_row(6.0, 0.5), _row(5.0, 1.0)) == pytest.approx(6.0 + 0.29 * 5.0)
    # a captain with no fixture: the vice's points
    assert tm.armband_points(_row(6.0, 1.0, blank=True), _row(5.0, 1.0)) == pytest.approx(5.0)
    assert tm.armband_points(_row(6.0, 0.5), None) == pytest.approx(6.0)
    assert tm.armband_points(None, _row(5.0, 1.0)) == 0.0


def test_the_free_hit_gain_compares_like_for_like():
    pool = _with_minutes(market(seed=9))
    own = chip_planner.free_hit_pick(pool, GW, GW, 80.0).squad.drop(columns="_p")   # a legal 15 of your own
    pick = chip_planner.free_hit_pick(pool, GW, GW, 100.0)
    mine = tm.expected_points(chip_planner.gw_view(own, GW, GW), "_p")
    assert mine["expected_total"] == pytest.approx(mine["xi_xpts"] + mine["armband_xpts"] + mine["autosub_xpts"], abs=0.01)
    fh = chip_planner.gw_chip_values(own, GW, GW, pick.total)["Free Hit"]
    gain = fh["gain"]
    assert gain == pytest.approx(round(max(0.0, pick.total - mine["expected_total"]), 1))
    assert fh["own"] == pytest.approx(mine["expected_total"])                  # Use Chips shows this one
    assert gain > 0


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
