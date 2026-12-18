"""Transfer maths (QA part A): every transfer scored as the change in the best XI's points."""
import itertools

import numpy as np
import pandas as pd
import pytest

import transfer_maths as tm

POS_COUNTS = {"Goalkeeper": 2, "Defender": 5, "Midfielder": 5, "Forward": 3}


def make_players(start_id, pts_by_pos, price=5.0, club_prefix="C", weeks=None):
    """Rows with expected_pts and proj_gw1..5 (proj_gw1 = next GW = expected_pts)."""
    rows, pid = [], start_id
    for pos, pts_list in pts_by_pos.items():
        for p in pts_list:
            row = {"player_id": pid, "player_name": f"P{pid}", "position": pos,
                   "team_name": f"{club_prefix}{pid}", "price": price, "expected_pts": p}
            wk = (weeks or {}).get(pid, [p] * 5)
            for k, v in enumerate(wk, 1):
                row[f"proj_gw{k}"] = v
            rows.append(row)
            pid += 1
    return pd.DataFrame(rows)


def base_squad(weeks=None):
    return make_players(1, {
        "Goalkeeper": [4.0, 1.0],
        "Defender": [4.0, 3.5, 3.0, 1.0, 0.5],
        "Midfielder": [6.0, 5.0, 4.5, 4.0, 1.0],
        "Forward": [7.0, 5.0, 2.0],
    }, weeks=weeks)


def brute_xi(pos, pts):
    best = -1.0
    for xi in itertools.combinations(range(len(pts)), 11):
        c = {p: sum(pos[i] == p for i in xi) for p in tm.POS}
        if c["Goalkeeper"] != 1 or not 3 <= c["Defender"] <= 5 or not 2 <= c["Midfielder"] <= 5 \
                or not 1 <= c["Forward"] <= 3:
            continue
        s = sum(pts[i] for i in xi) + max(pts[i] for i in xi)
        best = max(best, s)
    return best


# ── A1: best-XI change, not "in minus out" ──────────────────────────────────

def test_xi_points_match_brute_force_on_random_squads():
    rng = np.random.default_rng(0)
    for _ in range(15):
        sq = base_squad()
        sq["expected_pts"] = rng.uniform(0, 8, len(sq)).round(2)
        got = tm.xi_points(sq, ["expected_pts"])[0]
        assert got == pytest.approx(brute_xi(sq["position"].tolist(), sq["expected_pts"].tolist()))


def test_bench_swap_that_still_does_not_start_gains_nothing():
    sq = base_squad()
    # A defender who beats the bench defender (0.5) but not the starters: in minus out says +1.5.
    pool = make_players(100, {"Defender": [2.0]})
    s = tm.single_moves(sq, pool, bank=1.0)
    row = s[(s["out_name"] == "P7") & (s["in_name"] == "P100")].iloc[0]
    assert row["gain_next"] == pytest.approx(0.0)


def test_selling_a_starter_for_a_better_player_counts_the_xi_change():
    sq = base_squad()
    pool = make_players(100, {"Midfielder": [5.5]})
    s = tm.single_moves(sq, pool, bank=1.0)
    # Sell the 4.0 midfielder (a starter in the 3-4-3) for a 5.5 one: XI +1.5.
    row = s[(s["out_name"] == "P11") & (s["in_name"] == "P100")].iloc[0]
    assert row["gain_next"] == pytest.approx(
        tm.xi_points(tm.apply_moves(sq, pool, [row]), ["expected_pts"])[0]
        - tm.xi_points(sq, ["expected_pts"])[0])
    assert row["gain_next"] == pytest.approx(1.5)


def test_new_captain_counts_double():
    sq = base_squad()
    pool = make_players(100, {"Forward": [10.0]})
    s = tm.single_moves(sq, pool, bank=1.0)
    row = s[(s["out_name"] == "P15") & (s["in_name"] == "P100")].iloc[0]
    # Best XI is 3-4-3, so the 2.0 forward starts. The 10.0 forward replaces him (+8) and takes the
    # captaincy from the 7.0 forward (+3): +11, where "in minus out" says +8.
    sq2 = tm.apply_moves(sq, pool, [row])
    expected = brute_xi(sq2["position"].tolist(), sq2["expected_pts"].tolist()) - \
        brute_xi(sq["position"].tolist(), sq["expected_pts"].tolist())
    assert row["gain_next"] == pytest.approx(expected)
    assert row["gain_next"] == pytest.approx(11.0)


def test_budget_uses_selling_price_and_club_limit():
    sq = base_squad()
    sq["sell_price"] = sq["price"]
    sq.loc[sq["player_name"] == "P12", "sell_price"] = 4.6     # a fallen price is taken in full
    pool = make_players(100, {"Midfielder": [8.0]}, price=5.5)
    assert tm.single_moves(sq, pool, bank=0.8).query("out_name == 'P12'").empty      # 5.5 > 4.6 + 0.8
    assert not tm.single_moves(sq, pool, bank=0.9).query("out_name == 'P12'").empty  # exactly fits
    # three players from one club already: a fourth from that club is not allowed
    sq.loc[sq["player_name"].isin(["P1", "P3", "P8"]), "team_name"] = "Arsenal"
    pool["team_name"] = "Arsenal"
    s = tm.single_moves(sq, pool, bank=5.0)
    assert set(s["out_name"]) == {"P8"}   # only selling an Arsenal player makes room


def test_five_week_gain_sums_weekly_xi_changes():
    weeks = {100: [5.5, 0.0, 0.0, 9.0, 5.5]}          # a blank in weeks 2-3
    sq = base_squad()
    pool = make_players(100, {"Midfielder": [5.5]}, weeks=weeks)
    cols = ["expected_pts", "proj_gw2", "proj_gw3", "proj_gw4", "proj_gw5"]
    s = tm.single_moves(sq, pool, bank=1.0, cols=cols)
    row = s[(s["out_name"] == "P11") & (s["in_name"] == "P100")].iloc[0]
    sq2 = tm.apply_moves(sq, pool, [row])
    want = sum(brute_xi(sq2["position"].tolist(), sq2[c].tolist()) - brute_xi(sq["position"].tolist(), sq[c].tolist())
               for c in cols)
    assert row["gain_5gw"] == pytest.approx(want)
    assert row["gain_5gw"] != pytest.approx(5 * row["gain_next"])


def test_point_columns_are_next_gw_then_four_more_weeks():
    sq = base_squad()
    assert tm.point_columns(sq) == ["expected_pts", "proj_gw2", "proj_gw3", "proj_gw4", "proj_gw5"]


# ── A2: Before vs After XI ──────────────────────────────────────────────────

def test_lineup_is_a_legal_xi_with_captain_and_matches_xi_points():
    sq = base_squad()
    xi, total = tm.lineup(sq, "expected_pts")
    assert len(xi) == 11
    counts = xi["position"].value_counts()
    assert counts["Goalkeeper"] == 1 and 3 <= counts["Defender"] <= 5
    assert xi["captain"].sum() == 1
    assert xi.loc[xi["captain"], "expected_pts"].iloc[0] == xi["expected_pts"].max()
    assert total == pytest.approx(tm.xi_points(sq, ["expected_pts"])[0])
    assert list(dict.fromkeys(xi["position"])) == [p for p in tm.POS if p in set(xi["position"])]


# ── A3: one best move, labelled 5-GW pick ───────────────────────────────────

def test_best_singles_returns_next_gw_and_5gw_picks():
    weeks = {100: [5.0] * 5, 101: [4.6, 9.0, 9.0, 9.0, 9.0]}
    sq = base_squad()
    pool = make_players(100, {"Midfielder": [5.0, 4.6]}, weeks=weeks)
    cols = ["expected_pts", "proj_gw2", "proj_gw3", "proj_gw4", "proj_gw5"]
    s = tm.single_moves(sq, pool, bank=1.0, cols=cols)
    nxt, five = tm.best_singles(s)
    assert nxt["in_name"] == "P100"        # best next GW
    assert five["in_name"] == "P101"       # better over five weeks: a different pick
    assert nxt == s[s["fits_alone"]].iloc[0].to_dict()


def test_recommendation_thresholds():
    assert tm.recommendation(2.0, 1)[0] == "USE NOW"
    assert tm.recommendation(1.0, 1)[0] == "BORDERLINE"
    assert tm.recommendation(0.4, 1)[0] == "ROLL"
    assert tm.recommendation(3.0, 0)[0] == "NO FREE TRANSFERS"
    assert tm.recommendation(0.1, 5)[0] == "USE NOW"


# ── A4: hits ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("ft,hit", [(0, 8), (1, 4), (2, 0), (3, 0)])
def test_pair_moves_charge_four_per_move_beyond_free_transfers(ft, hit):
    sq = base_squad()
    pool = make_players(100, {"Midfielder": [5.5], "Forward": [6.0]})
    p = tm.pair_moves(sq, pool, bank=2.0, free_transfers=ft)
    assert not p.empty
    assert (p["hit"] == hit).all()
    assert np.allclose(p["net_next"], p["gain_next"] - hit)
    assert np.allclose(p["net_5gw"], p["gain_5gw"] - hit)


def test_pair_gain_is_the_joint_xi_change():
    sq = base_squad()
    pool = make_players(100, {"Midfielder": [5.5], "Forward": [6.0]})
    p = tm.pair_moves(sq, pool, bank=2.0, free_transfers=1)
    top = p.iloc[0]
    sq2 = tm.apply_moves(sq, pool, top["transfers"])
    assert top["gain_next"] == pytest.approx(
        brute_xi(sq2["position"].tolist(), sq2["expected_pts"].tolist())
        - brute_xi(sq["position"].tolist(), sq["expected_pts"].tolist()))


def test_pair_found_when_a_downgrade_pays_for_an_upgrade():
    sq = base_squad()
    pool = pd.concat([make_players(100, {"Forward": [9.0]}, price=7.0),      # needs £2.0M more
                      make_players(200, {"Defender": [0.4]}, price=3.0)])    # frees £2.0M
    assert tm.single_moves(sq, pool, bank=0.0).query("in_name == 'P100'").empty
    p = tm.pair_moves(sq, pool, bank=0.0, free_transfers=2)
    assert p["moves"].str.contains("P100").any() and p["moves"].str.contains("P200").any()
    assert (p["cost"] <= 0.0 + 1e-9).all()


def test_hit_options_real_5gw_gain_and_beat_the_free_option():
    weeks = {100: [5.0, 9.0, 9.0, 9.0, 9.0]}
    sq = base_squad()
    pool = make_players(100, {"Midfielder": [5.0]}, weeks=weeks)
    cols = ["expected_pts", "proj_gw2", "proj_gw3", "proj_gw4", "proj_gw5"]
    s = tm.single_moves(sq, pool, bank=1.0, cols=cols)
    h = tm.hit_options(s, pd.DataFrame(), free_transfers=0)
    opt = h["options"].iloc[0]
    assert opt["hit"] == 4
    assert opt["gain_5gw"] != pytest.approx(opt["gain_next"])   # not a copy of next GW
    assert opt["net_next"] == pytest.approx(opt["gain_next"] - 4)
    assert opt["net_5gw"] > 0 > opt["net_next"]                # pays off only over 5 GWs: still listed
    assert tm.hit_options(s, pd.DataFrame(), free_transfers=2)["options"].empty


def test_hit_options_with_one_free_transfer_compare_against_best_single():
    sq = base_squad()
    pool = make_players(100, {"Midfielder": [5.5], "Forward": [6.0]})
    s = tm.single_moves(sq, pool, bank=2.0)
    p = tm.pair_moves(sq, pool, bank=2.0, free_transfers=1)
    h = tm.hit_options(s, p, free_transfers=1)
    assert h["free_next"] == pytest.approx(tm.best_singles(s)[0]["gain_next"])
    for r in h["options"].itertuples():
        assert r.hit == 4 and (r.net_next > h["free_next"] or r.net_5gw > h["free_5gw"])


# ── A5: multi-GW plans ──────────────────────────────────────────────────────

def test_horizon_plans_drop_same_moves_in_another_order():
    sq = base_squad()
    pool = make_players(100, {"Midfielder": [5.5, 5.4], "Forward": [6.0, 5.9]})
    plans = tm.horizon_plans(sq, pool, bank=3.0, n_first=8, top_n=10)
    keys = [frozenset([(p["w1"]["out_id"], p["w1"]["in_id"])] +
                      ([(p["w2"]["out_id"], p["w2"]["in_id"])] if p["w2"] else [])) for p in plans]
    assert len(keys) == len(set(keys))
    assert all(p["total_5gw"] >= q["total_5gw"] for p, q in zip(plans, plans[1:]))



# ── Season Tracker: range of the XI's total ─────────────────────────────────

def test_xi_total_range_is_a_distribution_of_the_total():
    xi = pd.DataFrame({"expected_pts": [4.0] * 11, "pts_low": [1.0] * 11, "pts_high": [9.0] * 11,
                       "captain": [True] + [False] * 10})
    lo, hi = tm.xi_total_range(xi)
    total = 4.0 * 12
    assert lo < total < hi
    assert hi - lo < (9.0 * 12) - (1.0 * 12)        # far narrower than adding lows and highs
    # skew: the spread above is wider than below, so the total's high sits further from the centre
    assert hi - total > total - lo
    # one symmetric player with no widening recovers his own 10th / 90th percentile
    one = pd.DataFrame({"expected_pts": [4.0], "pts_low": [2.0], "pts_high": [6.0], "captain": [False]})
    l1, h1 = tm.xi_total_range(one, sims=200000, spread=1.0)
    assert l1 == pytest.approx(2.0, abs=0.05) and h1 == pytest.approx(6.0, abs=0.05)


def test_xi_total_range_is_centred_on_the_expected_total():
    """Skewed players (wider above than below): the simulated total still averages the expected total."""
    xi = pd.DataFrame({"expected_pts": [3.0, 4.0, 6.0] + [2.5] * 8, "pts_low": [1.0, 1.0, 2.0] + [1.0] * 8,
                       "pts_high": [9.0, 10.0, 14.0] + [7.0] * 8, "captain": [False, False, True] + [False] * 8})
    expected = float((xi.expected_pts * np.where(xi.captain, 2, 1)).sum())
    total = tm.xi_total_draws(xi)
    assert total.mean() == pytest.approx(expected, abs=1e-6)    # centred exactly
    assert float(np.median(total)) < expected                   # right-skewed total: median below the mean


# ── My Squad's "Best Replacements" = the Planner's focus list (audit item 6) ──

def test_replacements_for_uses_xi_gain_and_bank():
    sq = base_squad()
    # bench defender P7 (0.5): a 2.0 defender would still sit on the bench (in minus out = +1.5);
    # a 4.5 defender would start; a 6.0 defender costs more than the bank allows
    pool = pd.concat([make_players(100, {"Defender": [2.0]}),
                      make_players(101, {"Defender": [4.5]}),
                      make_players(102, {"Defender": [6.0]}, price=9.0)])
    s = tm.single_moves(sq, pool, bank=1.0)
    reps = tm.replacements_for(s, 7, n=5)
    assert list(reps["in_name"]) == ["P101", "P100"], "best XI gain first, the unaffordable one left out"
    assert reps.iloc[1]["gain_next"] == pytest.approx(0.0), "a swap that stays on the bench gains nothing"
    # the 4.5 defender starts: the gain is the re-picked XI's change (here a 4-4-2 that drops the
    # 2.0 forward), not 4.5 minus the benched 0.5
    best = reps.iloc[0]
    assert best["gain_next"] == pytest.approx(
        tm.xi_points(tm.apply_moves(sq, pool, [best]), ["expected_pts"])[0] - tm.xi_points(sq, ["expected_pts"])[0])
    assert best["gain_next"] != pytest.approx(4.5 - 0.5)
    assert tm.replacements_for(pd.DataFrame(), 7).empty


# ── Transfer advice: chip weeks and the DGW roll (audit item 7) ───────────────

def test_a_planned_free_hit_week_is_not_use_now():
    rec, why = tm.recommendation(3.0, 2, chip_this_week="Free Hit")
    assert rec == "FREE HIT WEEK" and "carry over" in why[0]
    assert tm.recommendation(3.0, 2, chip_this_week="Wildcard")[0] == "WILDCARD WEEK"
    # Bench Boost and Triple Captain weeks are normal transfer weeks
    assert tm.recommendation(3.0, 2, chip_this_week="Bench Boost")[0] == "USE NOW"


def test_a_strong_gain_or_a_blank_beats_rolling_for_a_double():
    assert tm.recommendation(6.0, 1, dgw_next_week_gw=18)[0] == "USE NOW"
    assert tm.recommendation(0.3, 1, dgw_next_week_gw=18, squad_has_blank=True)[0] == "USE NOW"
    assert tm.recommendation(1.0, 1, dgw_next_week_gw=18)[0] == "ROLL"


# ── Budget rules (moved from test_rules.py, which tested phase 3's unused checker) ──

def test_a_swap_that_exactly_fits_the_bank_in_floats_is_allowed():
    sq = base_squad()
    sq.loc[sq["player_name"] == "P11", "price"] = 8.0
    pool = make_players(100, {"Midfielder": [6.0]}, price=8.3)
    def swap(bank):
        s = tm.single_moves(sq, pool, bank=bank)
        return s[(s["out_name"] == "P11") & (s["in_name"] == "P100")] if not s.empty else s
    fits = swap(0.3)                                  # 8.3 - 8.0 is 0.30000000000000071 in floats
    assert len(fits) == 1 and fits["fits_alone"].all()
    assert swap(0.2).empty                            # over budget by 0.1


def test_swaps_keep_the_position():
    pool = make_players(100, {"Forward": [9.0]})
    s = tm.single_moves(base_squad(), pool, bank=5.0)
    assert set(s.loc[s["in_name"] == "P100", "position"]) == {"Forward"}
    out_pos = base_squad().set_index("player_name")["position"]
    assert (s["out_name"].map(out_pos) == s["position"]).all()


@pytest.mark.parametrize("ft,cost", [(0, 8), (1, 4), (2, 0), (5, 0)])
def test_two_move_hit_cost_depends_on_free_transfers(ft, cost):
    assert tm.hit_cost(2, ft) == cost


# ── My Squad and Season Tracker: one XI total and range (Phase 3 item 3) ──────

def test_xi_total_and_range_is_lineup_total_with_simulated_range():
    sq = base_squad().assign(pts_low=lambda d: d["expected_pts"] * 0.3, pts_high=lambda d: d["expected_pts"] * 2.2)
    total, lo, hi = tm.xi_total_and_range(sq)
    xi, lineup_total = tm.lineup(sq, "expected_pts")
    assert total == lineup_total                               # captain counted twice
    assert (lo, hi) == pytest.approx((max(0.0, tm.xi_total_range(xi)[0]), tm.xi_total_range(xi)[1]))
    assert lo < total < hi
    assert tm.xi_total_and_range(base_squad())[1:] == (None, None)   # no low/high columns: no range


def test_missing_low_high_is_filled_from_the_players_own_points():
    xi, _ = tm.lineup(base_squad().assign(pts_low=1.0, pts_high=9.0), "expected_pts")
    xi = xi.set_index(xi.index + 100)                      # non-contiguous labels, as lineup can give
    xi.loc[xi.index[3], ["pts_low", "pts_high"]] = float("nan")
    draws = tm.xi_total_draws(xi, sims=4000)
    assert np.isfinite(draws).all()
    assert draws.mean() == pytest.approx(float((xi["expected_pts"] * np.where(xi["captain"], 2, 1)).sum()), abs=0.3)


# ── DGW labels: a double NEXT GW only (audit #15) ─────────────────────────────

def test_dgw_next_is_the_next_gw_only():
    assert tm.dgw_next({"n_fixtures": 2, "double_gws": 1})
    assert not tm.dgw_next({"n_fixtures": 1, "double_gws": 2}), "a double later in the window isn't next GW"
    assert not tm.dgw_next({"n_fixtures": 0, "is_double": False})
    assert tm.dgw_next({"is_double": True}) and not tm.dgw_next({"double_gws": 3})
    assert tm.dgw_next(pd.Series({"n_fixtures": float("nan"), "is_double": True}))


def test_swap_rows_carry_the_next_gw_double_flag():
    pool = make_players(100, {"Midfielder": [9.0]}).assign(is_double=True, n_fixtures=2, double_gws=1)
    s = tm.single_moves(base_squad(), pool, bank=1.0)
    assert s["is_double"].all() and (s["n_fixtures"] == 2).all()
