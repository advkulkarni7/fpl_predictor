"""FPL rule tests: chips per half, the free-transfer estimate and budget maths.

No network: everything here runs on hand-built inputs.
"""
import pandas as pd
import pytest

from fpl_phase1_model import estimate_free_transfers
from fpl_phase2_fixtures import compute_chip_availability
from fpl_phase3_constraints import (
    MAX_PER_CLUB,
    check_transfer_validity,
    double_move_hit_cost,
)
from chip_planner import _best_xi, plan_chips

# bootstrap-static "chips" as served for 2026/27 (checked 2026-12-17)
BOOTSTRAP_CHIPS = [
    {"name": "wildcard", "start_event": 2, "stop_event": 19},
    {"name": "wildcard", "start_event": 20, "stop_event": 38},
    {"name": "freehit", "start_event": 2, "stop_event": 19},
    {"name": "bboost", "start_event": 1, "stop_event": 19},
    {"name": "3xc", "start_event": 1, "stop_event": 19},
    {"name": "freehit", "start_event": 20, "stop_event": 38},
    {"name": "bboost", "start_event": 20, "stop_event": 38},
    {"name": "3xc", "start_event": 20, "stop_event": 38},
]
FIRST_HALF_REST = ["Free Hit", "Bench Boost", "Triple Captain"]


# ── Chips per half ────────────────────────────────────────────────────────────

def chips(played, current_gw, boot=BOOTSTRAP_CHIPS):
    return compute_chip_availability(played, boot, current_gw)


def test_wildcard_used_in_first_half_leaves_other_three_until_gw19():
    s = chips([{"name": "wildcard", "event": 6}], current_gw=15)
    assert s["available_chips"] == FIRST_HALF_REST
    assert s["chip_target_gw"] == 16
    assert set(s["chip_expiry"].values()) == {19}
    assert s["chips_used"] == {"wildcard": [6]}


def test_all_four_chips_return_for_second_half():
    s = chips([{"name": "wildcard", "event": 6}, {"name": "3xc", "event": 12}], current_gw=19)
    assert s["chip_target_gw"] == 20
    assert s["available_chips"] == ["Wildcard (second half)"] + FIRST_HALF_REST
    assert set(s["chip_expiry"].values()) == {38}


def test_first_half_chip_does_not_block_second_half():
    s = chips([{"name": "freehit", "event": 3}], current_gw=24)
    assert "Free Hit" in s["available_chips"]


def test_second_half_chip_blocks_rest_of_second_half():
    s = chips([{"name": "freehit", "event": 21}], current_gw=24)
    assert "Free Hit" not in s["available_chips"]
    assert "Bench Boost" in s["available_chips"]


def test_wildcard_and_free_hit_not_playable_in_gw1():
    s = chips([], current_gw=0)  # pre-season: next deadline is GW1
    assert s["available_chips"] == ["Bench Boost", "Triple Captain"]


def test_fallback_windows_split_at_gw19_when_bootstrap_has_no_chips():
    played = [{"name": "bboost", "event": 19}]
    assert "Bench Boost" not in chips(played, 17, boot=None)["available_chips"]
    assert "Bench Boost" in chips(played, 19, boot=None)["available_chips"]


def test_unplayed_chip_entries_with_event_zero_are_ignored():
    s = chips([{"name": "bboost", "event": 0}, {"name": "3xc", "event": None}], current_gw=5)
    assert s["chips_used"] == {}
    assert "Bench Boost" in s["available_chips"] and "Triple Captain" in s["available_chips"]


def test_target_gw_is_capped_at_38():
    s = chips([], current_gw=38)
    assert s["chip_target_gw"] == 38


# ── Free-transfer estimate ────────────────────────────────────────────────────

def history(transfers_by_gw, chips_played=(), start_gw=1):
    return {
        "current": [
            {"event": start_gw + i, "event_transfers": t, "event_transfers_cost": 0}
            for i, t in enumerate(transfers_by_gw)
        ],
        "chips": [{"name": n, "event": e} for n, e in chips_played],
    }


def test_ft_estimate_matches_team_5558831_after_gw15():
    # entry/5558831/history/ as of 2026-12-17: wildcard GW6, no hits.
    # The FPL app shows 1 free transfer for GW16 (with 0 made).
    h = history([0, 1, 0, 2, 1, 0, 0, 1, 1, 2, 1, 1, 1, 1, 1], chips_played=[("wildcard", 6)])
    assert estimate_free_transfers(h) == 1


def test_ft_bank_caps_at_five():
    assert estimate_free_transfers(history([0] * 12)) == 5


def test_hit_resets_bank_then_adds_one():
    # 1 FT for GW2, 3 transfers made (two hits): bank 0, then +1 for GW3.
    assert estimate_free_transfers(history([0, 3])) == 1


def test_wildcard_week_keeps_banked_transfers_without_adding_one():
    # GW2-3 roll to 3 FT; the GW4 wildcard keeps those 3 but adds nothing.
    assert estimate_free_transfers(history([0, 0, 0, 7], chips_played=[("wildcard", 4)])) == 3


def test_free_hit_week_keeps_banked_transfers_without_adding_one():
    assert estimate_free_transfers(history([0, 0, 9], chips_played=[("freehit", 3)])) == 2


def test_week_after_wildcard_adds_one_again():
    assert estimate_free_transfers(history([0, 0, 0, 7, 0], chips_played=[("wildcard", 4)])) == 4


def test_late_joiner_starts_with_one_ft():
    assert estimate_free_transfers(history([0], start_gw=10)) == 1


def test_no_history_defaults_to_one():
    assert estimate_free_transfers({}) == 1


# ── Budget maths ──────────────────────────────────────────────────────────────

def player(pid, pos="Midfielder", club="A", price=8.0, name=None):
    return pd.Series({"player_id": pid, "player_name": name or f"P{pid}",
                      "position": pos, "team_name": club, "price": price})


def squad(*players):
    return pd.DataFrame([p.to_dict() for p in players])


def test_transfer_that_exactly_fits_the_bank_is_allowed():
    out_p = player(1, price=8.0)
    in_p = player(99, price=8.3, club="Z")
    v = check_transfer_validity(squad(out_p), out_p, in_p, bank_balance=0.3)
    assert v == [], v  # 8.3 - 8.0 is 0.30000000000000071 in floats


def test_transfer_over_budget_by_point_one_is_rejected():
    out_p = player(1, price=8.0)
    in_p = player(99, price=8.5, club="Z")
    v = check_transfer_validity(squad(out_p), out_p, in_p, bank_balance=0.4)
    assert any("Over budget" in x for x in v)


def test_club_limit_blocks_a_fourth_player():
    sq = squad(*[player(i, club="A") for i in range(1, 4)], player(4, club="B"))
    v = check_transfer_validity(sq, player(4, club="B"), player(99, club="A"), bank_balance=5.0)
    assert any("Club limit" in x for x in v)
    assert MAX_PER_CLUB == 3


def test_swapping_within_a_full_club_is_allowed():
    sq = squad(*[player(i, club="A") for i in range(1, 4)])
    v = check_transfer_validity(sq, player(1, club="A"), player(99, club="A"), bank_balance=0.0)
    assert v == [], v


def test_position_must_match():
    v = check_transfer_validity(squad(player(1)), player(1), player(99, pos="Forward", club="Z"), 5.0)
    assert any("Position mismatch" in x for x in v)


@pytest.mark.parametrize("ft,cost", [(0, 8), (1, 4), (2, 0), (5, 0)])
def test_two_move_hit_cost_depends_on_free_transfers(ft, cost):
    assert double_move_hit_cost(ft) == cost


# ── Chip planner ──────────────────────────────────────────────────────────────

POS = ["Goalkeeper"] * 2 + ["Defender"] * 5 + ["Midfielder"] * 5 + ["Forward"] * 3


def synthetic_squad(gws=(16, 17, 18, 19, 20)):
    rows = []
    for i, pos in enumerate(POS):
        r = {"player_id": i + 1, "player_name": f"P{i + 1}", "position": pos,
             "team_name": f"Club{i % 8}", "price": 5.0 + (i % 5), "expected_pts": 2.0 + (i % 7)}
        for g in gws:
            r[f"gw{g}_difficulty"] = 3.0
            r[f"gw{g}_opponent"] = "Opp"
        rows.append(r)
    return pd.DataFrame(rows)


def test_best_xi_respects_budget_formation_and_club_cap():
    pool = synthetic_squad()
    # Same players again under one club (tests the cap), plus £4.0M fillers in
    # every position, as the real pool always has.
    fillers = pool.assign(player_id=pool.player_id + 200, team_name=[f"Cheap{i}" for i in range(len(pool))],
                          price=4.0, expected_pts=0.5)
    pool = pd.concat([pool, pool.assign(player_id=pool.player_id + 100, team_name="Club0"), fillers])
    pool["_p"] = pool["expected_pts"]
    xi = _best_xi(pool, "_p", budget=70.0, club_cap=3)
    assert len(xi) == 11
    assert xi["price"].sum() <= 70.0
    counts = xi["position"].value_counts()
    assert counts.get("Goalkeeper") == 1
    assert counts.get("Defender", 0) >= 3 and counts.get("Midfielder", 0) >= 2 and counts.get("Forward", 0) >= 1
    assert xi["team_name"].value_counts().max() <= 3


def test_chip_plan_uses_one_chip_per_gw_and_none_after_expiry():
    sq = synthetic_squad()
    chip_info = {
        "available_chips": FIRST_HALF_REST,
        "chip_expiry": {c: 19 for c in FIRST_HALF_REST},
        "chip_target_gw": 16,
    }
    plan = plan_chips(sq, sq, chip_info, current_gw=15, bank=0.0)
    gws = [r["gw"] for r in plan["plan"]]
    assert all(g is not None for g in gws), "chips that expire inside the horizon must be planned"
    assert len(set(gws)) == len(gws), "one chip per gameweek"
    assert all(16 <= g <= 19 for g in gws), "no chip after its GW19 expiry"
    assert plan["horizon"] == [16, 17, 18, 19]


# ── Selling prices ────────────────────────────────────────────────────────────

from fpl_phase1_model import compute_selling_prices  # noqa: E402


def el(pid, now, change_start=0):
    return {pid: {"id": pid, "now_cost": now, "cost_change_start": change_start}}


def tr(pid, cost, event, out_pid=999):
    return {"element_in": pid, "element_in_cost": cost, "element_out": out_pid, "element_out_cost": 50,
            "event": event, "time": f"2026-09-{event:02d}T10:00:00Z"}


def test_initial_squad_player_sells_from_start_price():
    # started at 5.5, now 5.6: half of 0.1 rounds down to 0 -> 5.5
    s = compute_selling_prices([], [], [1], el(1, 56, 1))
    assert s[1] == {"purchase": 5.5, "now": 5.6, "sell": 5.5, "exact": True}


def test_half_the_rise_rounded_down():
    s = compute_selling_prices([tr(1, 49, 6)], [], [1], el(1, 57))
    assert s[1]["sell"] == 5.3          # 4.9 + floor(0.8 / 2) = 5.3


def test_price_fall_is_taken_in_full():
    s = compute_selling_prices([tr(1, 56, 6)], [], [1], el(1, 54))
    assert s[1]["sell"] == 5.4


def test_rebought_player_uses_latest_purchase():
    s = compute_selling_prices([tr(1, 70, 3), tr(1, 65, 7)], [], [1], el(1, 69))
    assert s[1]["purchase"] == 6.5 and s[1]["sell"] == 6.7


def test_wildcard_buys_count_free_hit_buys_do_not():
    chips = [{"name": "wildcard", "event": 6}, {"name": "freehit", "event": 9}]
    s = compute_selling_prices([tr(1, 60, 6), tr(1, 66, 9)], chips, [1], el(1, 64))
    assert s[1]["purchase"] == 6.0      # the Free Hit purchase in GW9 is reverted
    assert s[1]["sell"] == 6.2


def test_late_joiner_initial_squad_is_flagged_approximate():
    s = compute_selling_prices([], [], [1], el(1, 60, 2), first_event=10)
    assert s[1]["exact"] is False


def test_transfer_check_uses_selling_price():
    out_p = pd.Series({"player_id": 1, "player_name": "Out", "position": "Midfielder", "team_name": "A",
                       "price": 5.7, "sell_price": 5.3})
    in_p = player(99, price=6.0, club="Z")
    # 6.0 - 5.3 = 0.7 needed, only 0.5 in the bank (current price would wrongly allow it)
    v = check_transfer_validity(squad(out_p), out_p, in_p, bank_balance=0.5)
    assert any("Over budget" in x for x in v)


# ── Transfer record (manager scorecard) ───────────────────────────────────────

from fpl_phase1_model import score_transfers  # noqa: E402


def test_score_transfers_one_and_three_gw_gains():
    pts = {5: {1: 2, 2: 9}, 6: {1: 6, 2: 1}, 7: {1: 0, 2: 5}, 8: {1: 3, 2: 3}}
    rows = score_transfers([tr(2, 60, 5, out_pid=1)], [], pts, last_finished_gw=8)
    assert rows == [{"event": 5, "player_in": 2, "player_out": 1, "gain_1gw": 7, "gain_3gw": 7, "wildcard": False}]


def test_score_transfers_waits_for_three_finished_gws_and_skips_free_hit():
    pts = {9: {1: 1, 2: 4}, 10: {1: 2, 2: 2}}
    chips = [{"name": "freehit", "event": 8}, {"name": "wildcard", "event": 9}]
    rows = score_transfers([tr(2, 60, 8, out_pid=1), tr(2, 60, 9, out_pid=1)], chips, pts, last_finished_gw=10)
    assert len(rows) == 1                      # the Free Hit transfer in GW8 is skipped
    assert rows[0]["gain_1gw"] == 3 and rows[0]["gain_3gw"] is None and rows[0]["wildcard"]
