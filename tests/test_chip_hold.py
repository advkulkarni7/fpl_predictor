"""Chip planner in the second half: hold a chip unless a week beats what it typically gains later
(chip_planner.HOLD_VALUE), plan over the 8 proj_gw weeks, and still use every chip before expiry."""
import pandas as pd

import chip_planner as cp

POS = ["Goalkeeper"] * 2 + ["Defender"] * 5 + ["Midfielder"] * 5 + ["Forward"] * 3
CHIPS = ["Free Hit", "Bench Boost", "Triple Captain"]


def squad(gws, boost=None):
    """15 players; proj_gw{g} = expected_pts, times boost[g] for every player in week g (a double)."""
    boost = boost or {}
    rows = []
    for i, pos in enumerate(POS):
        r = {"player_id": i + 1, "player_name": f"P{i + 1}", "position": pos, "team_name": f"Club{i % 8}",
             "price": 5.0 + (i % 5), "expected_pts": 2.0 + (i % 7)}
        for g in gws:
            r[f"proj_gw{g}"] = r["expected_pts"] * boost.get(g, 1.0)
        # the old difficulty columns only cover 5 weeks, as in the data files
        for g in gws[:5]:
            r[f"gw{g}_difficulty"] = 3.0
            r[f"gw{g}_opponent"] = "Opp"
        rows.append(r)
    return pd.DataFrame(rows)


def chip_info(next_gw, expiry):
    return {"available_chips": CHIPS, "chip_expiry": {c: expiry for c in CHIPS}, "chip_target_gw": next_gw}


def test_hold_value_falls_as_the_half_runs_out():
    for chip in CHIPS:
        vals = [cp.hold_value(chip, n) for n in range(0, 25)]
        assert vals[0] == 0.0
        assert all(a <= b for a, b in zip(vals, vals[1:]))
        assert cp.hold_value(chip, 99) == cp.HOLD_VALUE[chip][-1]


def test_ordinary_second_half_weeks_hold_every_chip():
    gws = list(range(20, 28))
    sq = squad(gws)
    plan = cp.plan_chips(sq, sq, chip_info(20, 38), current_gw=19, bank=0.0)
    assert plan["horizon"] == gws, "the horizon is the 8 proj_gw weeks, not the 5 difficulty columns"
    assert not plan["must_use"]
    assert all(r["gw"] is None for r in plan["plan"]), plan["plan"]
    assert all(r["hold_value"] > 0 for r in plan["plan"])
    assert plan["this_gw"] is None


def test_a_double_week_that_beats_the_hold_value_is_used():
    gws = list(range(26, 34))
    sq = squad(gws, boost={32: 2.6})   # every player doubles up in GW32
    plan = cp.plan_chips(sq, sq, chip_info(26, 38), current_gw=25, bank=0.0)
    by_chip = {r["chip"]: r for r in plan["plan"]}
    bb, tc = plan["values"]["Bench Boost"][32]["gain"], plan["values"]["Triple Captain"][32]["gain"]
    # one chip per GW: GW32 goes to the chip with the bigger margin over its hold value
    assert plan["this_gw"] is None
    assert [r["gw"] for r in plan["plan"]].count(32) == 1
    assert by_chip["Bench Boost"]["gw"] == 32 or by_chip["Triple Captain"]["gw"] == 32
    assert bb > cp.hold_value("Bench Boost", 5) and tc > cp.hold_value("Triple Captain", 5)
    assert all(r["gw"] in (None, 32) for r in plan["plan"]), "no chip in an ordinary week"


def test_every_chip_is_still_used_before_it_expires():
    gws = list(range(33, 41))           # projections run past GW38; the horizon stops at expiry
    sq = squad(gws)
    plan = cp.plan_chips(sq, sq, chip_info(33, 38), current_gw=32, bank=0.0)
    assert plan["must_use"]
    assert plan["horizon"] == list(range(33, 39))
    planned = [r["gw"] for r in plan["plan"]]
    assert all(g is not None and 33 <= g <= 38 for g in planned)
    assert len(set(planned)) == len(planned)


def test_no_free_hit_in_gw20_after_one_in_gw19():
    """FPL: the first half's Free Hit in GW19 and the second half's in GW20 can't both be played. The squad blanks
    in GW20 while others play, so the Free Hit is best then; after a GW19 Free Hit the plan puts it elsewhere."""
    gws = list(range(20, 28))
    mine = squad(gws, boost={20: 0.0})
    others = squad(gws).assign(player_id=lambda d: d["player_id"] + 100, player_name=lambda d: "Q" + d["player_name"])
    pool = pd.concat([mine, others], ignore_index=True)
    fresh = cp.plan_chips(mine, pool, chip_info(20, 38), current_gw=19, bank=0.0)
    assert {r["chip"]: r["gw"] for r in fresh["plan"]}["Free Hit"] == 20      # no Free Hit in GW19: GW20 is best
    after = cp.plan_chips(mine, pool, {**chip_info(20, 38), "chips_used": {"freehit": [19]}}, current_gw=19, bank=0.0)
    assert {r["chip"]: r["gw"] for r in after["plan"]}["Free Hit"] != 20


def test_first_half_plan_is_unchanged_by_the_hold_rule():
    gws = list(range(16, 24))
    sq = squad(gws)
    plan = cp.plan_chips(sq, sq, chip_info(16, 19), current_gw=15, bank=0.0)
    assert plan["horizon"] == [16, 17, 18, 19]
    assert all(r["gw"] is not None for r in plan["plan"])
