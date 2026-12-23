"""Multi-week planner (planner.py): rolls, hits, the free-transfer bank, chips, and brute force on tiny cases."""
import itertools

import pandas as pd
import pytest

pytest.importorskip("highspy")

import chip_planner
import planner
import transfer_maths as tm

NEXT = 16
POS_COUNTS = {"Goalkeeper": 2, "Defender": 5, "Midfielder": 5, "Forward": 3}


@pytest.fixture(autouse=True)
def exact(monkeypatch):
    """Tiny plans solve exactly in milliseconds: no gap, so tests compare true optimums."""
    monkeypatch.setattr(planner, "GAP_ABS", 1e-6)


def players(start_id: int, spec: dict, weeks: int, price: float = 5.0, club: str = "C") -> pd.DataFrame:
    """spec {position: [pts or [pts per week], ...]} -> rows with expected_pts and proj_gw{NEXT..}."""
    rows, pid = [], start_id
    for pos, lst in spec.items():
        for p in lst:
            wk = p if isinstance(p, list) else [p] * weeks
            row = {"player_id": pid, "player_name": f"P{pid}", "position": pos, "team_name": f"{club}{pid}",
                   "price": price, "sell_price": price, "expected_pts": wk[0]}
            for k, v in enumerate(wk):
                row[f"proj_gw{NEXT + k}"] = v
            rows.append(row)
            pid += 1
    return pd.DataFrame(rows)


def squad(weeks: int, over: dict | None = None) -> pd.DataFrame:
    """15 players, everyone starting-quality except the bench (GK2 and the weakest DEF/MID/FWD)."""
    spec = {"Goalkeeper": [4.0, 1.0], "Defender": [4.0, 4.0, 4.0, 4.0, 1.0],
            "Midfielder": [5.0, 5.0, 5.0, 5.0, 1.0], "Forward": [6.0, 6.0, 1.0]}
    df = players(1, spec, weeks)
    for pid, wk in (over or {}).items():
        for k, v in enumerate(wk):
            df.loc[df.player_id == pid, f"proj_gw{NEXT + k}"] = v
        df.loc[df.player_id == pid, "expected_pts"] = wk[0]
    return df


def plan(sq, pool, ft=1, chips=None, weeks=3, bank=0.0, **kw):
    return planner.plan_weeks(sq, pool, bank, ft, chips or {}, NEXT, horizon=weeks, **kw)


def test_rolling_beats_using_when_two_moves_next_week_are_worth_more():
    # Two starters score 1; two replacements blank next GW then score 6. Selling one now loses its
    # point next GW; rolling makes both moves next GW with 2 free transfers.
    sq = squad(3, {4: [1, 1, 1], 9: [1, 1, 1]})
    pool = players(100, {"Defender": [[0, 6, 6]], "Midfielder": [[0, 6, 6]]}, 3)
    r = planner.roll_or_use(sq, pool, 0.0, 1, {}, NEXT, horizon=3)
    assert r["call"] == "roll"
    assert r["roll"].weeks[1].free_transfers == 2 and len(r["roll"].weeks[1].moves) == 2
    assert r["roll"].objective > r["use"].objective


def test_using_beats_rolling_when_this_weeks_gain_is_big():
    sq = squad(3, {4: [0, 0, 0]})                       # an injured starter
    pool = players(100, {"Defender": [8.0]}, 3)
    r = planner.roll_or_use(sq, pool, 0.0, 1, {}, NEXT, horizon=3)
    assert r["call"] == "use"
    assert r["use"].first.moves == [(4, 100)]


def test_free_transfers_cap_at_five():
    sq = squad(4)
    p = plan(sq, players(100, {"Defender": [0.5]}, 4), ft=5, weeks=4)
    assert all(w.free_transfers == tm.MAX_FREE_TRANSFERS for w in p.weeks)
    assert p.ft_end == tm.MAX_FREE_TRANSFERS


def test_free_hit_week_keeps_free_transfers_without_the_plus_one_and_reverts():
    # The squad blanks in the middle week, so the Free Hit is played there.
    blank = {pid: [4, 0, 4] for pid in range(1, 16)}
    sq = squad(3, blank)
    pool = players(100, {"Goalkeeper": [5.0, 5.0], "Defender": [5.0] * 5, "Midfielder": [5.0] * 5,
                         "Forward": [5.0] * 3}, 3, price=4.0, club="F")
    p = plan(sq, pool, ft=1, chips={"Free Hit": 38}, bank=0.0)
    w1, w2, w3 = p.weeks
    assert w2.chip == "Free Hit" and not w2.moves and not w2.xi
    assert w2.squad == w1.squad                             # permanent squad unchanged that week (week 3 ties)
    assert w3.free_transfers == w2.free_transfers           # no +1 in a Free Hit week
    budget = chip_planner.free_hit_budget(sq, 0.0)
    assert w2.points == pytest.approx(chip_planner.free_hit_pick(pd.concat([sq, pool]), NEXT + 1, NEXT, budget).points, abs=0.01)


def test_wildcard_week_has_no_hits_and_no_plus_one():
    sq = squad(3, {pid: [0, 0, 0] for pid in (2, 3, 4, 5, 6)})
    pool = players(100, {"Defender": [5.0] * 4, "Goalkeeper": [5.0]}, 3)
    p = plan(sq, pool, ft=1, chips={"Wildcard": 38}, chip_weeks={"Wildcard": NEXT})
    w1, w2 = p.weeks[:2]
    assert w1.chip == "Wildcard" and len(w1.moves) >= 4 and w1.hit == 0
    assert w2.free_transfers == w1.free_transfers


@pytest.mark.parametrize("gain,expect_move", [(2.0, False), (10.0, True)])
def test_hits_only_when_worth_it(gain, expect_move):
    # No free transfers and a 1-GW plan: a move is a -4 hit, worth it only if it adds more than 4
    # (+2: a 6-pt defender for the 1-pt bench one, +0.3 bench; +10 also takes the armband).
    sq = squad(1)
    pool = players(100, {"Defender": [4.0 + gain]}, 1)
    p = plan(sq, pool, ft=0, weeks=1, ft_end_value=0.0)
    moved = any(w.moves for w in p.weeks)
    assert moved == expect_move
    assert sum(w.hit for w in p.weeks) == (4 if expect_move else 0)


def test_budget_and_club_limit_hold_every_week():
    sq = squad(3, {pid: [1, 1, 1] for pid in (3, 4, 8, 9)})
    # Great players, but all from one club and pricier than the bank allows for all of them.
    pool = players(100, {"Defender": [9.0, 9.0], "Midfielder": [9.0, 9.0]}, 3, price=7.0)
    pool["team_name"] = "Big"
    p = plan(sq, pool, ft=5, bank=4.0)
    price = dict(zip(pd.concat([sq, pool]).player_id, pd.concat([sq, pool]).price))
    club = dict(zip(pd.concat([sq, pool]).player_id, pd.concat([sq, pool]).team_name))
    for w in p.weeks:
        assert len(w.squad) == 15
        assert max(pd.Series([club[i] for i in w.squad]).value_counts()) <= tm.MAX_PER_CLUB
        assert sum(price[i] for i in w.squad) <= 15 * 5.0 + 4.0 + 1e-6
    assert sum(1 for i in p.weeks[-1].squad if club[i] == "Big") == 2     # bank allows two upgrades


def test_bench_boost_and_triple_captain_are_counted():
    sq = squad(2)
    p = plan(sq, players(100, {"Defender": [0.1]}, 2), ft=0, weeks=2,
             chips={"Bench Boost": NEXT, "Triple Captain": NEXT + 1})
    bb, tc = p.weeks
    assert bb.chip == "Bench Boost" and tc.chip == "Triple Captain"
    total = sq[f"proj_gw{NEXT}"].sum()
    assert bb.points == pytest.approx(total + 6.0)          # all 15 + captain once more
    xi, xi_total = tm.lineup(sq, f"proj_gw{NEXT + 1}")      # captain counted twice
    assert tc.points == pytest.approx(xi_total + 6.0)


def test_blank_and_double_weeks():
    # A forward blanks next GW (0) and has a double the week after (12): he sits out, then captains.
    sq = squad(2, {14: [0.0, 12.0]})
    p = plan(sq, players(100, {"Defender": [0.1]}, 2), ft=0, weeks=2)
    assert 14 not in p.weeks[0].xi and p.weeks[1].captain == 14


@pytest.mark.parametrize("bench_pts,played", [(1.0, False), (6.0, True)])
def test_chips_held_unless_a_week_beats_the_hold_value(bench_pts, played):
    sq = squad(2, {pid: [bench_pts, bench_pts] for pid in (2, 7, 12, 15)})   # the bench
    p = plan(sq, players(100, {"Defender": [0.1]}, 2), ft=0, weeks=2, chips={"Bench Boost": 38})
    assert any(w.chip == "Bench Boost" for w in p.weeks) == played
    if not played:
        assert p.chips_held["Bench Boost"] == pytest.approx(chip_planner.hold_value("Bench Boost", 38 - NEXT - 1))


def test_team_chips_and_scheduled_weeks():
    info = {"available_chips": ["Wildcard (first half)", "Bench Boost"],
            "chip_expiry": {"Wildcard (first half)": 19, "Bench Boost": 19}}
    have = planner.team_chips(info)
    assert have == {"Wildcard": 19, "Bench Boost": 19}
    chip_plan = {"plan": [{"chip": "Bench Boost", "gw": 18}, {"chip": "Triple Captain", "gw": None}]}
    assert planner.scheduled_chip_weeks(chip_plan, have, NEXT) == {"Bench Boost": 18, "Wildcard": [NEXT]}
    # never in a week with another chip: not next GW when a chip is scheduled then
    chip_plan = {"plan": [{"chip": "Bench Boost", "gw": NEXT}]}
    assert planner.scheduled_chip_weeks(chip_plan, have, NEXT) == {"Bench Boost": NEXT, "Wildcard": []}


def _wildcard_case(later_pts: float):
    """A squad scoring 4 a week, blanking in the last 2 of 4 GWs; 15 cheap players scoring 0 then
    later_pts in those 2 GWs. Only a Wildcard can swap the whole squad."""
    sq = squad(4, {pid: [4, 4, 0, 0] for pid in range(1, 16)})
    pool = players(100, {"Goalkeeper": [[0, 0, later_pts, later_pts]] * 2,
                         "Defender": [[0, 0, later_pts, later_pts]] * 5,
                         "Midfielder": [[0, 0, later_pts, later_pts]] * 5,
                         "Forward": [[0, 0, later_pts, later_pts]] * 3}, 4, price=4.0, club="W")
    info = {"available_chips": ["Wildcard"], "chip_expiry": {"Wildcard": 38}}
    return sq, pool, info


def test_a_wildcard_is_planned_for_a_later_week_when_it_is_worth_more_there(monkeypatch):
    # Phase 3 item 1: the planner tried a Wildcard only next GW
    monkeypatch.setattr(planner, "HORIZON", 4)
    sq, pool, info = _wildcard_case(5.0)
    assert planner.wildcard_later_week(sq, pool, 0.0, NEXT, 38, set()) == NEXT + 2    # the first blank GW
    r = planner.plan_team(sq, pool, 0.0, 1, info, None, NEXT)
    plan = planner.best_plan(r)
    assert planner.wildcard_week(plan) == NEXT + 2 and r["call"] == "roll"
    wk = next(w for w in plan.weeks if w.chip == "Wildcard")
    assert wk.hit == 0 and len(wk.moves) == 15                      # the whole squad, no hit in that week
    call, why = planner.wildcard_call(r, 38)
    assert call == f"Play GW{NEXT + 2}" and "keeping it" in why
    assert planner.wildcard_gain(r) == pytest.approx(plan.total - r["no_wc"].total, abs=0.051) and planner.wildcard_gain(r) > 8
    after = planner.chip_plan_after({"plan": [{"chip": "Bench Boost", "gw": None, "hold_value": 9.0}]}, r)
    assert [(x["chip"], x["gw"], x["gain"]) for x in after["plan"] if x["gw"]] == [("Wildcard", NEXT + 2, planner.wildcard_gain(r))]


def test_the_wildcard_is_held_when_no_week_beats_its_hold_value(monkeypatch):
    monkeypatch.setattr(planner, "HORIZON", 4)
    sq, pool, info = _wildcard_case(0.3)                             # the swap gains ~7 pts, under the +8 kept
    r = planner.plan_team(sq, pool, 0.0, 1, info, None, NEXT)
    assert planner.wildcard_week(planner.best_plan(r)) is None
    assert planner.wildcard_call(r, 38)[0] == "Hold" and r["wc_later"] is not None


def test_the_later_wildcard_week_skips_weeks_with_another_chip(monkeypatch):
    monkeypatch.setattr(planner, "HORIZON", 4)
    sq, pool, info = _wildcard_case(5.0)
    assert planner.wildcard_later_week(sq, pool, 0.0, NEXT, 38, {NEXT + 2}) == NEXT + 3
    assert planner.wildcard_later_week(sq, pool, 0.0, NEXT, NEXT + 1, set()) == NEXT + 1   # expiry caps it
    assert planner.wildcard_later_week(sq, pool, 0.0, NEXT, NEXT, set()) is None


def _brute(sq, pool, ft, weeks, bank):
    """Best objective over every monotone plan with at most 2 moves a week: exhaustive."""
    allp = pd.concat([sq, pool], ignore_index=True).set_index("player_id")
    cols = [f"proj_gw{NEXT + k}" for k in range(weeks)]
    owned = list(sq.player_id)
    swaps = [(o, i) for o in owned for i in pool.player_id if allp.at[o, "position"] == allp.at[i, "position"]]
    best = float("-inf")

    def week_value(ids, col):
        s = allp.loc[ids].reset_index()
        xi, total = tm.lineup(s, col)
        return total + planner.BENCH_WEIGHT * (s[col].sum() - xi[col].sum())

    def rec(t, ids, money, f, acc):
        nonlocal best
        if t == weeks:
            best = max(best, acc + planner.FT_END_VALUE * f)
            return
        for k in range(0, 3):
            for moves in itertools.combinations(swaps, k):
                outs, ins = [m[0] for m in moves], [m[1] for m in moves]
                if len(set(outs)) < k or len(set(ins)) < k or any(o not in ids for o in outs) or any(i in ids for i in ins):
                    continue
                new = [x for x in ids if x not in outs] + ins
                m2 = money + sum(allp.at[o, "sell_price"] for o in outs) - sum(allp.at[i, "price"] for i in ins)
                if m2 < -1e-9 or allp.loc[new, "team_name"].value_counts().max() > tm.MAX_PER_CLUB:
                    continue
                hits = max(0, k - f)
                rec(t + 1, new, m2, min(tm.MAX_FREE_TRANSFERS, max(f - k, 0) + 1),
                    acc + week_value(new, cols[t]) - tm.HIT * hits)

    rec(0, owned, bank, ft, 0.0)
    return best


@pytest.mark.parametrize("ft,bank", [(0, 0.0), (1, 0.0), (2, 1.0)])
def test_matches_brute_force_on_tiny_cases(ft, bank):
    sq = squad(2, {4: [1.0, 3.0], 9: [2.0, 0.0], 14: [0.0, 7.0]})
    pool = players(100, {"Defender": [[5.0, 2.0]], "Midfielder": [[3.0, 6.0]], "Forward": [[4.0, 4.0]]}, 2, price=5.5)
    p = plan(sq, pool, ft=ft, weeks=2, bank=bank)
    assert p.objective == pytest.approx(_brute(sq, pool, ft, 2, bank), abs=0.01)


def _result(use_obj, roll_obj, use_moves=((4, 100),), hit=0, close=False):
    wk = lambda gw, moves, hit=0: planner.Week(gw, None, list(moves), 1, hit, 50.0, [], 1, [])
    use = planner.Plan([wk(NEXT, use_moves, hit), wk(NEXT + 1, [])], 100.0 - hit, use_obj, 1)
    roll = planner.Plan([wk(NEXT, []), wk(NEXT + 1, [(4, 100), (9, 101)])], 99.0, roll_obj, 1)
    best = "use" if use_obj > roll_obj else "roll"
    return {"use": use, "roll": roll, "wildcard": None, "call": best, "close": close}


def test_transfer_call_shows_both_totals_and_the_moves():
    names = {4: "Konsa", 100: "Gabriel", 9: "Kostoulas", 101: "Mateta"}
    label, reasons = planner.transfer_call(_result(120.0, 110.0), 1, names)
    assert label == "USE NOW"
    assert reasons[0] == "Beats rolling by 1.0 pts over 2 GWs."                       # the call's margin first
    assert reasons[1] == "Use now: 100.0 pts over 2 GWs \u00b7 Roll, then 2 moves in GW17: 99.0 pts over 2 GWs"
    assert reasons[2] == "GW16: Konsa \u2192 Gabriel."
    label, reasons = planner.transfer_call(_result(110.0, 120.0), 1, names)
    # rolling scores fewer points but keeps a free transfer: the margin is on the planner's objective
    assert reasons[0] == ("Beats using a transfer now by 10.0 pts over 2 GWs, counting the free transfers "
                          "and chips it keeps for later.")
    assert label == "ROLL" and reasons[1].startswith("Roll, then 2 moves in GW17: 99.0")
    assert planner.transfer_call(_result(110.0, 120.0), 0, names)[0] == "NO FREE TRANSFERS"
    label, reasons = planner.transfer_call(_result(120.0, 119.9, close=True), 1, names)
    assert label == "BORDERLINE" and "your call" in reasons[-1]


def test_chip_plan_after_follows_the_plan():
    chip_plan = {"next_gw": NEXT, "plan": [{"chip": "Triple Captain", "gw": NEXT, "gain": 7.0, "hold_value": 0.0},
                                           {"chip": "Bench Boost", "gw": NEXT + 1, "gain": 9.0, "hold_value": 0.0}],
                 "this_gw": {"chip": "Triple Captain", "gw": NEXT}}
    wk = lambda gw, chip: planner.Week(gw, chip, [], 1, 0, 50.0, [], 1, [])
    p = planner.Plan([wk(NEXT, "Wildcard"), wk(NEXT + 1, "Bench Boost")], 100.0, 100.0, 1,
                     chips_held={"Triple Captain": 0.0})
    out = planner.chip_plan_after(chip_plan, {"use": p, "roll": None, "call": "use"})
    assert out["this_gw"]["chip"] == "Wildcard"
    assert [(r["chip"], r["gw"]) for r in out["plan"]] == [("Wildcard", NEXT), ("Bench Boost", NEXT + 1), ("Triple Captain", None)]
    assert chip_plan["plan"][0]["gw"] == NEXT                     # the input isn't changed


def test_week_rows():
    sq = squad(2, {4: [0, 0]})
    p = plan(sq, players(100, {"Defender": [6.0]}, 2), ft=1, weeks=2)
    rows = planner.week_rows(p, {4: "Konsa", 100: "Gabriel"})
    assert rows[0]["Moves"] == "Konsa \u2192 Gabriel" and rows[1]["Moves"] == "Roll"
    assert rows[0]["Free transfers"] == 1 and rows[1]["Free transfers"] == 1 and rows[0]["Hit"] == ""


def _stub_plans(monkeypatch, use=None, roll=None, free=None, fast=None):
    """plan_weeks returning fixed plans: {week1: (objective, bound[, hit next GW])}, the precise solve's
    numbers; fast: the same for the fast solve (default: the precise ones). Returns the calls made."""
    calls = []
    precise_specs = {"use": use, "roll": roll, "free": free}

    def fake(*a, week1=None, precise=True, **kw):
        calls.append((week1, precise))
        spec = precise_specs[week1] if precise else (fast or {}).get(week1, precise_specs[week1])
        if spec is None:
            return None
        obj, bound, hit = (*spec, 0)[:3]
        wk = planner.Week(NEXT, None, [(4, 100)] if week1 != "roll" else [], 1, hit, 50.0, [], 1, [])
        return planner.Plan([wk], obj, obj, 1, bound=bound, precise=precise)
    monkeypatch.setattr(planner, "plan_weeks", fake)
    return calls


def test_roll_or_use_is_close_only_when_the_solver_cant_rule_out_the_other_plan(monkeypatch):
    # Item 1 (Dec 18): each solve stops within GAP_ABS of its best plan; the call is close when the
    # runner-up's proven bound reaches the called plan's points, not at a percentage of the total.
    _stub_plans(monkeypatch, use=(364.17, 364.30), roll=(362.46, 362.60))
    r = planner.roll_or_use(None, None, 0.0, 1, {}, NEXT)
    assert r["call"] == "use" and r["close"] is False            # 1.7 pts apart, both proven
    _stub_plans(monkeypatch, use=(364.17, 364.30), roll=(364.05, 364.25))
    r = planner.roll_or_use(None, None, 0.0, 1, {}, NEXT)
    assert r["call"] == "use" and r["close"] is True             # roll might still reach 364.25
    _stub_plans(monkeypatch, use=(350.0, 351.0), roll=(345.0, 380.0))
    assert planner.roll_or_use(None, None, 0.0, 1, {}, NEXT)["close"] is True    # roll stopped at the time limit


def test_a_hit_must_clear_the_margin_or_the_call_goes_to_the_best_plan_without_one(monkeypatch):
    # Follow-up item 1: USE NOW with a -4 hit on +1.7 pts over 6 GWs is inside the projections' error.
    _stub_plans(monkeypatch, use=(357.98, 358.1, 4), free=(355.5, 355.6), roll=(356.32, 356.4))
    r = planner.roll_or_use(None, None, 0.0, 1, {}, NEXT, hit_margin=4.0)
    assert r["call"] == "roll" and r["hit_close"] is True and r["close"] is False
    assert r["hit"].first.hit == 4 and r["use"].first.hit == 0       # "Use now" shows the free plan
    label, reasons = planner.transfer_call(r, 1, {})
    assert label == "ROLL"
    assert reasons[0] == "Beats using a transfer now by 0.8 pts over 1 GWs."     # roll 356.32 vs the free 355.5
    assert "With a \u22124 hit: 358.0 pts over 1 GWs" in reasons[1]
    assert any(x.startswith("Close: the \u22124 hit gains 1.7 pts, under the 4 pts a hit must gain") for x in reasons)
    # the free transfer beats rolling: the call uses it, without the hit
    _stub_plans(monkeypatch, use=(357.98, 358.1, 4), free=(357.0, 357.1), roll=(356.32, 356.4))
    r = planner.roll_or_use(None, None, 0.0, 1, {}, NEXT, hit_margin=4.0)
    assert r["call"] == "use" and r["use"].first.hit == 0 and r["hit_close"] is True
    # a hit that clears the margin is taken
    _stub_plans(monkeypatch, use=(362.0, 362.1, 4), free=(357.0, 357.1), roll=(356.32, 356.4))
    r = planner.roll_or_use(None, None, 0.0, 1, {}, NEXT, hit_margin=4.0)
    assert r["call"] == "use" and r["use"].first.hit == 4 and r["hit_close"] is False
    assert "The \u22124 hit clears the 4 pts a hit must gain." in planner.transfer_call(r, 1, {})[1]
    # margin 0: the old rule
    _stub_plans(monkeypatch, use=(357.98, 358.1, 4), free=(355.5, 355.6), roll=(356.32, 356.4))
    assert planner.roll_or_use(None, None, 0.0, 1, {}, NEXT, hit_margin=0.0)["call"] == "use"


def test_with_no_free_transfers_a_hit_below_the_margin_means_rolling(monkeypatch):
    calls = _stub_plans(monkeypatch, use=(100.0, 100.1, 4), roll=(97.0, 97.1))
    r = planner.roll_or_use(None, None, 0.0, 0, {}, NEXT, hit_margin=4.0)
    assert r["call"] == "roll" and r["hit_close"] is True
    assert ("free", False) not in calls and planner.transfer_call(r, 0, {})[0] == "NO FREE TRANSFERS"


def test_fast_solves_settle_clear_calls_and_close_ones_are_solved_again(monkeypatch):
    # Follow-up item 2: the fast solve's bounds settle the call -> no precise solve
    calls = _stub_plans(monkeypatch, use=(364.17, 364.3), roll=(358.0, 358.2),
                        fast={"use": (363.0, 365.5), "roll": (357.5, 359.8)})
    r = planner.roll_or_use(None, None, 0.0, 1, {}, NEXT, hit_margin=4.0)
    assert r["call"] == "use" and not r["close"] and r["resolved"] == []
    assert all(not precise for _, precise in calls)
    # roll's fast bound reaches use's score: both are solved again, then settled
    calls = _stub_plans(monkeypatch, use=(364.17, 364.3), roll=(362.46, 362.6),
                        fast={"use": (363.0, 365.5), "roll": (362.0, 364.0)})
    r = planner.roll_or_use(None, None, 0.0, 1, {}, NEXT, hit_margin=4.0)
    assert r["call"] == "use" and not r["close"] and r["resolved"] == ["roll", "use"]
    assert sorted(k for k, precise in calls if precise) == ["roll", "use"]
    # quick check only (Home): not settled -> a close call, nothing solved again
    calls = _stub_plans(monkeypatch, use=(364.17, 364.3), roll=(362.46, 362.6),
                        fast={"use": (363.0, 365.5), "roll": (362.0, 364.0)})
    r = planner.roll_or_use(None, None, 0.0, 1, {}, NEXT, precise=False, hit_margin=4.0)
    assert r["close"] and not r["precise"] and all(not precise for _, precise in calls)
    # batch 4 (audit A14-12): transfer_call's quick-check wording ("CLOSE CALL ... the Transfer Planner settles it")
    # went: the app never asks for a quick check (plan_team solves precisely)
    # a use plan without a hit still leaves room for a hit plan up to its bound minus the margin
    _stub_plans(monkeypatch, use=(364.17, 364.3), roll=(362.0, 362.1), fast={"use": (363.0, 368.0)})
    r = planner.roll_or_use(None, None, 0.0, 1, {}, NEXT, hit_margin=4.0)
    assert r["resolved"] == ["use"] and not r["close"]


def test_a_use_plan_without_a_hit_bounds_the_free_plan_too(monkeypatch):
    # the free plan's own (looser) bound doesn't unsettle the call: no plan without a hit can beat use's bound
    calls = _stub_plans(monkeypatch, use=(364.0, 364.2), free=(364.1, 366.0), roll=(360.0, 360.1))
    r = planner.roll_or_use(None, None, 0.0, 1, {}, NEXT)
    assert r["call"] == "use" and not r["close"] and r["resolved"] == [] and r["use"].objective == 364.1


def test_the_free_plan_takes_no_hit_next_gw():
    sq = squad(3, {4: [1, 1, 1], 9: [1, 1, 1]})
    pool = players(100, {"Defender": [8.0], "Midfielder": [8.0]}, 3)
    use, free = plan(sq, pool, week1="use"), plan(sq, pool, week1="free")
    assert use.first.hit == 4 and len(use.first.moves) == 2       # both moves now: worth the hit
    assert free.first.hit == 0 and len(free.first.moves) == 1


def test_a_solver_stop_pulp_does_not_know_gives_no_plan_not_a_crash(monkeypatch):
    # PuLP 3.3 raises KeyError for HiGHS statuses it has no name for (kMemoryLimit stopped a replay)
    import pulp

    def out_of_memory(self, solver=None, **kw):
        raise KeyError("HighsModelStatus.kMemoryLimit")
    monkeypatch.setattr(pulp.LpProblem, "solve", out_of_memory)
    sq = squad(2, {4: [0, 0]})
    assert plan(sq, players(100, {"Defender": [6.0]}, 2), weeks=2) is None
    assert planner.roll_or_use(sq, players(100, {"Defender": [6.0]}, 2), 0.0, 1, {}, NEXT, horizon=2) is None


def test_the_free_hit_budget_is_unchanged_by_the_plans_earlier_transfers():
    # Phase 3 item 4: the Free Hit week is valued with today's money. With prices held at today's,
    # each sale adds the selling price to the bank and each buy moves money into a player worth what
    # was paid, so bank + squad value going into the Free Hit week is today's (hits cost points only).
    sq = squad(3, {4: [0, 0, 0], 9: [0, 0, 0]}).assign(sell_price=4.8)
    pool = pd.concat([players(100, {"Defender": [[6, 6, 6]], "Midfielder": [[6, 6, 6]]}, 3, price=4.5),
                      players(200, {"Midfielder": [[0, 0, 9]] * 4, "Forward": [[0, 0, 9]] * 2}, 3, price=4.5, club="F")],
                     ignore_index=True)                            # only a Free Hit in GW3 can use the 9s
    p = plan(sq, pool, ft=1, weeks=3, bank=0.3, chips={"Free Hit": NEXT + 2}, chip_weeks={"Free Hit": NEXT + 2})
    fh = next(w for w in p.weeks if w.chip == "Free Hit")
    before = [w for w in p.weeks if w.gw < fh.gw]
    assert sum(len(w.moves) for w in before) == 2                  # both bought before the Free Hit week
    price = dict(zip(pd.concat([sq, pool]).player_id, pd.concat([sq, pool]).price))
    sell = lambda i: 4.8 if i in set(sq.player_id) else price[i]
    bank = 0.3 + sum(sell(o) - price[i] for w in before for o, i in w.moves)
    assert bank + sum(sell(i) for i in fh.squad) == pytest.approx(0.3 + 15 * 4.8)


def test_next_gws_captain_is_the_cap_ev_pick_as_on_home(monkeypatch):
    # Phase 3 audit: the plan captained by xPts, Home and My Squad by Cap EV (tm.pick_xi): with two
    # close players the Use Chips Triple Captain table could name a different captain than Home.
    sq = squad(2, {13: [6.0, 6.0], 14: [5.9, 5.9]})                 # two forwards: 6.0 vs 5.9 xPts
    sq["captain_ev"] = 2 * sq["expected_pts"]
    sq.loc[sq.player_id == 14, "captain_ev"] = 13.0                 # the 5.9 has the higher ceiling
    import transfer_maths as tm
    assert tm.pick_xi(sq)["captain"]["player_id"] == 14
    roll = plan(sq, players(100, {"Defender": [0.0]}, 2), weeks=2, week1="roll")
    assert roll.first.captain == 14
    assert roll.weeks[1].captain == 13                              # later weeks: xPts (no Cap EV for them)
    tc = plan(sq, players(100, {"Defender": [0.0]}, 2), weeks=2, week1="roll", chips={"Triple Captain": NEXT},
              chip_weeks={"Triple Captain": NEXT})
    assert tc.first.chip == "Triple Captain" and tc.first.captain == 14
    assert tc.first.points == pytest.approx(roll.first.points + 5.9, abs=0.01)   # 5.9 counted three times


def test_plans_0_1_pts_apart_are_a_close_call_either_is_fine():
    # Phase 3 follow-up: "Use now: 357.6 pts · Roll and make 2 next GW: 357.6 pts" showed USE NOW, 76%
    wk = lambda gw, moves: planner.Week(gw, None, list(moves), 1, 0, 50.0, [], 1, [])
    use = planner.Plan([wk(NEXT, [(4, 100)]), wk(NEXT + 1, [])], 357.65, 364.70, 1)
    roll = planner.Plan([wk(NEXT, []), wk(NEXT + 1, [(4, 100), (9, 101)])], 357.55, 364.50, 1)
    r = {"use": use, "roll": roll, "wildcard": None, "call": "use", "close": False}
    assert planner.near_tie(r) == pytest.approx(0.1)
    label, reasons = planner.transfer_call(r, 1, {4: "Konsa", 100: "Gabriel"})
    assert label == "CLOSE CALL \u2013 either is fine"
    assert reasons[0].startswith("Use now: 357.6 pts")                   # the planner's pick stays the plan shown
    assert any(x.startswith("+0.1 pts for using now over 2 GWs") for x in reasons)
    assert planner.best_plan(r) is use
    # the roll the other way round, and a tie that rounds to 0.0 (never "-0.0")
    r2 = {**r, "call": "roll"}
    assert any(x.startswith("\u22120.1 pts for rolling") for x in planner.transfer_call(r2, 1, {})[1])
    tie = {**r, "roll": planner.Plan(roll.weeks, 357.64, 364.5, 1)}
    assert any(x.startswith("Level on points") for x in planner.transfer_call(tie, 1, {})[1])
    # 0.5 apart or more: a firm call as before
    far = {**r, "roll": planner.Plan(roll.weeks, 357.15, 364.0, 1)}
    assert planner.near_tie(far) is None and planner.transfer_call(far, 1, {})[0] == "USE NOW"


def test_plans_carry_the_solver_bound_within_the_gap(monkeypatch):
    monkeypatch.setattr(planner, "GAP_ABS", 0.2)
    sq = squad(3, {4: [1, 1, 1], 9: [1, 1, 1]})
    p = plan(sq, players(100, {"Defender": [[0, 6, 6]], "Midfielder": [[0, 6, 6]]}, 3))
    assert p.objective - 0.01 <= p.bound <= p.objective + 0.2 + 0.01


def test_the_budget_counts_selling_prices_and_the_bank():
    # The budget row: the squad at selling prices (bought players at their price) <= bank + selling value.
    sq = squad(2, {4: [1, 1]}).assign(sell_price=4.9)            # each bought at 5.0, sells for 4.9
    pool = players(100, {"Defender": [6.0]}, 2, price=5.5)
    assert plan(sq, pool, weeks=2, bank=0.5).first.moves == []                 # 4.9 + 0.5 < 5.5
    assert [i for _, i in plan(sq, pool, weeks=2, bank=0.6).first.moves] == [100]   # 4.9 + 0.6 = 5.5


def test_free_hit_scheduled_next_gw_means_no_use_plan():
    # Review finding: a forced transfer next GW used to throw away a Free Hit pinned to that week.
    blank = {pid: [0, 4, 4] for pid in range(1, 16)}
    sq = squad(3, blank)
    pool = players(100, {"Goalkeeper": [5.0, 5.0], "Defender": [5.0] * 5, "Midfielder": [5.0] * 5,
                         "Forward": [5.0] * 3}, 3, price=4.0, club="F")
    r = planner.roll_or_use(sq, pool, 0.0, 1, {"Free Hit": NEXT + 2}, NEXT, horizon=3,
                            chip_weeks={"Free Hit": NEXT})
    assert r["use"] is None and r["call"] == "roll" and r["roll"].first.chip == "Free Hit"
    assert planner.first_week_line(r, {}).startswith("Play the Free Hit (your squad comes back the GW after)")


def test_a_wildcard_expiring_inside_the_horizon_is_played_not_lost(monkeypatch):
    # Phase 3 chip-timing replay: a Wildcard expiring inside the horizon counted +8 for keeping, so
    # the plan kept it until its week went to another chip and it was lost unplayed.
    assert planner._hold_value("Wildcard", NEXT + 2, NEXT + 5, NEXT) == 0.0
    assert planner._hold_value("Wildcard", NEXT + 6, NEXT + 5, NEXT) == chip_planner.WILDCARD_HOLD_VALUE
    assert planner._hold_value("Bench Boost", NEXT + 2, NEXT + 5, NEXT) == 0.0
    monkeypatch.setattr(planner, "HORIZON", 4)
    sq, pool, info = _wildcard_case(0.3)                             # a small gain, under the +8 kept
    info["chip_expiry"]["Wildcard"] = NEXT + 3                       # but it expires inside the 4 GWs
    r = planner.plan_team(sq, pool, 0.0, 1, info, None, NEXT)
    assert planner.wildcard_week(planner.best_plan(r)) is not None   # played before it expires


def test_chips_scheduled_after_the_plans_weeks_stay_scheduled():
    chip_plan = {"plan": [{"chip": "Bench Boost", "gw": NEXT + 7, "gain": 20.0, "hold_value": 0.0}]}
    wk = lambda gw: planner.Week(gw, None, [], 1, 0, 50.0, [], 1, [])
    p = planner.Plan([wk(NEXT), wk(NEXT + 1)], 100.0, 100.0, 1, chips_held={"Bench Boost": 10.0})
    out = planner.chip_plan_after(chip_plan, {"use": None, "roll": p, "call": "roll"})
    assert out["plan"][0]["gw"] == NEXT + 7
