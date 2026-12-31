"""Chips that expire within the plan (planner.plan_team): every placement, one chip a GW up to the expiry, is
re-solved with its transfers and the best total wins; a planned move never blocks a chip (in a Free Hit week it
waits, the free transfer kept); an expiring chip is never held while a week gains from it, and one that gains in
no week says so. Chips that don't expire within the plan are as before. Each test fails on the code before."""
import itertools

import pandas as pd
import pytest

pytest.importorskip("highspy")

import chip_planner
import planner
from test_planner import NEXT, exact, players, squad  # noqa: F401  (exact: tiny plans solve exactly)

WEEKS = 3
LAST = NEXT + WEEKS - 1


def _pool() -> pd.DataFrame:
    """A replacement for each of the squad's three injured starters (6 a week), and cheap 3-pointers a Free Hit
    can field in a week the squad blanks."""
    good = players(100, {"Defender": [6.0], "Midfielder": [6.0], "Forward": [6.0]}, WEEKS, price=4.0, club="R")
    cheap = players(200, {"Goalkeeper": [3.0], "Defender": [3.0] * 3, "Midfielder": [3.0] * 3,
                          "Forward": [3.0] * 2}, WEEKS, price=4.0, club="K")
    return pd.concat([good, cheap], ignore_index=True)


def _squad(blank_week: int | None = None, bench_week: int | None = None) -> pd.DataFrame:
    """Three injured starters (DEF 2, MID 7, FWD 12: 0 every week): a move is worth making every week. In
    blank_week most other starters score 0 (the Free Hit's week); in bench_week the bench scores 5 (the Bench
    Boost's)."""
    over = {pid: [0.0] * WEEKS for pid in (2, 7, 12)}
    if blank_week is not None:
        for pid in (3, 4, 8, 9, 13):
            over[pid] = [0.0 if NEXT + k == blank_week else 4.0 for k in range(WEEKS)]
    if bench_week is not None:
        for pid in (5, 10, 15):
            over[pid] = [5.0 if NEXT + k == bench_week else 1.0 for k in range(WEEKS)]
    return squad(WEEKS, over)


def _schedule(sq: pd.DataFrame, pool: pd.DataFrame, chips: dict[str, int], weeks: dict[str, int | None]) -> dict:
    """chip_planner's schedule with its real per-week values, the chips put in the given weeks (chip_planner
    picks them on today's squad, before the transfers; here deliberately not the plan's best)."""
    gws = list(range(NEXT, LAST + 1))
    values, picks = chip_planner.chip_values_by_gw(sq, pd.concat([sq, pool], ignore_index=True), gws, NEXT, 0.0)
    plan = [{"chip": c, "gw": weeks.get(c), "gain": values[c][weeks[c]]["gain"] if weeks.get(c) else 0.0,
             "detail": "", "expires_gw": chips[c], "hold_value": 0.0} for c in chips]
    return {"horizon": gws, "expires_gw": max(chips.values()), "plan": plan, "values": values,
            "free_hit": picks, "this_gw": None, "next_gw": NEXT, "must_use": True}


def _info(chips: dict[str, int]) -> dict:
    return {"available_chips": list(chips), "chip_expiry": dict(chips)}


def test_an_expiring_free_hit_is_played_in_its_best_week_and_that_weeks_move_waits_a_week():
    """The squad blanks next GW, so the Free Hit is best then; chip_planner had put it in GW NEXT+2. The plan wants
    a move every week; in the Free Hit week it makes none, and the move waits until the week after, with the
    free transfer kept (no +1 in a Free Hit week)."""
    sq, pool = _squad(blank_week=NEXT), _pool()
    chips = {"Free Hit": LAST}
    r = planner.plan_team(sq, pool, 0.0, 1, _info(chips), _schedule(sq, pool, chips, {"Free Hit": LAST}), NEXT)
    p = planner.best_plan(r)
    assert [w.chip for w in p.weeks] == ["Free Hit", None, None]
    assert p.weeks[0].moves == [] and p.weeks[1].moves                     # the move waits a week
    assert p.weeks[1].free_transfers == p.weeks[0].free_transfers == 1    # kept, no +1 for the Free Hit week
    line = planner.first_week_line(r, {})
    assert line.startswith("Play the Free Hit") and f"Planned moves in GW{NEXT + 1}:" in line
    # batch 1 (A2-02): the week's 2 moves with 1 free transfer cost a hit, and the line says so
    assert line.endswith("(your 1 free transfer carries over; 2 moves with 1 free transfer: \u22124 hit)")
    calls = planner.chip_calls(r, planner.chip_plan_after(_schedule(sq, pool, chips, {"Free Hit": LAST}), r),
                               planner.team_chips(_info(chips)))
    assert calls == [{"chip": "Free Hit", "call": f"Play GW{NEXT}", "reason": calls[0]["reason"]}]
    # its gain over the whole plan against the best plan without it, and why
    assert calls[0]["reason"].endswith(f"over {WEEKS} GWs (the GW{NEXT} moves wait a week)")
    assert r["chip_gain"]["Free Hit"]["pts"] > 0


def test_an_expiring_free_hit_and_bench_boost_take_one_week_each_and_the_best_total_wins():
    """The Free Hit is best in the blank week, the Bench Boost in the bench's week; chip_planner had them the
    other way round. Every placement re-solved by hand: the plan's is the best total."""
    sq, pool = _squad(blank_week=NEXT + 1, bench_week=LAST), _pool()
    chips = {"Free Hit": LAST, "Bench Boost": LAST}
    sched = _schedule(sq, pool, chips, {"Free Hit": LAST, "Bench Boost": NEXT + 1})
    r = planner.plan_team(sq, pool, 0.0, 1, _info(chips), sched, NEXT)
    p = planner.best_plan(r)
    played = {w.chip: w.gw for w in p.weeks if w.chip}
    assert played == {"Free Hit": NEXT + 1, "Bench Boost": LAST}
    best = max(planner.plan_weeks(sq, pool, 0.0, 1, chips, NEXT, horizon=WEEKS,
                                  chip_weeks={"Free Hit": f, "Bench Boost": b}, free_hit=sched["free_hit"],
                                  play=(("Free Hit", "Bench Boost"), 2)).objective
               for f, b in itertools.permutations(range(NEXT, LAST + 1), 2))
    assert p.objective == pytest.approx(best, abs=1e-6)


def test_an_expiring_chip_with_no_gaining_week_says_it_wont_gain_anything():
    """A squad no Free Hit can beat (nobody outside it scores): the Free Hit gains nothing in any week."""
    sq = squad(WEEKS)
    pool = players(100, {"Defender": [0.0], "Midfielder": [0.0], "Forward": [0.0]}, WEEKS, price=4.0)
    chips = {"Free Hit": LAST}
    sched = _schedule(sq, pool, chips, {"Free Hit": NEXT})
    r = planner.plan_team(sq, pool, 0.0, 1, _info(chips), sched, NEXT)
    assert all(w.chip is None for w in planner.best_plan(r).weeks)
    calls = planner.chip_calls(r, planner.chip_plan_after(sched, r), planner.team_chips(_info(chips)))
    # batch 1: an expiring chip can't be kept, so it's let expire, never "Hold"
    assert calls == [{"chip": "Free Hit", "call": "Let it expire",
                      "reason": f"Won't gain anything before it expires after GW{LAST}"}]
    assert not planner.gains_before_expiry(sched, "Free Hit", list(range(NEXT, LAST + 1)))


def _small_free_hit() -> tuple[pd.DataFrame, pd.DataFrame]:
    """A squad with nothing to fix, and a pool Defender 0.3 better than its 4.0 Defenders every week: the Free Hit
    gains +0.3 in each week, less than the free transfer its week doesn't add."""
    return squad(WEEKS), players(100, {"Defender": [4.3]}, WEEKS, price=4.0, club="R")


def test_a_small_expiring_free_hit_gain_is_let_expire():
    sq, pool = _small_free_hit()
    chips = {"Free Hit": LAST}
    sched = _schedule(sq, pool, chips, {"Free Hit": NEXT})
    assert planner.gains_before_expiry(sched, "Free Hit", list(range(NEXT, LAST + 1)))
    r = planner.plan_team(sq, pool, 0.0, 1, _info(chips), sched, NEXT)
    assert all(w.chip is None for w in planner.best_plan(r).weeks)
    assert r["let_expire"] == {"Free Hit": NEXT}
    # without it the plan makes its move in GW NEXT and ends with one more free transfer: 1.0 better on points plus
    # free transfers (planner.plan_value), past the 0.2 margin
    assert r["chip_gain"]["Free Hit"]["pts"] == pytest.approx(-1.0, abs=1e-6)
    after = planner.chip_plan_after(sched, r)
    assert planner.chip_calls(r, after, planner.team_chips(_info(chips))) == [
        {"chip": "Free Hit", "call": "Let it expire",
         "reason": f"+0.3 in GW{NEXT} doesn't cover the free transfer it costs: "
                   f"\u22121.0 over {WEEKS} GWs (the GW{NEXT} move waits a week)"}]     # a real minus (ui_html.signed)


def test_a_small_expiring_bench_boost_gain_is_still_played_when_the_free_hit_is_let_expire():
    """The bench scores 0.2 each (a Bench Boost gains under 1 point) and the Free Hit gains +0.3: the Free Hit is
    let expire, the Bench Boost (no free transfer lost) is still played."""
    sq = squad(WEEKS, {pid: [0.2] * WEEKS for pid in (2, 7, 12, 15)})
    pool = players(100, {"Defender": [4.3]}, WEEKS, price=4.0, club="R")
    chips = {"Free Hit": LAST, "Bench Boost": LAST}
    sched = _schedule(sq, pool, chips, {"Free Hit": NEXT, "Bench Boost": NEXT + 1})
    assert 0 < sched["values"]["Bench Boost"][NEXT]["gain"] < 1
    r = planner.plan_team(sq, pool, 0.0, 1, _info(chips), sched, NEXT)
    assert [w.chip for w in planner.best_plan(r).weeks].count("Bench Boost") == 1
    assert "Free Hit" not in [w.chip for w in planner.best_plan(r).weeks] and "Free Hit" in r["let_expire"]
    calls = {c["chip"]: c["call"] for c in planner.chip_calls(r, planner.chip_plan_after(sched, r),
                                                              planner.team_chips(_info(chips)))}
    assert calls["Free Hit"] == "Let it expire" and calls["Bench Boost"].startswith("Play GW")


def best_of(played: list[tuple], let_go: list[tuple] = ()):
    """pick_placement's best_of over (placement, objective, plan value) rows, as best_chip_placement gives it."""
    def of(chips):
        rows = played if chips is None else [r for r in [*played, *let_go] if not chips & r[0].keys()]
        top = max(rows, key=lambda r: r[1], default=None)
        return top and (top[0], top[2])
    return of


def test_totals_within_the_solvers_margin_still_play_the_chip():
    """Letting the Free Hit expire must beat playing it by more than 0.2 on points plus free transfers (the
    solver's margin), so the call doesn't flip between runs on noise. Each group is ranked by the solver's
    objective (as the placements are); the decision uses the plan value. (placement, objective, plan value)"""
    played = [({"Free Hit": NEXT + 1}, 110.0, 100.0), ({"Free Hit": NEXT}, 109.0, 100.5)]
    assert planner.EXPIRE_MARGIN == pytest.approx(0.2)
    for alt, picked in ((100.15, ({"Free Hit": NEXT + 1}, {})), (100.2, ({"Free Hit": NEXT + 1}, {})),
                        (100.25, ({}, {"Free Hit": NEXT + 1}))):
        assert planner.pick_placement(best_of(played, [({}, 111.0, alt)])) == picked
    # the objective doesn't decide: a let-go plan ahead on it but within 0.2 on plan value still plays the chip
    assert planner.pick_placement(best_of(played, [({}, 120.0, 100.1)])) == ({"Free Hit": NEXT + 1}, {})


def test_a_chip_that_doesnt_expire_within_the_plan_is_held_as_before(monkeypatch):
    """A Bench Boost good until GW38 is worth more held (chip_planner's hold value) than its small gain here: held,
    as before, and no placement is re-solved for it."""
    def no_search(*a, **k):
        raise AssertionError("a chip that doesn't expire within the plan is placed as before")
    monkeypatch.setattr(planner, "best_chip_placement", no_search)
    sq, pool = squad(WEEKS), _pool()
    chips = {"Bench Boost": 38}
    sched = _schedule(sq, pool, chips, {"Bench Boost": NEXT + 1})
    r = planner.plan_team(sq, pool, 0.0, 1, _info(chips), sched, NEXT)
    assert all(w.chip is None for w in planner.best_plan(r).weeks)
    after = planner.chip_plan_after(sched, r)
    assert after["plan"][0]["gw"] is None and after["plan"][0]["hold_value"] > 0
    assert planner.chip_calls(r, after, planner.team_chips(_info(chips)))[0]["reason"].startswith("No week beats +")
