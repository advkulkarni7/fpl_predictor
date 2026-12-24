"""One figure per chip and GW (I-CH-1/2): chip_planner's per-GW formula, on the plan's squad once the
6-GW plan exists, on today's squad before; bench upgrades on the plan's squad for the Bench Boost week."""
from conftest import goto
import pandas as pd
import pytest

pytest.importorskip("highspy")

import chip_planner
import planner
import transfer_maths as tm
from test_planner import NEXT, players, squad


def _week(gw, squad_ids, moves=(), chip=None):
    return planner.Week(gw, chip, list(moves), 1, 0, 50.0, [], 1, list(squad_ids))


def _sold_bench_case():
    """Today's bench DEF (id 7, 1 pt) is sold in NEXT for id 100 (3 pts); the bench GK (id 2) scores 2
    in NEXT + 1, so the schedule puts the Bench Boost there."""
    sq = squad(3, {2: [1.0, 2.0, 1.0]})
    pool = players(100, {"Defender": [3.0, 9.0]}, 3, price=5.0)
    ids0 = list(sq["player_id"])
    ids1 = [100 if i == 7 else i for i in ids0]
    plan = planner.Plan([_week(NEXT, ids1, [(7, 100)]), _week(NEXT + 1, ids1, chip="Bench Boost"),
                         _week(NEXT + 2, ids1)], 100.0, 100.0, 1)
    chip_plan = chip_planner.plan_chips(sq, pd.concat([sq, pool]), {"available_chips": ["Bench Boost"],
                                        "chip_expiry": {"Bench Boost": NEXT + 2}}, NEXT - 1, 0.0)
    return sq, pool, plan, chip_plan


def test_gw_chip_values_match_the_schedule_on_todays_squad():
    """chip_values_by_gw is gw_chip_values on today's squad: the weeks the schedule picks don't change."""
    sq, pool, _, chip_plan = _sold_bench_case()
    for gw in chip_plan["horizon"]:
        best = chip_plan["values"]["Free Hit"][gw]["best"]
        again = chip_planner.gw_chip_values(sq, gw, NEXT, best)
        assert {c: v["gain"] for c, v in again.items()} == {c: chip_plan["values"][c][gw]["gain"] for c in again}
    assert chip_plan["values"]["Bench Boost"][NEXT]["gain"] == 4.0          # GK2 + DEF + MID + FWD at 1 pt


def test_plan_squad_at_follows_the_plans_moves_and_bank():
    sq, pool, plan, _ = _sold_bench_case()
    at, bank = planner.plan_squad_at(plan, NEXT + 1, sq, pool, 0.5)
    assert set(at["player_id"]) == set(plan.weeks[1].squad)
    assert 7 not in set(at["player_id"]) and 100 in set(at["player_id"])
    assert bank == pytest.approx(0.5)                                     # sold at 5.0, bought at 5.0
    assert float(at.loc[at["player_id"] == 100, "sell_price"].iloc[0]) == 5.0
    at0, bank0 = planner.plan_squad_at(None, NEXT, sq, pool, 0.5)         # no plan: today's squad
    assert set(at0["player_id"]) == set(sq["player_id"]) and bank0 == 0.5


def test_chip_figures_use_the_plans_squad_once_the_plan_exists():
    sq, pool, plan, chip_plan = _sold_bench_case()
    result = {"use": plan, "roll": None, "call": "use"}
    after = planner.chip_plan_after(chip_plan, result, sq, pool, 0.0)
    bb = after["values"]["Bench Boost"][NEXT + 1]["gain"]
    assert bb == 7.0                                                       # bench GK 2 + DEF 3 + MID 1 + FWD 1
    assert chip_plan["values"]["Bench Boost"][NEXT + 1]["gain"] == 5.0     # today's bench (the input isn't changed)
    row = next(r for r in after["plan"] if r["chip"] == "Bench Boost")
    assert row["gw"] == NEXT + 1 and row["gain"] == bb                     # the week is kept, the figure restated
    assert after["basis"] == "plan" and planner.chip_basis_text(after) == "with the plan's squad"
    assert planner.chip_basis_text(chip_plan) == "with today's squad"
    calls = {r["chip"]: r for r in planner.chip_calls(result, after, {"Bench Boost": NEXT + 2})}
    assert calls["Bench Boost"]["reason"] == f"+{bb:.1f} pts"             # Use Chips shows the same figure


def test_the_triple_captain_figure_follows_the_plans_captain(monkeypatch):
    """Next GW the plan captains by Cap EV (as Home does): the Triple Captain figure names him and counts
    his points, not the top scorer's (Phase 3 audit: Use Chips once named a different captain than Home)."""
    from test_planner import plan
    monkeypatch.setattr(planner, "GAP_ABS", 1e-6)
    sq = squad(2, {13: [6.0, 6.0], 14: [5.9, 5.9]})                 # two forwards: 6.0 vs 5.9 xPts
    sq["captain_ev"] = 2 * sq["expected_pts"]
    sq.loc[sq.player_id == 14, "captain_ev"] = 13.0                 # the 5.9 has the higher ceiling
    pool = players(100, {"Defender": [0.0]}, 2)
    roll = plan(sq, pool, weeks=2, week1="roll")
    chip_plan = chip_planner.plan_chips(sq, pd.concat([sq, pool]), {"available_chips": ["Triple Captain"],
                                        "chip_expiry": {"Triple Captain": NEXT + 1}}, NEXT - 1, 0.0)
    assert chip_plan["values"]["Triple Captain"][NEXT]["detail"] == "P13"        # the schedule: top scorer
    after = planner.chip_plan_after(chip_plan, {"use": None, "roll": roll, "call": "roll"}, sq, pool, 0.0)
    tc = after["values"]["Triple Captain"]
    assert (tc[NEXT]["detail"], tc[NEXT]["gain"]) == ("P14", 5.9)                # the plan's (Home's) captain
    assert tc[NEXT + 1]["detail"] == "P13"                                       # later weeks: by points


def test_without_a_plan_the_schedule_is_unchanged_and_says_today():
    sq, pool, _, chip_plan = _sold_bench_case()
    after = planner.chip_plan_after(chip_plan, None, sq, pool, 0.0)
    assert after["values"] == chip_plan["values"] and planner.chip_basis_text(after) == "with today's squad"


@pytest.mark.smoke
def test_one_chip_figure_on_my_squad_use_chips_home_and_the_ai_context(monkeypatch):
    """The live team's planned chips: each figure is the same on every page once the plan is made."""
    import html
    import re

    from streamlit.testing.v1 import AppTest

    import fpl_phase7_analyst as p7
    from conftest import ROOT, TEAM_ID
    seen = {}
    monkeypatch.setattr(p7, "analyst_status", lambda: {"llm_ready": True})
    monkeypatch.setattr(p7, "run_analyst", lambda **kw: seen.update(kw) or
                        {"answer": "ok", "sources": [], "busy": False})
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True

    def page(name):
        goto(at, name)
        at.run()
        assert not at.exception, [str(e.value) for e in at.exception]
        return html.unescape(" ".join(str(m.value) for m in at.markdown))

    page("Transfer Planner")                                        # makes the plan
    page("Use Chips")
    calls = next((f.value for f in at.dataframe if "Call" in f.value.columns), None)
    if calls is None:
        pytest.skip("the live team has no chips left")
    use_chips = {r["Chip"]: (int(r["Call"][7:]), r["Why"].split(" pts")[0]) for _, r in calls.iterrows()
                 if r["Call"].startswith("Play GW") and r["Chip"] != "Wildcard"}
    # an expiring Free Hit's gain over the whole plan (planner.plan_gain_text), after the week's figure on Chips
    plan_fig = {r["Chip"]: m.group(1) for _, r in calls.iterrows()
                if (m := re.search(r"([+-]\d+\.\d over \d+ GWs(?: \([^)]*\))?)", r["Why"]))}
    if not use_chips:
        pytest.skip("no Free Hit, Bench Boost or Triple Captain week planned")
    bb_table = next((f.value for f in at.dataframe if "Bench pts" in f.value.columns), None)
    if "Bench Boost" in use_chips and bb_table is not None:
        row = bb_table[bb_table["GW"] == use_chips["Bench Boost"][0]].iloc[0]
        assert f"{row['Bench pts']:+.1f}" == use_chips["Bench Boost"][1]
    page("My Squad")
    table = next(f.value for f in at.dataframe if "Planned" in f.value.columns and "Expires" in f.value.columns)
    for chip, (gw, gain) in use_chips.items():
        cell = table.loc[table["Chip"] == chip, f"GW{gw}"].iloc[0]
        assert cell == f"\u25b6 {gain}", (chip, cell, gain)                         # My Squad = Use Chips
    home = re.sub(r"<[^>]+>", " ", page("Home")).replace("\u00a0", " ")     # ui_html.nowrap_units' spaces
    home = re.sub(r" {2,}", " ", home)       # a phone-only part of a line is a span inside it (ui_html.CardLine)
    for chip, fig in plan_fig.items():                                          # Home = Use Chips: the plan figure
        assert fig in home, (chip, fig)
    shown = re.search(r"(FH|BB|TC)(?: GW(\d+))? ([+-]\d+\.\d) pts", re.sub(r"PLAY (FH|BB|TC)", r"\1", home))
    short = {"Free Hit": "FH", "Bench Boost": "BB", "Triple Captain": "TC"}
    if shown:
        chip = next(c for c, s in short.items() if s == shown.group(1))
        assert shown.group(3) == use_chips[chip][1], (shown.group(0), use_chips)     # Home = Use Chips
    at.session_state["_pending_ai_question"] = "Which chip should I play?"
    page("AI Analyst")
    for chip, (gw, gain) in use_chips.items():     # batch 2: each figure with its span (audit A7-02)
        assert f"{chip} GW{gw}: {gain} pts this week (GW{gw} only)" in seen["chip_plan"], (seen["chip_plan"], chip)
        if chip in plan_fig:
            assert f"{plan_fig[chip]} against the best plan without it" in seen["chip_plan"], (seen["chip_plan"], chip)
    if "Bench Boost" in use_chips:
        assert f"the bench in the Bench Boost week (GW{use_chips['Bench Boost'][0]}, from the plan's squad that week): " \
            in seen["chip_plan"]


def test_a_player_the_plan_sells_never_appears_in_bench_upgrades():
    sq, pool, plan, _ = _sold_bench_case()
    at, bank = planner.plan_squad_at(plan, NEXT + 1, sq, pool, 0.0)
    ups = planner.bench_upgrades(at, pool, bank, f"proj_gw{NEXT + 1}")
    assert ups and all(u["out_id"] != 7 for u in ups)
    assert all(u["in_id"] not in set(at["player_id"]) for u in ups)
    # on today's squad the sold player is the top upgrade: the bug this fixes
    assert planner.bench_upgrades(sq, pool, 0.0, f"proj_gw{NEXT + 1}")[0]["out_id"] == 7


def test_a_free_hit_is_measured_against_the_squad_going_into_its_week():
    """A Free Hit replaces that week's transfers: next GW its "your XI" is today's squad as it stands, the header's
    projection (chip_planner.xi_projection), not the squad after the plan's move; the Bench Boost keeps the move."""
    sq = squad(3, {2: [1.0, 2.0, 1.0]})
    pool = players(100, {"Defender": [9.0, 3.0]}, 3, price=5.0)    # bought for next GW, where he scores 9
    ids1 = [100 if i == 7 else i for i in sq["player_id"]]
    plan = planner.Plan([_week(NEXT, ids1, [(7, 100)]), _week(NEXT + 1, ids1), _week(NEXT + 2, ids1)], 100.0, 100.0, 1)
    chip_plan = chip_planner.plan_chips(sq, pd.concat([sq, pool]), {"available_chips": ["Bench Boost"],
                                        "chip_expiry": {"Bench Boost": NEXT + 2}}, NEXT - 1, 0.0)
    after = planner.chip_plan_after(chip_plan, {"use": plan, "roll": None, "call": "use"}, sq, pool, 0.0)
    best = chip_plan["values"]["Free Hit"][NEXT]["best"]
    moved, _ = planner.plan_squad_at(plan, NEXT, sq, pool, 0.0)
    fh = after["values"]["Free Hit"][NEXT]
    assert chip_planner.gw_chip_values(moved, NEXT, NEXT, best)["Free Hit"]["own"] != fh["own"]   # the move counts
    assert fh == chip_planner.gw_chip_values(sq, NEXT, NEXT, best)["Free Hit"]
    assert chip_planner.xi_shown(fh) == chip_planner.xi_projection(sq, NEXT, NEXT, best)          # the header's figure
    bb = chip_planner.gw_chip_values(moved, NEXT, NEXT, best, plan.weeks[0].captain)["Bench Boost"]
    assert after["values"]["Bench Boost"][NEXT] == bb                                              # after the move
