"""Step D (20 Dec 2026): Transfers. The call once, as on Home; the plans the planner solved as cards with their 6-GW
totals and gaps; close calls within the planner's near-tie margin; "why this transfer"; the plan week by week; the
Plan a transfer panel from Home. Each test fails on the code before step D."""
import html
import re

import pandas as pd
import pytest

import planner
import transfer_maths as tm
import transfer_view as tv
import ui_html
from conftest import ROOT, TEAM_ID, goto

NAMES = {1: "Saka", 2: "Palmer", 3: "Isak", 4: "Thiago", 5: "Konsa", 6: "Gabriel"}


def week(gw, moves=(), hit=0, chip=None, points=50.0, captain=3):
    return planner.Week(gw=gw, chip=chip, moves=list(moves), free_transfers=1, hit=hit, points=points, xi=[],
                        captain=captain, squad=[])


def plan(total, first_moves=(), hit=0, chip=None, later_wc=None):
    weeks = [week(17, first_moves, hit, chip)] + [week(g, chip="Wildcard" if g == later_wc else None) for g in range(18, 23)]
    return planner.Plan(weeks=weeks, total=total, objective=total, ft_end=1)


# ── the plan cards ─────────────────────────────────────────────────────────────────────────────────

def test_one_card_per_plan_the_chosen_first_with_gaps_that_add_up_as_shown():
    use, roll = plan(330.04, [(1, 2)]), plan(328.86)
    cards = tv.plan_cards({"call": "use", "use": use, "roll": roll, "hit": None, "wildcard": None, "wc_later": None},
                          NAMES)
    assert [c.title for c in cards] == ["Use now", "Roll"] and cards[0].chosen and not cards[1].chosen
    assert (cards[0].total, cards[1].total) == (330.0, 328.9)
    assert cards[1].gap == -1.1                              # 328.9 - 330.0 as shown (unrounded: -1.18)
    assert cards[0].first_line == "GW17: Saka \u2192 Palmer." and cards[1].first_line == "No moves in GW17 (roll)"


def test_the_called_hit_plan_is_one_card_and_a_turned_down_hit_says_why():
    use = plan(331.0, [(1, 2), (3, 4)], hit=4)
    one = tv.plan_cards({"call": "use", "use": use, "roll": plan(329.0), "hit": use, "hit_close": False}, NAMES)
    assert [c.title for c in one] == ["Use now (\u22124 hit)", "Roll"]
    hit = plan(330.0, [(1, 2), (3, 4)], hit=4)
    two = tv.plan_cards({"call": "roll", "roll": plan(329.0), "use": plan(329.5, [(1, 2)]), "hit": hit,
                         "hit_close": True, "margin": 2.0}, NAMES)
    by = {c.key: c for c in two}
    assert two[0].key == "roll" and by["hit"].title == "With a \u22124 hit" and by["hit"].gap == 1.0
    assert "2 pts a hit must gain" in by["hit"].note
    assert "keeps more for later" in by["use"].note                  # more points, not chosen, no hit
    # a hit plan the margin didn't come close to isn't shown
    assert "hit" not in {c.key for c in tv.plan_cards({"call": "roll", "roll": plan(329.0), "hit": hit,
                                                       "hit_close": False}, NAMES)}


def test_wildcard_and_free_hit_plans_say_what_they_play():
    later = plan(328.0, [(1, 2)], later_wc=19)
    cards = tv.plan_cards({"call": "wildcard", "wildcard": plan(330.0, chip="Wildcard"), "wc_later": later,
                           "roll": plan(329.0)}, NAMES)
    assert [c.title for c in cards] == ["Wildcard now", "Roll", "Wildcard in GW19"]
    fh = tv.plan_cards({"call": "roll", "roll": plan(344.8, chip="Free Hit")}, NAMES)
    assert fh[0].title == "Free Hit now" and "Free Hit" in fh[0].first_line


def test_the_weeks_shown_are_the_plan_asked_for_else_the_chosen_one():
    use, roll = plan(330.0, [(1, 2)]), plan(329.0)
    res = {"call": "use", "use": use, "roll": roll}
    assert tv.shown_plan(res, None) == ("use", use) and tv.shown_plan(res, "roll") == ("roll", roll)
    assert tv.shown_plan(res, "wildcard") == ("use", use) and tv.shown_plan(None, "roll") == (None, None)


def test_next_weeks_moves_none_for_a_roll_a_wildcard_or_a_free_hit():
    assert tv.week_moves(plan(1.0, [(1, 2)])) == [(1, 2)]
    assert tv.week_moves(plan(1.0)) == [] and tv.week_moves(None) == []
    assert tv.week_moves(plan(1.0, [(1, 2)], chip="Wildcard")) == [] and tv.week_moves(plan(1.0, chip="Free Hit")) == []


# ── the call card's lines ──────────────────────────────────────────────────────────────────────────

def test_the_call_card_drops_the_move_line_and_the_totals_the_plan_cards_show():
    reasons = ["Beats rolling by 1.1 pts over 6 GWs.", "Use now: 330.0 pts over 6 GWs \u00b7 Roll: 328.9 pts over 6 GWs",
               "GW17: Saka \u2192 Palmer.", "Close: the \u22124 hit gains 0.6 pts, under the 2 pts a hit must gain."]
    assert tv.card_lines(reasons, "GW17: Saka \u2192 Palmer.") == [reasons[0], reasons[3]]


# ── close calls ────────────────────────────────────────────────────────────────────────────────────

def _singles():
    return pd.DataFrame([
        {"out_id": 3, "in_id": 4, "in_price": 7.5, "cost": 0.2, "gain_horizon": 6.0},   # the plan's pick
        {"out_id": 3, "in_id": 7, "in_price": 6.8, "cost": -0.5, "gain_horizon": 6.0},  # same points, cheaper
        {"out_id": 3, "in_id": 8, "in_price": 7.6, "cost": 0.3, "gain_horizon": 5.7},   # 0.3 behind, a bit dearer
        {"out_id": 3, "in_id": 9, "in_price": 7.4, "cost": 0.1, "gain_horizon": 5.4},   # 0.6 behind: not close
        {"out_id": 3, "in_id": 10, "in_price": 9.0, "cost": 1.7, "gain_horizon": 6.2},  # close, the money can't buy him
    ])


def test_close_calls_are_within_the_near_tie_margin_and_bought_with_the_same_money():
    calls = tv.close_calls(_singles(), [(3, 4)], bank_left=0.5)
    assert [(c["alt"], c["pts_gap"], c["price_gap"]) for c in calls] == [(7, 0.0, -0.7), (8, -0.3, 0.1)]
    assert planner.NEAR_TIE_PTS == 0.5
    assert [c["alt"] for c in tv.close_calls(_singles(), [(3, 4)], bank_left=2.0, per_move=5)] == [7, 10, 8]  # now affordable
    assert tv.close_calls(_singles(), [(5, 6)], bank_left=1.0) == []                         # pick not listed


def test_the_close_call_line_says_who_and_the_price_difference():
    assert ui_html.close_call_text("Jackson", "Calvert-Lewin", 0.0, -0.7) == (
        "Jackson or Calvert-Lewin: the same projected points over 6 GWs; Calvert-Lewin is \u00a30.7M cheaper.")
    assert ui_html.close_call_text("A", "B", -0.3, 0.1) == "A or B: B 0.3\u00a0pts behind over 6\u00a0GWs; B is \u00a30.1M more expensive."
    assert ui_html.close_call_text("A", "B", 0.2, 0.0).endswith("ahead over 6\u00a0GWs; the same price.")


def test_money_for_moves_is_the_bank_left_and_what_other_moves_free():
    squad = pd.DataFrame({"player_id": [1, 3], "sell_price": [10.0, 7.0], "price": [10.4, 7.0]})
    pool = pd.DataFrame({"player_id": [2, 4], "price": [8.5, 8.9]})
    left, freed = tv.money_for_moves([(1, 2), (3, 4)], squad, pool, bank=0.5)
    assert left == 0.1 and freed == 1.5       # 0.5 - (-1.5 + 1.9); selling 1 for 2 frees 1.5 for the other move


# ── why this transfer ──────────────────────────────────────────────────────────────────────────────

def test_why_rows_give_each_gw_its_fixture_and_points_with_blanks_as_zero():
    row = pd.Series({"team_id": 1, "expected_pts": 4.26, "proj_gw18": 3.0, "proj_gw19": float("nan")})
    fixtures = [{"event": 17, "team_h": 1, "team_a": 2, "team_h_difficulty": 2, "team_a_difficulty": 4},
                {"event": 19, "team_h": 3, "team_a": 1, "team_h_difficulty": 3, "team_a_difficulty": 3}]
    rows = tv.why_rows(row, {17: "expected_pts", 18: "proj_gw18", 19: "proj_gw19"}, fixtures, {2: "CHE", 3: "ARS"})
    # batch 4 (audit A4-04): the points unrounded (why_html rounds each week, and the total once)
    assert rows == [{"gw": 17, "fixture": "CHE (H)", "pts": 4.26}, {"gw": 18, "fixture": "No game", "pts": 3.0},
                    {"gw": 19, "fixture": "ARS (A)", "pts": 0.0}]


def test_why_html_totals_add_up_as_shown():
    o = [{"gw": 17, "fixture": "CHE (H)", "pts": 4.3}, {"gw": 18, "fixture": "No game", "pts": 0.0}]
    i = [{"gw": 17, "fixture": "ARS (A)", "pts": 5.1}, {"gw": 18, "fixture": "LIV (H)", "pts": 3.9}]
    h = ui_html.why_html(("<svg></svg>", "Saka", "Starts 90% next GW"), ("<svg></svg>", "Palmer", "Starts 85% next GW"), o, i)
    assert "CHE (H) <b>4.3</b>" in h and "No game <b>0.0</b>" in h and "<b>4.3</b></td><td><b>9.0</b>" in h
    # batch 4 (audit A4-04): the total's row has an ⓘ (a total is the unrounded weeks', rounded once)
    assert ">2\u00a0GWs\u00a0&#9432;<" in h and "Starts 85% next GW" in h and "\n" not in h


# ── renderers ──────────────────────────────────────────────────────────────────────────────────────

def test_plan_cards_say_chosen_or_the_gap_never_minus_zero():
    assert "fl-chosen'>Chosen<" in ui_html.plan_card_html("Use now", "GW17: Saka \u2192 Palmer.", 330.0, 0.0, True)
    level = ui_html.plan_card_html("Use now", "x", 330.0, 0.0, False)
    assert "level with the chosen plan" in level and "0.0\u00a0pts vs" not in level
    gap = ui_html.plan_card_html("With a \u22124 hit", "x", 331.0, 1.0, False, "Under the 2 pts a hit must gain")
    assert "+1.0\u00a0pts vs the chosen plan" in gap and "title='Under the 2 pts a hit must gain'" in gap
    assert "330.0\u00a0pts" in level and "over 6\u00a0GWs, hits taken off" in level


def test_the_week_by_week_table_wraps_and_leaves_empty_fields_out_on_a_phone():
    rows = planner.week_rows(plan(330.0, [(1, 2), (3, 4)], hit=4), NAMES)
    h = ui_html.week_plan_html(rows)
    assert "<th scope='row'>GW17</th>" in h and "Saka \u2192 Palmer, Isak \u2192 Thiago" in h
    assert "<td data-k='Hit'>\u22124</td>" in h and "<td data-k='Chip' class='fl-empty'></td>" in h
    assert "<td data-k='Points'>50.0</td>" in h and h.count("<tr>") == 7     # a head row and 6 GWs


# ── the page (AppTest) ─────────────────────────────────────────────────────────────────────────────

def _app():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.query_params["team_id"] = str(TEAM_ID)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    return at


def _md(at) -> str:
    return html.unescape(" ".join(str(m.value) for m in at.markdown if "<style" not in str(m.value)))   # the page, not its CSS


@pytest.mark.smoke
def test_transfers_shows_the_call_once_the_plans_and_the_weeks_in_the_new_style():
    at = _app()
    goto(at, "Transfer Planner")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    raw = _md(at)
    calls = re.findall(r"kpi-label'>Transfer</div><div class='home-decision-value'[^>]*>([^<]*)<", raw)
    assert len(calls) == 1, calls                                            # the call once
    for old in ("Transfer Decision", "RECOMMENDED", "PTS NEXT GW", "TRANSFER OUT", "FOCUSED TRANSFER", "letter-spacing"):
        assert old not in raw, old
    assert not [r for r in at.radio if r.key == "tp_week_plan"] and not at.tabs   # no one-option radio, no tabs
    assert f"The plans over the next {planner.HORIZON} GWs" in raw and "Chosen" in raw
    assert "class='fl-weeks'" in raw and "Week by week:" in raw
    assert " 5 GW" not in raw and "5GW" not in raw                           # one horizon: the plan's 6 GWs


@pytest.mark.smoke
def test_plan_a_transfer_from_home_shows_the_panel_and_why_for_the_pick():
    at = _app()
    at.run()
    player = next(b for b in at.button if (b.key or "").startswith("fl_pl_"))
    player.click().run()
    at.button(key=f"fl_plan_{player.key[6:]}").click().run()
    assert not at.exception, [str(e.value) for e in at.exception]
    goto(at, "Transfer Planner")       # AppTest's switch_page lasts one run; a browser stays on Transfers
    at.run()
    raw = _md(at)
    assert "Plan a transfer, from Home" in raw and "The best replacements" in raw
    sel = [b for b in at.button if (b.key or "").startswith("focus_sel_")]
    if sel:                                                                  # a replacement fits: pick it
        sel[0].click().run()
        assert not at.exception, [str(e.value) for e in at.exception]
        raw = _md(at)
        out_name, in_name = at.session_state["transfer_focus_player"], at.session_state["confirmed_transfer_in"]
        why = raw[raw.index("Why this transfer"):]
        assert out_name in why and in_name in why and f"{planner.HORIZON}\u00a0GWs" in why
    at.button(key="clear_transfer_focus").click().run()
    assert "transfer_focus_player" not in at.session_state
    assert "Plan a transfer, from Home" not in _md(at)
