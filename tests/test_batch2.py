"""Batch 2 (22 Dec 2026): what the AI Analyst is given, from the audit (docs/AUDIT_2026-12-22.md). Each test fails on the
code before the fix.

A7-02: every figure says what it covers; a Bench Boost week's bench is the plan's squad's; blanks and doubles listed.
A7-03: odds lines that can't be paired with the wrong club. A7-04: the Free Hit list in a later week.
A7-06: the plan's free transfers week by week. A7-07: only the listed calls are the app's. A7-08: how long to wait.
A10-05: a real minus in the quick question.
"""
import ast
import types
from datetime import datetime, timezone

import pandas as pd
import pytest

import fpl_phase7_analyst as an
import planner
import transfer_maths as tm
from conftest import ROOT
from test_chip_figures import _sold_bench_case
from test_planner import NEXT, players, squad

NOW = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)


def _plan(rows, expires=19, basis="plan"):
    return {"plan": rows, "expires_gw": expires, "basis": basis}


# ── A7-02: every figure with what it covers ──────────────────────────────────────────────────────────────────

def test_each_chip_figure_says_whether_it_is_one_week_or_the_plans_weeks():
    plan = _plan([
        {"chip": "Free Hit", "gw": 17, "gain": 5.8, "detail": "vs your best XI",
         "plan_gain": {"pts": 1.6, "why": "the GW17 move waits a week", "gws": 6}},
        {"chip": "Triple Captain", "gw": 18, "gain": 6.1, "detail": "Haaland vs FUL"},
        {"chip": "Bench Boost", "gw": 19, "gain": 13.8, "detail": "Raya, Van Hecke, Belloumi, Kostoulas"},
        {"chip": "Wildcard", "gw": None, "hold_value": 0.0,
         "let_expire": {"gw": 18, "plan": {"pts": -1.2, "why": "", "gws": 6}}}])
    txt = an.label_spans(an.build_chips_context(plan, 6), 17)
    assert txt.startswith("(they expire after GW19 and can't be carried over) ")
    assert ("Free Hit GW17: +5.8 pts this week (GW17 only) (vs your best XI); +1.6 over 6 GWs (GW17\u201322) "
            "(the GW17 move waits a week) against the best plan without it") in txt
    assert "Triple Captain GW18: +6.1 pts this week (GW18 only); the captain that week: Haaland vs FUL" in txt
    assert "Bench Boost GW19: +13.8 pts this week (GW19 only)" in txt
    # each bench player with his club from the app's data: the AI guessed clubs ("Kostoulas (Everton)")
    with_clubs = an.build_chips_context(plan, 6, {"Raya": "ARS", "Kostoulas": "BHA"})
    assert "(GW19, from the plan's squad that week): Raya (ARS), Van Hecke, Belloumi, Kostoulas (BHA)" in with_clubs
    # batch 3: a chip the plan doesn't play is still yours until it expires (the AI read "let it expire" as gone)
    assert ("Wildcard: still yours until it expires after GW19. The plan doesn't play it, because its best week, "
            "GW18, scores -1.2 over 6 GWs (GW17\u201322) against not playing it.") in txt


def test_the_whole_context_labels_its_spans_and_todays_xi_as_one_week(monkeypatch):
    sq = squad(1).assign(start_gw17=1.0)
    xi = tm.pick_xi(sq)
    ctx, _ = an.assemble_context("Should I roll?", sq, sq, xi, 0.0, 1, [], 16, {}, {}, None,
                                 chip_plan="BB GW19 +13.8 over 6 GWs", calls={"transfer": "ROLL",
                                                                              "why": "Beats using by 1.2 pts over 6 GWs."})
    assert "over 6 GWs (GW17\u201322)" in ctx and "over 6 GWs." not in ctx
    assert "Today's XI" in ctx and "this week (GW17 only)" in ctx
    assert "a Bench Boost week's bench is in the calls" in ctx


def test_a_bench_boost_weeks_bench_is_the_plans_squad_then_not_todays():
    """Today's bench DEF (P7) is sold next GW; the Bench Boost is the GW after (test_chip_figures' case). The AI
    quoted today's bench (Evanilson, sold by the plan) for 5558831's GW18 Bench Boost."""
    sq, pool, plan, chip_plan = _sold_bench_case()
    after = planner.chip_plan_after(chip_plan, {"call": "roll", "roll": plan, "use": None}, sq, pool, 0.0)
    txt = an.build_chips_context(after, 3)
    bench = txt.split(f"the bench in the Bench Boost week (GW{NEXT + 1}, from the plan's squad that week): ")[1]
    bench = bench.split(" \u00b7 ")[0]
    assert "P7" not in bench and len(bench.split(", ")) == 4
    row = next(r for r in after["plan"] if r["chip"] == "Bench Boost")
    assert bench == row["detail"]                    # the figure Chips' Bench Boost table shows


def test_blank_and_double_gws_for_the_squad_that_plays_or_none():
    a = pd.DataFrame({"player_name": ["Saka", "Haaland"], "gw17_opponent": ["CRY", "NEW"],
                      "gw18_opponent": ["BLANK", "FUL & EVE"]})
    txt = an.build_blank_double_context([(17, a), (18, a), (22, a)])     # GW22: no fixture column, not claimed
    assert txt.splitlines() == ["=== BLANK AND DOUBLE GWS (app), the squad that plays each GW, GW17\u201318 ===",
                                "GW18: no game: Saka; two games: Haaland"]
    none = an.build_blank_double_context([(17, a.assign(gw18_opponent="ARS")), (18, a.assign(gw18_opponent="ARS"))])
    assert none.endswith("None in GW17\u201318: every player of the squad that plays has one game a GW.")
    assert "Mention a blank or double gameweek only if BLANK AND DOUBLE GWS lists it" in an.SYSTEM_PROMPT


# ── A7-03: odds ──────────────────────────────────────────────────────────────────────────────────────────────

ODDS = {"fetched_at": "2026-12-22T09:00:00Z", "next_gw": 17,
        "fixtures": [{"team_h": 2, "team_a": 11, "p_home": 0.42, "p_draw": 0.28, "p_away": 0.30,
                      "source": "football-data"}]}
NAMES = {2: "Aston Villa", 11: "Leeds"}


def test_each_odds_figure_sits_next_to_its_club_and_venue():
    txt, src = an.build_odds_context(ODDS, {11}, NAMES, NOW)
    assert txt.splitlines()[1] == "Aston Villa (home) to win: 42% \u00b7 draw: 28% \u00b7 Leeds (away) to win: 30%"
    assert an.club_odds_text(ODDS, 11, NAMES) == "his team's chance to win: 30% (Leeds, away at Aston Villa; draw 28%)"
    assert an.club_odds_text(ODDS, 2, NAMES) == "his team's chance to win: 42% (Aston Villa, home to Leeds; draw 28%)"
    assert an.club_odds_text(ODDS, 99, NAMES) == ""


def test_a_players_line_carries_his_clubs_chance_and_its_source():
    row = pd.Series({"player_id": 5, "player_name": "Calvert-Lewin", "team_name": "Leeds", "position": "Forward",
                     "price": 6.0, "expected_pts": 4.0, "gw17_opponent": "AVL", "gw17_home": 0})
    _, src = an.build_odds_context(ODDS, {11}, NAMES, NOW)
    txt, used = an.build_player_context(row, {"id": 5, "team": 11}, {}, 16, NOW, False,
                                        an.club_odds_text(ODDS, 11, NAMES), src)
    assert "Bookmakers, GW17: his team's chance to win: 30% (Leeds, away at Aston Villa; draw 28%)" in txt
    assert src in used


# ── A7-04: the Free Hit list in whichever week it's planned ──────────────────────────────────────────────────

def _dashboard_function(name: str, **ns):
    src = (ROOT / "fpl_dashboard.py").read_text(encoding="utf-8")
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module([fn], []), "fpl_dashboard.py", "exec"), ns)
    return ns[name]


def test_the_ai_gets_the_free_hit_list_for_a_later_week():
    asked = []

    def free_hit_squad(gw, plan):
        asked.append(gw)
        return types.SimpleNamespace(squad=pd.DataFrame()), {"total": 60.0}, [{"slot": "XI", "name": "Haaland"}]
    pick = _dashboard_function("analyst_free_hit", free_hit_squad=free_hit_squad, planner=planner)
    week_plan = {"call": "roll", "roll": object()}
    chip_plan = {"plan": [{"chip": "Bench Boost", "gw": 17}, {"chip": "Free Hit", "gw": 19}]}
    fh, _ = pick(week_plan, chip_plan)
    assert asked == [19] and fh["gw"] == 19 and fh["rows"][0]["name"] == "Haaland"     # GW19, with GW17 next
    assert pick(week_plan, {"plan": [{"chip": "Free Hit", "gw": None}]}) == (None, None)


# ── A7-06, A7-07, A7-08, A10-05 ─────────────────────────────────────────────────────────────────────────────

def test_the_ai_gets_the_plans_free_transfers_week_by_week():
    rows = [{"GW": 17, "Chip": "", "Moves": "A \u2192 B", "Free transfers": 1, "Hit": "", "Points": 52.4,
             "Captain": "Haaland"},
            {"GW": 18, "Chip": "Wildcard", "Moves": "C \u2192 D, E \u2192 F", "Free transfers": 1, "Hit": "",
             "Points": 60.0, "Captain": "Salah"}]
    txt = an.build_week_context(rows)
    assert "GW17: A \u2192 B | free transfers before the moves: 1 | hit: none | 52.4 pts this week (GW17 only)" in txt
    assert "GW18 Wildcard: 2 changes | free transfers before the moves: 1" in txt


def test_only_the_listed_calls_are_the_apps():
    assert "Call something \"the app's call\" only if THE APP'S CALLS lists it" in an.SYSTEM_PROMPT


def test_the_busy_line_says_how_long_to_wait_when_groq_says():
    assert an.busy_text(17.2) == "The AI is busy right now \u2013 try again in 20 seconds"
    assert an.busy_text(None) == an.BUSY and an.busy_text(600) == an.BUSY


def test_the_quick_question_has_a_real_minus():
    assert "Is it worth taking a \u22124 hit this week?" in an.QUICK_QUESTIONS
    assert an.detect_question_intent("Is it worth taking a \u22124 hit this week?")["about_transfer"]
    assert tm.recommendation(0.0, 0, None, False, None) == (     # batch 4 (A14-10): today's page name
        "NO FREE TRANSFERS", ["No free transfers left: any move costs a \u22124 hit (see Moves worth a hit on "
                              "Transfers)."])
