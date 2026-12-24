"""Batch 1 (22 Dec 2026), from the audit (docs/AUDIT_2026-12-22.md): each test fails on the code before the fix.

1. A2-01, A7-01: the first-half Wildcard is weighed with the other expiring chips, its figure shown, never "keep it".
2. A2-03, A7-05: in a Free Hit or Wildcard week the captain comes from the squad that plays.
3. A2-04: the week-by-week free transfers are FPL's count, the planner's own.
4. A2-02: a week whose moves are more than its free transfers says so, with the hit.
5. A3-01: the latest GW's season total is FPL's entry total.
6. A6-01, A6-02, A6-03: one team-ID parser for the URL and the inputs; an unknown player in the link says so.
7. A14-03: the next fixtures' difficulty as the Fixtures grid shows it.
"""
import ast
import html
import logging
import types

import pandas as pd
import pytest

pytest.importorskip("highspy")

import app_nav
import chip_planner
import floodlit
import fpl_phase7_analyst as analyst
import planner
import season_record as sr
import ui_html
from conftest import ROOT
from test_chip_expiry import LAST, WEEKS, _info, _schedule
from test_planner import NEXT, exact, players, squad  # noqa: F401  (exact: tiny plans solve exactly)


# ── 1. The Wildcard in the expiring-chip search ─────────────────────────────────────────────────────────────

def _wildcard_squad() -> tuple[pd.DataFrame, pd.DataFrame]:
    """A squad that scores 4 next GW and blanks the 2 GWs after; 15 cheaper players who score 5 in those 2 GWs. A
    Free Hit fixes one of them, a Wildcard both."""
    sq = squad(WEEKS, {pid: [4.0, 0.0, 0.0] for pid in range(1, 16)})
    spec = {"Goalkeeper": [[0.0, 5.0, 5.0]] * 2, "Defender": [[0.0, 5.0, 5.0]] * 5,
            "Midfielder": [[0.0, 5.0, 5.0]] * 5, "Forward": [[0.0, 5.0, 5.0]] * 3}
    return sq, players(100, spec, WEEKS, price=4.0, club="W")


def test_the_expiring_wildcard_is_weighed_with_the_other_chips_and_played_where_the_plan_scores_most():
    sq, pool = _wildcard_squad()
    fh_bb_tc = {"Free Hit": LAST, "Bench Boost": LAST, "Triple Captain": LAST}
    sched = _schedule(sq, pool, fh_bb_tc, {"Free Hit": NEXT + 1, "Bench Boost": NEXT, "Triple Captain": LAST})
    info = _info({**fh_bb_tc, "Wildcard": LAST})
    r = planner.plan_team(sq, pool, 0.0, 1, info, sched, NEXT)
    p = planner.best_plan(r)
    # four chips, three GWs: before, the Wildcard was never tried and expired; now it's played and rebuilds the squad
    assert planner.wildcard_week(p) == NEXT + 1
    wk = next(w for w in p.weeks if w.chip == "Wildcard")
    assert wk.hit == 0 and len(wk.moves) >= 11
    # its plan figure: the plan against the best plan without it (points plus 1 per free transfer left)
    assert r["chip_gain"]["Wildcard"]["pts"] > 20 and r["no_wc"] is not None
    assert r["chip_gain"]["Wildcard"]["pts"] == pytest.approx(planner.plan_value(p) - planner.plan_value(r["no_wc"]))
    after = planner.chip_plan_after(sched, r)
    row = next(x for x in after["plan"] if x["chip"] == "Wildcard")
    assert row["gw"] == NEXT + 1 and row["plan_gain"]["gws"] == WEEKS
    calls = {c["chip"]: c for c in planner.chip_calls(r, after, planner.team_chips(info))}
    assert calls["Wildcard"]["call"] == f"Play GW{NEXT + 1}"
    assert calls["Wildcard"]["reason"].startswith("+")
    assert calls["Wildcard"]["reason"].endswith(f"over {WEEKS} GWs against not playing it before it expires "
                                                f"after GW{LAST}")
    # the chip that didn't fit: let expire, with when, never "Hold" (it can't be kept)
    left = [c for c in calls.values() if c["chip"] != "Wildcard" and not c["call"].startswith("Play")]
    assert left and all(c["call"] == "Let it expire" and f"GW{LAST}" in c["reason"] for c in left)


def test_a_small_expiring_wildcard_gain_is_let_expire_by_the_same_rule_as_the_free_hit():
    """A squad with nothing to fix: the Wildcard's week adds no free transfer and gains nothing, so letting it expire
    beats playing it by the free transfer (1.0, past the 0.2 margin), and every page says so."""
    sq = squad(WEEKS)
    pool = players(100, {"Defender": [4.0]}, WEEKS, price=4.0, club="R")
    info = _info({"Wildcard": LAST})
    r = planner.plan_team(sq, pool, 0.0, 1, info, None, NEXT)
    assert planner.wildcard_week(planner.best_plan(r)) is None and "Wildcard" in r["let_expire"]
    assert r["chip_gain"]["Wildcard"]["pts"] < -planner.EXPIRE_MARGIN
    call, why = planner.wildcard_call(r, LAST)
    assert call == "Let it expire" and why.startswith(f"its best week, GW{r['let_expire']['Wildcard']}, scores \u2212")
    assert why.endswith("against not playing it")


def test_the_placement_cap_keeps_each_wildcard_weeks_best_placement():
    """The Wildcard has no per-week figure, so the cap (best by chip_planner's per-week gains) dropped every
    placement with it; now each Wildcard week keeps its best placement of the other chips."""
    gws = [NEXT, NEXT + 1, NEXT + 2]
    expiring = {c: gws for c in ("Free Hit", "Bench Boost", "Triple Captain", "Wildcard")}
    values = {c: {g: {"gain": 10.0 + g - NEXT} for g in gws} for c in ("Free Hit", "Bench Boost", "Triple Captain")}
    out = planner.chip_placements(expiring, (tuple(expiring), 3), set(), {"values": values}, limit=6)
    assert len(out) == 6
    assert sorted(p["Wildcard"] for p in out if "Wildcard" in p) == gws


def test_the_ai_is_told_never_to_keep_a_chip_past_its_expiry():
    assert "can't be kept past the GW it expires after" in analyst.SYSTEM_PROMPT
    assert "Never advise keeping or saving a chip" in analyst.SYSTEM_PROMPT


# ── 2. The captain of the squad that plays ──────────────────────────────────────────────────────────────────

def test_a_wildcard_weeks_captain_is_the_plans_squads():
    sq = squad(1)
    pool = players(100, {"Forward": [10.0]}, 1, price=4.0, club="R")
    wk = planner.Week(NEXT, "Wildcard", [(15, 100)], 1, 0, 60.0, [], 100, [])
    plan = planner.Plan([wk], 60.0, 60.0, 1)
    xi, name = planner.playing_xi(plan, sq, pool, 0.0)
    assert name == "Wildcard squad" and int(xi["captain"]["player_id"]) == 100   # today's squad: 13 or 14
    no_chip = planner.Plan([planner.Week(NEXT, None, [], 1, 0, 50.0, [], 13, [])], 50.0, 50.0, 1)
    assert planner.playing_xi(no_chip, sq, pool, 0.0) == (None, "")


def test_a_free_hit_weeks_captain_is_the_free_hit_lists():
    sq = squad(1)
    pool = players(100, {"Forward": [10.0]}, 1, price=4.0, club="R")
    fh = chip_planner.free_hit_pick(pd.concat([sq, pool], ignore_index=True), NEXT, NEXT, 100.0)
    plan = planner.Plan([planner.Week(NEXT, "Free Hit", [], 1, 0, 70.0, [], None, [])], 70.0, 70.0, 1)
    xi, name = planner.playing_xi(plan, sq, pool, 0.0, fh)
    assert name == "Free Hit squad" and int(xi["captain"]["player_id"]) == int(fh.captain["player_id"]) == 100
    assert int(xi["vice_captain"]["player_id"]) == int(fh.vice["player_id"])


def test_the_ai_gets_the_playing_squads_captain_labelled():
    calls = {"transfer": "FREE HIT WEEK", "captain": "Haaland (7.10 xPts)", "vice": "Saka",
             "captain_squad": "Free Hit squad"}
    txt = analyst.build_calls_context(calls, "", 17)
    assert "Captain (Free Hit squad, the squad that plays GW17): Haaland (7.10 xPts) | vice: Saka" in txt
    sq = squad(1).assign(start_gw17=1.0)
    import transfer_maths as tm
    mine = analyst.build_squad_context(sq, tm.pick_xi(sq), 1.0, 1, [], 16, "Free Hit squad")
    assert "Captain: " not in mine and "the Free Hit squad's (in the calls)" in mine


# ── 3. The free-transfer column ─────────────────────────────────────────────────────────────────────────────

def test_the_free_transfer_column_is_fpls_count():
    """5 free transfers, 2 moves next GW and none after: FPL gives 4, then 5 and 5. The planner's count was an upper
    bound only, so the column showed 4, 3, 2, 3, 4 where nothing bound it (11292636: 3 and 2 instead of 4)."""
    w = 6
    sq = squad(w, {pid: [0.0] * w for pid in (2, 3)})
    pool = players(100, {"Defender": [[6.0] * w] * 2}, w, price=4.0, club="R")
    p = planner.plan_weeks(sq, pool, 0.0, 5, {}, NEXT, horizon=w)
    assert [len(x.moves) for x in p.weeks] == [2, 0, 0, 0, 0, 0]
    assert [x.free_transfers for x in p.weeks] == [5, 4, 5, 5, 5, 5] and p.ft_end == 5


# ── 4. The hit on the card ──────────────────────────────────────────────────────────────────────────────────

def _week(gw, moves, ft, hit, chip=None):
    return planner.Week(gw, chip, moves, ft, hit, 50.0, [], 1, [])


def test_a_weeks_moves_beyond_its_free_transfers_say_the_hit():
    names = {1: "Raya", 100: "Trafford", 2: "Gabriel", 101: "Saliba"}
    use = planner.Plan([_week(NEXT, [(1, 100), (2, 101)], 1, 4), _week(NEXT + 1, [], 1, 0)], 96.0, 96.0, 1)
    r = {"call": "use", "use": use, "roll": None, "margin": 2.0}
    assert planner.first_week_line(r, names) == (f"GW{NEXT}: Raya \u2192 Trafford, Gabriel \u2192 Saliba "
                                                 "(2 moves with 1 free transfer: \u22124 hit).")
    assert any(x.endswith("(2 moves with 1 free transfer: \u22124 hit).") for x in planner.transfer_call(r, 1, names)[1])
    # a Free Hit next GW: the planned moves after it (6624040: 7 moves in GW18 with 5 free transfers)
    moves = [(i, 100 + i) for i in range(1, 8)]
    fh = planner.Plan([_week(NEXT, [], 5, 0, "Free Hit"), _week(NEXT + 1, moves, 5, 8)], 92.0, 92.0, 0)
    line = planner.first_week_line({"call": "roll", "roll": fh}, {})
    assert line.endswith("(your 5 free transfers carry over; 7 moves with 5 free transfers: \u22128 hit)")
    # the roll plan's moves the GW after, with its hit (A2-05's wording: not "next GW")
    roll = planner.Plan([_week(NEXT, [], 1, 0), _week(NEXT + 1, [(1, 100), (2, 101), (3, 102)], 2, 4)], 95.0, 95.0, 1)
    parts = planner.transfer_call({"call": "use", "use": use, "roll": roll, "margin": 2.0}, 1, names)[1]
    assert f"Roll, then 3 moves in GW{NEXT + 1} (\u22124 hit): 95.0 pts over 2 GWs" in parts[1]


# ── 5. The season total during a live GW ────────────────────────────────────────────────────────────────────

def test_the_latest_gws_season_total_is_fpls_entry_total():
    rows = [{"event": 15, "points": 60, "total_points": 1070, "event_transfers_cost": 0, "overall_rank": 2000000},
            {"event": 16, "points": 104, "total_points": 1170, "event_transfers_cost": 0, "overall_rank": 1900000}]
    entry = {"current_event": 16, "summary_overall_rank": 1800000, "summary_overall_points": 1174}
    season = sr.season_by_gw(sr.with_entry_rank(rows, entry, 16), 16)
    assert season[-1]["total"] == 1174 and season[0]["total"] == 1070 and rows[1]["total_points"] == 1170
    assert sr.with_entry_rank(rows, {**entry, "current_event": 17}, 16) == rows     # a later GW's entry: unchanged


# ── 6. Team IDs and players in the link ─────────────────────────────────────────────────────────────────────

def _url_team_id(value: str):
    """fpl_dashboard._load_last_team_id on a ?team_id= value (the function alone, with a stand-in for st)."""
    src = (ROOT / "fpl_dashboard.py").read_text(encoding="utf-8")
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_load_last_team_id")
    ns = {"st": types.SimpleNamespace(query_params={"team_id": value}), "app_nav": app_nav, "logging": logging}
    exec(compile(ast.Module([fn], []), "fpl_dashboard.py", "exec"), ns)
    return ns["_load_last_team_id"]()


@pytest.mark.parametrize("value,team", [
    ("https://fantasy.premierleague.com/entry/54837/event/16", 54837),     # was 5483716, a stranger's team
    ("5558831", 5558831), (" 5558831 ", 5558831),
    ("-5", None), ("5x", None), ("5 5", None), ("abc", None), ("0", None), ("", None),
])
def test_the_link_and_the_inputs_read_a_team_id_the_same_way(value, team):
    assert _url_team_id(value) == team == app_nav.team_id_from_text(value)


@pytest.mark.smoke
def test_an_unknown_player_in_the_link_says_so_and_shows_no_one_else(monkeypatch, fresh_streamlit_cache):
    from test_player_view import _bootstrap, _every_player_details, _page
    nxt, every, _ = _bootstrap()
    at = _page(monkeypatch, _every_player_details(nxt, every), "999999")
    assert any("No player \u201c999999\u201d in today's data" in str(i.value) for i in at.info)
    raw = html.unescape(" ".join(str(m.value) for m in at.markdown if "<style" not in str(m.value)))
    assert "Why this number" not in raw and "This season" not in raw      # nobody's page in his place


# ── 7. The next fixtures' difficulty ────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("diff,band", [(2.92, 3), (2.4, 2), (1.0, 1), (4.5, 5), (3.49, 3)])
def test_the_next_fixtures_difficulty_is_the_fixtures_grids_band_and_colour(diff, band):
    chip = ui_html.fdr_chip_html(diff, False, floodlit.FDR_COLOURS)
    bg, fg = floodlit.FDR_COLOURS[band]
    assert chip.startswith("A ") and f">D{band}</span>" in chip and f"background:{bg};color:{fg}" in chip
    assert f"Difficulty {diff:.1f}" in chip
