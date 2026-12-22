"""No made-up confidence or risk figures (I-HO-6, I-MS-5, I-SC-5): a box's reason is a real difference
from the result its call comes from."""
import re

from conftest import goto

import pandas as pd
import pytest

pytest.importorskip("highspy")

import planner
import transfer_maths as tm
from test_planner import NEXT

TEAMS = (5558831, 54837, 863740)
MADE_UP = re.compile(r"Confidence|CONFIDENCE|\bConf \d|Risk:|Risk High|Risk Medium|Risk Low")


def _plan(total, objective=None):
    wk = planner.Week(NEXT, None, [], 1, 0, 50.0, [], 1, [])
    return planner.Plan([wk, planner.Week(NEXT + 1, None, [], 1, 0, 50.0, [], 1, [])], total,
                        total if objective is None else objective, 1)


@pytest.mark.parametrize("call,called,other,words", [
    ("use", 100.0, 98.5, "rolling"),
    ("roll", 101.2, 100.0, "using a transfer now"),
])
def test_the_transfer_margin_is_the_difference_between_the_plans(call, called, other, words):
    plans = {"use": _plan(called if call == "use" else other), "roll": _plan(called if call == "roll" else other)}
    r = {**plans, "call": call, "close": False}
    alt, margin, on_points = planner.call_margin(r)
    assert alt == words and margin == pytest.approx(called - other) and on_points
    reasons = planner.transfer_call(r, 1, {})[1]
    assert reasons[0] == f"Beats {words} by {called - other:.1f} pts over 2 GWs."


def test_a_wildcard_call_is_measured_against_the_plan_without_it():
    wc, no_wc = _plan(110.0), _plan(104.0)
    alt, margin, _ = planner.call_margin({"wildcard": wc, "no_wc": no_wc, "use": None, "roll": no_wc,
                                          "call": "wildcard"})
    assert alt == "keeping the Wildcard" and margin == pytest.approx(6.0)


def test_when_the_totals_disagree_with_the_call_the_margin_counts_what_it_keeps():
    """The planner picks on its objective (points plus what a plan keeps: free transfers, chips). When the
    called plan's points are lower, the line says what the margin counts instead of a negative 'beats'."""
    r = {"use": _plan(100.0, objective=100.0), "roll": _plan(99.0, objective=101.0), "call": "roll", "close": False}
    alt, margin, on_points = planner.call_margin(r)
    assert margin == pytest.approx(1.0) and not on_points                # 101 - 100 on the objective
    line = planner.transfer_call(r, 1, {})[1][0]
    assert line.startswith("Beats using a transfer now by 1.0 pts over 2 GWs") and "keeps" in line


def test_a_near_tie_has_no_margin_line():
    r = {"use": _plan(100.0), "roll": _plan(99.9), "call": "use", "close": False}
    assert planner.call_margin(r) is None
    assert planner.transfer_call(r, 1, {})[0] == planner.CLOSE_CALL_LABEL


def test_the_captains_next_best_is_found_the_way_the_pick_is_made():
    """The next best is the second on the score the pick is made on (Cap EV); the gain is on the projections."""
    xi = pd.DataFrame({"player_name": ["A", "B", "C"], "expected_pts": [6.0, 5.9, 4.0],
                       "captain_ev": [12.4, 13.6, 8.0]})
    assert tm.captain_gain(xi) == ("A", pytest.approx(-0.1), pytest.approx(-0.1), "Cap EV")   # B is the pick, A next
    assert tm.captain_score(xi).idxmax() == 1
    no_ev = xi.drop(columns="captain_ev")
    assert tm.captain_gain(no_ev) == ("B", pytest.approx(0.1), pytest.approx(0.1), "xPts")


def test_compare_rows_keep_their_units_and_mark_the_better_player():
    a = pd.Series({"player_name": "Saka", "expected_pts": 6.1, "pts_horizon": 28.0, "price": 10.2, "value_horizon": 2.75,
                   "avg_difficulty": 2.6, "blank_gws": 0, "double_gws": 1})
    b = pd.Series({"player_name": "Mbeumo", "expected_pts": 5.2, "pts_horizon": 24.5, "price": 7.9, "value_horizon": 3.10,
                   "avg_difficulty": 3.4, "blank_gws": 1, "double_gws": 0})
    rows, facts = tm.compare_players(a, b)
    by = {r["label"]: r for r in rows}
    assert by["Points over 6 GWs"]["better"] == "a" and by["Price"]["better"] == "b"
    assert by["Points per £m, 6 GWs"]["better"] == "b" and by["Avg fixture difficulty, next 5 GWs"]["better"] == "a"
    assert by["Price"]["a"] == "£10.2M" and by["Points over 6 GWs"]["a"] == "28.0"
    assert facts == ["Saka: 3.5 more points over 6 GWs.", "Mbeumo: 0.35 more points per £m over 6 GWs."]
    assert not any("%" in f for f in facts)


# ── Pages ────────────────────────────────────────────────────────────────────────────────────────────
PAGES = ["Home", "My Squad", "Fixture Planner", "Transfer Planner", "Use Chips", "Scout", "Season Tracker",
         "AI Analyst"]


def _page_text(at) -> str:
    parts = [str(m.value) for m in at.markdown] + [str(c.value) for c in at.caption]
    parts += [str(m.label) + " " + str(m.value) + " " + str(m.delta) for m in at.metric]
    parts += [" ".join(map(str, f.value.columns)) for f in at.dataframe]
    return " ".join(parts)


@pytest.mark.smoke
@pytest.mark.parametrize("team", TEAMS)
def test_no_page_shows_a_confidence_or_risk_figure(team):
    from streamlit.testing.v1 import AppTest

    from conftest import ROOT
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = team
    at.session_state["entry_gate_done"] = True
    for state in ("before the plan", "after the plan"):
        for page in (["Home", "My Squad"] + ["Transfer Planner"] if state == "after the plan" else []) + PAGES:
            goto(at, page)
            at.run()
            assert not at.exception, (team, page, [str(e.value) for e in at.exception])
            found = MADE_UP.search(_page_text(at))
            assert not found, (team, state, page, found.group(0))


@pytest.mark.smoke
def test_my_squads_captain_lead_is_in_plain_words_with_an_info_mark():
    import html

    from streamlit.testing.v1 import AppTest

    from conftest import ROOT, TEAM_ID
    from ui_html import CAPTAIN_SCORE_HELP
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    goto(at, "My Squad")
    at.run()
    assert not at.exception
    text = html.unescape(" ".join(str(m.value) for m in at.markdown)).replace("\u00a0", " ")   # nowrap_units
    lead = re.search(r"(about \d+\.\d pts more than [^<]+ as (?:Triple )?[Cc]aptain|picked for his higher ceiling; "
                     r"[^<]+ projects \d+\.\d more|about level with [^<]+ as captain)\. <span title='([^']+)'", text)
    assert lead and lead.group(2) == CAPTAIN_SCORE_HELP, text[:200]
    assert "Cap EV ahead" not in text and "Captain Matrix" not in text


@pytest.mark.smoke
def test_my_squads_bench_boost_box_matches_use_chips():
    from streamlit.testing.v1 import AppTest

    from conftest import ROOT, TEAM_ID
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    goto(at, "Use Chips")
    at.run()
    calls = next((f.value for f in at.dataframe if "Call" in f.value.columns), None)
    if calls is None or "Bench Boost" not in set(calls["Chip"]):
        pytest.skip("the live team has no Bench Boost")
    bb = calls[calls["Chip"] == "Bench Boost"].iloc[0]
    goto(at, "My Squad")
    at.run()
    assert not at.exception
    import html
    text = html.unescape(" ".join(str(m.value) for m in at.markdown)).replace("\u00a0", " ")   # A5's unit spaces
    box = re.search(r"<div class='rec-box'> <div class='kpi-label'>Bench Boost</div>.*?</ul>", text, re.S)
    assert box, "no Bench Boost box on My Squad"
    assert bb["Call"].upper() in box.group(0).upper() and bb["Why"] in box.group(0), (bb.to_dict(), box.group(0))
    assert "with the plan's squad" in box.group(0)
