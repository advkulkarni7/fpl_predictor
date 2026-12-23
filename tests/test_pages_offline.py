"""Every page opened as a visitor would, on fixed data and FPL's recorded answers (conftest.offline_app), never the
network: GitHub's Tests run these, so a page that breaks fails the pull request (audit A14-08). With them, finish
phase 1's layout fixes that need a page: Home's three calls before the pitch and shortened for a phone (A11-05, A9-03),
Season's chart title and units at 360-390, Fixtures' team list held at its height (A11-02)."""
import html
import json
import re

import pytest
from streamlit.testing.v1 import AppTest

import floodlit
from conftest import OFFLINE_TEAMS, ROOT, goto

pytest.importorskip("highspy")

PAGES = ("Home", "Transfer Planner", "Use Chips", "Scout", "Fixture Planner", "News", "Player", "Season Tracker",
         "Settings", "More", "AI Analyst")


def _open(team: int, page: str) -> AppTest:
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=300)
    at.query_params["team_id"] = str(team)
    at.session_state["cfg_team_id"] = team
    at.session_state["entry_gate_done"] = True
    goto(at, page)
    if page == "Player":
        at.query_params["player"] = "411"       # Haaland
    at.run()
    assert not at.exception, (page, [str(e.value)[:500] for e in at.exception])
    return at


def _raw(at: AppTest) -> str:
    return html.unescape(" ".join(str(m.value) for m in at.markdown if "<style" not in str(m.value)))


@pytest.mark.parametrize("team", OFFLINE_TEAMS)
def test_every_page_opens_with_no_error_and_no_network(offline_app, team):
    for page in PAGES:
        at = _open(team, page)
        assert not at.error, (page, [str(e.value) for e in at.error])
        assert len(_raw(at)) > 200, page                    # a page, not an empty one or the entry screen
    assert not offline_app, offline_app                     # every FPL answer was a recorded one


def test_home_has_the_three_calls_before_the_pitch_and_a_phone_gets_them_short(offline_app):
    raw = _raw(_open(5558831, "Home"))
    order = [raw.index(s) for s in ("kpi-label'>Transfer<", "kpi-label'>Captain<", "kpi-label'>Chips",
                                    ">Worth a look<", ">Money<", ">My team<")]
    assert order == sorted(order), order                     # Tab reaches the calls before the pitch's 15 players
    chip = re.search(r"kpi-label'>Chips.*?</div></div>", raw, re.S).group(0)
    lead, more = re.search(r"home-decision-sub'>(.*?)<span class='fl-wide-only'>(.*?)</span>", chip).groups()
    assert re.fullmatch(r"[+\u2212]\d+\.\d over 6\u00a0GWs", lead), lead     # the call's figure, on a phone too
    assert "plan FH GW17" in more and "waits a week" in more, more                 # why and the plan: wider screens
    cap = re.search(r"kpi-label'>Captain<.*?</div></div>", raw, re.S).group(0)
    assert re.search(r"class='fl-wide-only home-decision-sub'>Top 1,000 \(GW16\)", cap), cap


def test_season_titles_its_chart_in_text_and_keeps_each_number_with_its_unit(offline_app):
    at = _open(5558831, "Season Tracker")
    figs = [json.loads(c.proto.spec) for c in at.get("plotly_chart")]
    order = [f for f in figs if "Order match" in json.dumps(f)]
    assert order and not ((order[0].get("layout") or {}).get("title") or {}).get("text"), "the chart titles itself"
    assert "How well the app ordered players, by GW (dashed: its usual)" in [str(c.value) for c in at.caption]
    sentence = next(str(m.value) for m in at.markdown if "put players in the right order" in str(m.value))
    assert re.search(r"\d\u00a0pts", sentence) and not re.search(r"\d pts", sentence), sentence


def test_news_says_when_the_news_last_changed(offline_app):
    at = _open(5558831, "News")
    assert any(re.fullmatch(r"News updated (just now|\d+[mhd] ago), checked every hour\.", str(c.value))
               for c in at.caption), [str(c.value) for c in at.caption]


def test_fixtures_holds_the_team_lists_height_for_the_teams_it_holds(offline_app):
    at = _open(5558831, "Fixture Planner")
    teams = next(w for w in at.multiselect if str(w.key).startswith("fp_teams_"))
    held = [str(h.proto.body) for h in at.get("html") if "st-key-fp_teams_" in str(h.proto.body)]
    assert held == [floodlit.team_chips_css(len(teams.value))], held
    assert len(teams.value) >= 5
