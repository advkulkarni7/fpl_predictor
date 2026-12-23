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


def _money(raw: str) -> float:
    return float(re.search(r"Money available.*?\u00a3(\d+\.\d)M", raw, re.S).group(1))


def test_a_player_new_in_fpl_stays_in_the_squad_and_the_money(offline_app, monkeypatch):
    """Rare case #5 (audit A8-01): a squad player FPL added after the last data run (in its list and the picks, not in
    the projections) dropped out: the squad was 14, the money £6.7M less. Now he stays at 0 points, said so."""
    import fpl_phase1_model as p1
    raw = _raw(_open(5558831, "Home"))
    before = _money(raw)
    answer = p1._http_get
    picks_url = p1.BASE_URL + "/entry/5558831/event/16/picks/"
    gone = {"id": json.loads(answer(picks_url, 15)._content)["picks"][-1]["element"]}   # the last bench player

    def swapped(url: str, timeout: float):
        r = answer(url, timeout)
        if url.rstrip("/").endswith("bootstrap-static") or url.rstrip("/").endswith("event/16/picks"):
            body = json.loads(r._content)
            if "elements" in body:          # FPL adds a January signing at the same club and price
                was = next(e for e in body["elements"] if e["id"] == gone["id"])
                body["elements"].append({**was, "id": 9999, "first_name": "New", "second_name": "Signing",
                                         "web_name": "Signing", "code": 999999})
            else:                            # and he's in the squad in place of the last bench player
                body["picks"][-1] = {**body["picks"][-1], "element": 9999}
            r._content = json.dumps(body).encode("utf-8")
        return r
    import streamlit as st
    st.cache_data.clear()
    monkeypatch.setattr(p1, "_http_get", swapped)
    at = _open(5558831, "Home")
    raw = _raw(at)
    tiles = [b for b in at.button if str(b.key).startswith("fl_pl_")]
    assert len(tiles) == 15 and any(str(b.key) == "fl_pl_9999" for b in tiles)
    tile = next(b for b in tiles if str(b.key) == "fl_pl_9999")
    assert "No projection yet" in str(tile.label) and "next data run" in str(tile.help)
    assert "No projection yet for Signing (new in FPL since the last data run)" in " ".join(str(i.value) for i in at.info)
    assert abs(_money(raw) - before) < 1.0, (before, _money(raw))          # not £6.7M less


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
