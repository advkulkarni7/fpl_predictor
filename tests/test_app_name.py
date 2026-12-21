"""The app's name, "FPL Analytics", wherever it shows: browser tab, top bar, entry screen and every page's foot
(overnight 21 Dec, step 1). The AI Analyst's tab keeps its own name."""
import html
import re

import pytest

import app_nav
import ui_html
from conftest import ROOT, TEAM_ID, goto

SRC = (ROOT / "fpl_dashboard.py").read_text(encoding="utf-8")


def test_the_name_has_no_ai_in_it_and_the_analyst_keeps_its_own():
    assert app_nav.APP_NAME == "FPL Analytics"
    assert not re.search(r"\bAI\b", app_nav.APP_NAME)
    assert app_nav.SECTION["analyst"].title == "AI Analyst"


def test_the_brand_shows_the_first_word_then_the_rest_in_the_accent():
    assert ui_html.brand_html("FPL Analytics") == "<div class='fl-brand'>FPL <b>Analytics</b></div>"
    assert ui_html.brand_html("FPL") == "<div class='fl-brand'>FPL</div>"
    assert "&lt;" in ui_html.brand_html("A <b>")                        # escaped


def test_the_foot_shows_the_name_then_the_status_when_there_is_one():
    assert ui_html.foot_html("FPL Analytics") == "<div class='fl-foot'>FPL Analytics</div>"
    assert ui_html.foot_html("FPL Analytics", "Data as of 2026-12-20 18:36 UTC") == \
        "<div class='fl-foot'>FPL Analytics \u00b7 <span class='fl-status'>Data as of 2026-12-20 18:36 UTC</span></div>"


def test_the_browser_tab_and_the_old_name_in_the_source():
    assert "page_title=app_nav.APP_NAME" in SRC
    assert "AI Assistant" not in SRC


def _app(page: str | None, team: int | None = TEAM_ID):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    if team:
        at.query_params["team_id"] = str(team)
        at.session_state["cfg_team_id"] = team
        at.session_state["entry_gate_done"] = True
    if page:
        goto(at, page)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return html.unescape(" ".join(str(m.value) for m in at.markdown if "<style" not in str(m.value)))


@pytest.mark.smoke
def test_the_entry_screen_says_the_name():
    raw = _app(None, team=None)
    assert "<div class='entry-kicker'>FPL Analytics</div>" in raw and "AI Assistant" not in raw


@pytest.mark.smoke
@pytest.mark.parametrize("page, status", [("Home", False), ("Season Tracker", True)])
def test_the_top_bar_and_the_foot_say_the_name(page, status):
    raw = _app(page)
    assert "<div class='fl-brand'>FPL <b>Analytics</b></div>" in raw and "AI Assistant" not in raw
    foot = re.findall(r"<div class='fl-foot'>(.*?)</div>", raw)
    assert all(not f or not f.startswith("FPL Analytics \u00b7 Data") for f in foot)       # the status in its own span
    assert len(foot) == 1 and foot[0].startswith("FPL Analytics"), foot
    assert ("Data as of" in foot[0] or "Data age unknown" in foot[0]) == status       # Home: under the deadline
