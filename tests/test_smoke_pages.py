"""Open every dashboard page for one real team and fail on any exception.

Needs network access to the FPL API. Projections come from the committed data/ files.
"""
import pytest
from streamlit.testing.v1 import AppTest

from conftest import ROOT, TEAM_ID

PAGES = [
    "Home", "My Squad", "Fixture Planner", "Transfer Planner", "Use Chips",
    "Scout", "Season Tracker", "AI Analyst",
]

FATAL_ERRORS = ("Backend import failed", "Failed to load data", "Runtime data schema issue")


@pytest.mark.smoke
@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_exceptions(page):
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    at.session_state["nav_page_radio"] = page
    at.run()

    exceptions = [str(e.value) for e in at.exception]
    assert not exceptions, f"{page}: uncaught exceptions: {exceptions}"

    fatal = [e.value for e in at.error if any(f in str(e.value) for f in FATAL_ERRORS)]
    assert not fatal, f"{page}: fatal error banners: {fatal}"

    # The page got past the entry gate and rendered the top bar for this team.
    page_text = " ".join(str(m.value) for m in at.markdown)
    assert f"Team {TEAM_ID}" in page_text, f"{page}: top bar for team {TEAM_ID} not rendered"


@pytest.mark.smoke
def test_my_squad_and_season_tracker_show_the_same_xi_total_and_range():
    import re
    out = {}
    for page in ["My Squad", "Season Tracker"]:
        at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
        at.session_state["cfg_team_id"] = TEAM_ID
        at.session_state["entry_gate_done"] = True
        at.session_state["nav_page_radio"] = page
        at.run()
        text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", " ".join(str(m.value) for m in at.markdown)))
        if page == "My Squad":
            m = re.search(r"([\d.]+) xPts .*?Likely (\d+)–(\d+)", text)
        else:
            m = re.search(r"Starting XI xPts .*?([\d.]+) likely (\d+)–(\d+)", text)
        assert m, (page, text[:400])
        out[page] = m.groups()
    assert out["My Squad"] == out["Season Tracker"], out
