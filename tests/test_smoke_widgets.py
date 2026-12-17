"""Sidebar widgets: Refresh Data must not crash, and a typed free-transfer number must stick."""
import re

import pytest
from streamlit.testing.v1 import AppTest

from conftest import ROOT, TEAM_ID


def app():
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def page_text(at):
    return re.sub(r"<[^>]+>", " ", " ".join(str(m.value) for m in at.markdown))


@pytest.mark.smoke
def test_refresh_data_reloads_without_crashing():
    at = app()
    at.button(key="sidebar_refresh_data").click()
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert f"Team {TEAM_ID}" in page_text(at)


@pytest.mark.smoke
def test_typed_free_transfers_are_used_and_survive_refresh():
    at = app()
    est = at.session_state["cfg_free_transfers"]
    assert 0 <= est <= 5
    typed = 3 if est != 3 else 2
    at.number_input(key="cfg_free_transfers").set_value(typed)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.session_state["cfg_free_transfers"] == typed
    assert f"{typed} FT" in page_text(at)
    at.button(key="sidebar_refresh_data").click()
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.session_state["cfg_free_transfers"] == typed      # kept, not reset to the estimate
