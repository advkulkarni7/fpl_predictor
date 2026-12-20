"""Wrong and duplicate sections removed (I-MS-4, I-MS-6, I-ST-4): the Monte Carlo captain analysis (it
treated the triangular mode as the mean), "Captaincy Differential (vs Average Manager)" (it averaged your
own squad, not the field), "Sell Price Breakdown" (a broken copy of the money table) and the Season
Tracker's "Manager Scorecard" (the same % good as "Over 3 GWs")."""
import re

import pytest

import fpl_phase3_constraints as p3


def test_the_wrong_functions_are_gone():
    for name in ("run_monte_carlo_captain", "get_captaincy_differential_analysis", "get_squad_value_breakdown",
                 "MONTE_CARLO_N"):
        assert not hasattr(p3, name), name


def _page(page):
    from streamlit.testing.v1 import AppTest

    from conftest import ROOT, TEAM_ID
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    at.session_state["nav_page_radio"] = page
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


@pytest.mark.smoke
def test_my_squad_has_no_monte_carlo_field_or_sell_price_breakdown_and_the_money_table_is_whole():
    at = _page("My Squad")
    text = " ".join([str(m.value) for m in at.markdown] + [str(e.label) for e in at.expander])
    for gone in ("Monte Carlo", "vs Average Manager", "Sell Price Breakdown"):
        assert gone not in text, gone
    money = next(f.value for f in at.dataframe if {"Bought", "Now", "Sells for"} <= set(f.value.columns))
    assert len(money) == 15 and money[["Bought", "Now", "Sells for"]].notna().all().all()


@pytest.mark.smoke
def test_season_tracker_shows_the_3_gw_transfer_rate_once():
    at = _page("Season Tracker")
    text = " ".join(str(m.value) for m in at.markdown)
    assert "Manager Scorecard" not in text
    assert text.count("Over 3 GWs") <= 1
    assert len(re.findall(r"\d+% good", text)) <= 2           # next GW and over 3 GWs, each once
