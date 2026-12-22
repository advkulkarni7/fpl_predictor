"""Step B (20 Dec 2026): sections with their own URLs, the tab bars, the team header, Settings as a page, a
pasted FPL link, the Floodlit colours and tables that don't scroll sideways on phones."""
import re

import pytest

import app_nav
import floodlit
import ui_html


# ── Sections, views and links ──────────────────────────────────────────────────────────────────────

def test_five_tabs_and_more_holds_season_settings_and_the_analyst_only_with_its_key():
    assert [s.key for s in app_nav.SECTIONS if s.in_bar] == ["home", "transfers", "chips", "players", "more"]
    assert app_nav.more_items(False) == ["season", "settings"]
    assert app_nav.more_items(True) == ["season", "settings", "analyst"]
    assert app_nav.laptop_tabs(False) == ["home", "transfers", "chips", "players", "season"]   # Settings: the gear
    assert app_nav.laptop_tabs(True) == ["home", "transfers", "chips", "players", "season", "analyst"]
    assert app_nav.bar_tab("season") == "more" and app_nav.bar_tab("chips") == "chips"


def test_each_page_has_one_section_and_view():
    assert app_nav.page_of("players", "fixtures") == "Fixture Planner"
    assert app_nav.page_of("players", "nonsense") == "Scout"            # an unknown view: the first
    assert app_nav.page_of("transfers", None) == "Transfer Planner"
    assert app_nav.view_of("transfers", "anything") is None
    for page, (section, view) in app_nav.WHERE.items():
        assert app_nav.page_of(section, view) == page or page == "My Squad"


@pytest.mark.parametrize("text,team", [
    ("5558831", 5558831), (" 5558831 ", 5558831),
    ("https://fantasy.premierleague.com/entry/5558831/event/16", 5558831),
    ("fantasy.premierleague.com/entry/54837/history", 54837),
    ("abc", None), ("", None), ("0", None), (None, None),
    ("https://fantasy.premierleague.com/my-team", None),
])
def test_a_typed_id_or_a_pasted_fpl_link(text, team):
    assert app_nav.team_id_from_text(text) == team


# ── The team's header ──────────────────────────────────────────────────────────────────────────────

def test_the_team_header_is_one_element_with_the_name_over_its_figures():
    h = ui_html.team_header_html("Dexter", 5558831, 16, 61, False, 17, 51.9, 1895538)
    assert "class='fpl-header'" in h and "\n" not in h
    assert "class='hdr-team' title='Team 5558831'>Dexter</span>" in h
    # FPL gave no points or rank yet, and the data hasn't loaded: no empty separators
    h2 = ui_html.team_header_html("Team 1", 1, None, None, False, 17, None, 0)
    assert "fl-meta" not in h2


def test_money_line_says_transfers_in_words():
    assert "Bank \u00a30.7M" in ui_html.money_line_html(0.7, 1) and "1 free transfer<" in ui_html.money_line_html(0.7, 1)
    assert "2 free transfers" in ui_html.money_line_html(0.0, 2)


# ── Tables on phones ───────────────────────────────────────────────────────────────────────────────

def test_table_cells_use_the_tables_formats_and_never_minus_zero():
    assert ui_html.cell_text(51.04, "%.1f") == "51.0"
    assert ui_html.cell_text(-0.04, "%+.1f") in ("0.0", "+0.0")
    assert ui_html.cell_text(-0.0001) == "0" and ui_html.cell_text(0.66) == "0.66"
    assert ui_html.cell_text(float("nan")) == "\u2014" and ui_html.cell_text(True) == "Yes"
    assert ui_html.cell_text(0.93, ui_html.PERCENT_FORMAT) == "93%"            # Streamlit's "percent", as laptops
    assert ui_html.cell_text(float("nan"), ui_html.PERCENT_FORMAT) == "\u2014"


def test_table_rows_for_phones_wrap_and_say_when_rows_are_left_out():
    rows = [{"Player": f"P{i}", "Pts": 1.0 + i / 10} for i in range(45)]
    h = ui_html.rows_html(rows, ["Player", "Pts"], {"Pts": "Points"}, {"Pts": "%.1f"})
    assert h.count("class='fl-row'") == ui_html.PHONE_TABLE_ROWS
    assert "<span class='k'>Points</span> 1.0" in h and "The first 40 of 45 rows" in h
    assert "<table" not in h and "width:" not in h


# ── The look ───────────────────────────────────────────────────────────────────────────────────────

def test_floodlit_colours_are_defined_once_as_variables():
    css = floodlit.CSS
    for var, value in (("--fl-page", "#0F1B33"), ("--fl-card", "#17284D"), ("--fl-border", "#2B3D66"),
                       ("--fl-dashed", "#3A4E7C"), ("--fl-text", "#F3F6FB"), ("--fl-text-2", "#A9B6CF"),
                       ("--fl-accent", "#FFD45C"), ("--fl-accent-hover", "#FFE48F"), ("--fl-warn-dot", "#FF9F5A"),
                       ("--fl-warn", "#FFB98A")):
        assert f"{var}: {value}" in css, var
    assert "prefers-reduced-motion" in css and "max-width: 639px" in css
    assert floodlit.theme_tokens()["primary"] == "#FFD45C"


def test_the_lit_tab_on_phone_and_laptop():
    css = floodlit.active_tab_css("more", "season")
    assert ".st-key-fl_nav_season" in css and ".st-key-fl_tab_more" in css
    assert "fl_nav_more" not in css


# ── Pages (AppTest) ────────────────────────────────────────────────────────────────────────────────

def _app(page=None, team=None):
    from streamlit.testing.v1 import AppTest
    from conftest import ROOT, TEAM_ID, goto
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.query_params["team_id"] = str(team or TEAM_ID)
    at.session_state["cfg_team_id"] = team or TEAM_ID
    at.session_state["entry_gate_done"] = True
    if page:
        goto(at, page)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


@pytest.mark.smoke
def test_settings_page_keeps_free_transfers_between_0_and_5_with_a_plain_message():
    at = _app("Settings")
    at.number_input(key="cfg_free_transfers").set_value(9).run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert 0 <= at.session_state["cfg_free_transfers"] <= 5
    assert any("Free transfers go from 0 to 5" in str(w.value) for w in at.warning)
    at.number_input(key="cfg_free_transfers").set_value(2).run()
    assert at.session_state["cfg_free_transfers"] == 2 and not any("go from 0 to 5" in str(w.value) for w in at.warning)
    texts = " ".join(str(c.value) for c in at.caption)
    assert "FPL app" in texts                                     # the bank reminder
    assert any("Report a problem" in str(b.label) for b in at.get("link_button"))


@pytest.mark.smoke
def test_settings_go_takes_a_pasted_link_and_the_url_follows():
    at = _app("Settings")
    at.text_input(key="cfg_team_id_text").set_value("https://fantasy.premierleague.com/entry/54837/event/16")
    at.button(key="apply_team_id_btn").click().run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.session_state["cfg_team_id"] == 54837
    assert at.query_params["team_id"] in ("54837", ["54837"])


@pytest.mark.smoke
def test_more_page_lists_season_and_settings():
    at = _app("More")
    links = " ".join(str(p.proto.label) for p in at.get("page_link"))
    assert "Season" in links and "Settings" in links


@pytest.mark.smoke
@pytest.mark.parametrize("page", ["Transfer Planner", "Use Chips", "Scout", "Fixture Planner", "Season Tracker"])
def test_every_section_has_its_title_and_the_data_status_at_its_foot(page):
    at = _app(page)
    raw = " ".join(str(m.value) for m in at.markdown)
    assert re.search(r"<h1 class='fl-title'>[^<]+</h1>", raw)
    assert "class='fl-foot'" in raw and ("Data as of" in raw or "Data age unknown" in raw)
