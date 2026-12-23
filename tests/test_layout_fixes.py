"""The layout check's fixes (20 Dec 2026), part 1: what looked broken. Each test fails on the code before the fix.

IDs are the layout check's (F1 phone rows, T1 photos, H1 Home's columns, A1 layout shift, A2/A3 the top bar,
A4 tab rows, H2 the Money card, F2 the fixture grid, H12/H13 the not-started tables).
"""
import ast
import html
import re

import pandas as pd
import pytest

import floodlit
import shirts
import ui_html
from conftest import ROOT, TEAM_ID, goto

SRC = (ROOT / "fpl_dashboard.py").read_text(encoding="utf-8")
PHONE_CONTENT_PX = 360 - 2 * 20     # a 360 px phone's content width (the design brief's 20 px phone padding)
TAB_CHAR_PX = 8.6         # Archivo at 16 px, weight 600: 7.9 px a letter measured on Players' tabs at 360 px, plus 9%


def _app(page: str | None = None, team: int = TEAM_ID):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.query_params["team_id"] = str(team)
    at.session_state["cfg_team_id"] = team
    at.session_state["entry_gate_done"] = True
    if page:
        goto(at, page)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def _markdown(at) -> str:
    return " ".join(str(m.value) for m in at.markdown)


# ── F1, P1: phone rows ──────────────────────────────────────────────────────────────────────────────

def test_phone_rows_are_titled_with_the_players_name_and_leave_out_pictures_and_links():
    rows = [{"Shirt": shirts.shirt_data_uri(3), "Face": "https://resources.premierleague.com/p1.png",
             "Player": "Saka", "Team": "ARS", "xPts": 6.2, "Link": "https://fantasy.premierleague.com/x"}]
    h = ui_html.rows_html(rows, list(rows[0]), skip={"Link"})
    assert "<div class='fl-row-title'>Saka</div>" in h
    assert "http" not in h and "data:" not in h and "Shirt" not in h and "Face" not in h, h
    assert "Team</span> ARS" in h and "xPts</span> 6.2" in h


def test_a_table_without_a_player_column_is_titled_with_its_first_words():
    rows = [{"Badge": "https://x/t1.png", "GW": "GW17", "Points": 61.2}]
    h = ui_html.rows_html(rows, list(rows[0]))
    assert "<div class='fl-row-title'>GW17</div>" in h and "Badge" not in h


def test_only_columns_of_addresses_count_as_pictures():
    assert ui_html.link_like(["https://a", "data:image/svg+xml,x", None, ""])
    assert not ui_html.link_like(["Saka", "https://a"]) and not ui_html.link_like([None, float("nan")])


# ── T1: no photos, the club's shirt instead ─────────────────────────────────────────────────────────

def test_no_page_draws_a_player_photo_or_a_club_badge():
    assert "resources.premierleague.com" not in SRC and "<img" not in SRC
    assert "player_face" not in SRC and "team_badge" not in SRC


def test_a_players_name_comes_with_his_clubs_shirt():
    h = ui_html.identity_html(shirts.shirt_svg(3), "Saka", "Arsenal", "MID")
    assert h.startswith("<div class='entity-line'><svg class='fl-shirt'") and shirts.SHIRTS[3].body in h
    assert ">Saka<" in h and ">Arsenal<" in h and ">MID<" in h


# ── H12, H13: every table through show_table ───────────────────────────────────────────────────────

def test_every_table_is_drawn_by_show_table():
    calls = [m.start() for m in re.finditer(r"\.dataframe\(", SRC)]
    start = SRC.index("def show_table(")
    end = SRC.index("\ndef ", start + 1)
    assert calls and all(start < c < end for c in calls), "a table drawn outside show_table (no phone rows)"


# ── F2: the fixture grid ───────────────────────────────────────────────────────────────────────────

def test_the_fixture_grid_shows_opponents_in_fpls_colours_with_blanks_and_doubles():
    rows = [{"team": "Liverpool", "short": "LIV", "avg": {17: 4.4, 18: 0, 19: 1.5},
             "cells": {17: [("HUL", "A", 4.4)], 18: [], 19: [("ARS", "H", 1.0), ("CHE", "A", 2.0)]}}]
    h = ui_html.fixture_grid_html(rows, [17, 18, 19], floodlit.FDR_COLOURS)
    assert "HUL\u00a0A" in h and floodlit.FDR_COLOURS[4][0] in h            # 4.4 is FPL's band 4
    assert "class='fl-fx-blank'" in h and "no game" in h                   # a blank
    assert "ARS\u00a0H<br>CHE\u00a0A" in h and floodlit.FDR_COLOURS[2][0] in h   # a double, its average 1.5 -> 2
    assert "fl-fx-long'>Liverpool" in h and "fl-fx-short'>LIV" in h


@pytest.mark.parametrize("d, band", [(0.2, 1), (1.49, 1), (1.5, 2), (2.5, 3), (4.6, 5), (6.0, 5)])
def test_difficulty_bands_round_halves_up_within_one_to_five(d, band):
    assert ui_html.fdr_band(d) == band


@pytest.mark.smoke
def test_fixtures_draws_the_grid_not_a_heatmap_chart():
    at = _app("Fixture Planner")
    assert "class='fl-fx'" in _markdown(at)
    assert not at.get("plotly_chart"), "the old heatmap chart is back"
    assert not at.metric, "Streamlit's metric cards are back"


# ── H1: Home as one pair of columns; the captain card's one line ────────────────────────────────────

@pytest.mark.smoke
def test_home_is_one_pair_of_columns_and_the_captain_card_has_one_line_of_why():
    raw = _markdown(_app())
    # the transfer card, the right column (captain, chip, Worth a look, Money), then the pitch: Tab reaches the three
    # calls before the pitch's 15 players (audit A11-05); floodlit.CSS's grid puts the pitch under the transfer card
    assert raw.index("kpi-label'>Transfer<") < raw.index("kpi-label'>Captain<") < raw.index("kpi-label'>Chip") \
        < raw.index(">Worth a look<") < raw.index(">Money<") < raw.index(">My team<")
    card = re.search(r"kpi-label'>Captain</div>(.*?)</div></div>", raw).group(1)
    subs = re.findall(r"<div class='home-decision-sub'[^>]*>(.*?)</div>", card)
    # one line of why; the top 1,000's captaincy (top1k.captain_line, when data/top1k.json is this GW's) is its own, and
    # so is a Free Hit or Wildcard week's label for the squad that plays (batch 1: "Free Hit squad: captain Haaland")
    labels = ("Top 1,000 (GW", "Free Hit squad: captain", "Wildcard squad: captain")
    assert len([s for s in subs if not html.unescape(s).startswith(labels)]) == 1, card
    assert re.search(r"pts more than .+ as (Triple )?[Cc]aptain|picked for his higher ceiling|about level with|xPts =",
                     html.unescape(card)), card
    assert "Vice-captain:" in html.unescape(card)          # behind the ⓘ, not on a line of its own


# ── A1: styles first, in one block, nothing moves ───────────────────────────────────────────────────

def test_the_styles_go_in_one_block_that_takes_no_room():
    one = floodlit.one_style("<style>a{x:1}</style>", "b{y:2}", "<style>c{z:3}</style>")
    assert one == "<style>a{x:1}\nb{y:2}\nc{z:3}</style>"
    assert "st.markdown(floodlit.one_style(" in SRC and 'layout="wide"' not in SRC
    assert "inject_dropdown_overrides" not in SRC and "inject_global_styles" not in SRC


def test_the_main_box_never_moves_and_the_bars_keep_their_height():
    css = floodlit.CSS
    assert '[data-testid="stMainBlockContainer"] {' in css and "max-width: none" not in css.split(
        '[data-testid="stMainBlockContainer"] {')[1].split("}")[0]          # Streamlit's own box, untouched
    assert ".st-key-fl_bars { min-height:" in css and f"height: {floodlit.BAR_PX}px" in css
    assert f"height: {floodlit.BOTTOM_BAR_PX}px" in css and f"min-height: {floodlit.PITCH_TILE_PX}px" in css


# ── A2, A3: the top bar on one line ────────────────────────────────────────────────────────────────

def test_the_top_bar_never_wraps_and_shows_icons_only_where_names_dont_fit():
    css = floodlit.CSS
    bar_rules = [r for r in re.findall(r"[^{}]*\.st-key-fl_topbar[^{}]*\{[^{}]*\}", css)]
    assert not any("flex-wrap: wrap" in r for r in bar_rules), "the top bar wraps again"
    assert f"(max-width: {floodlit.TOPBAR_LABELS_PX - 1}px)" in css and "clip-path: inset(50%)" in css
    h = ui_html.team_header_html("Dexter", 1, 16, 61, False, 17, 51.9, 1895538)
    assert "<span class='fl-hdr-who'><span class='hdr-team'" in h      # the name over its points: a short header


# ── A4: tab rows on one line ───────────────────────────────────────────────────────────────────────

def _tab_label_lists() -> list[list[str]]:
    out = []
    for node in ast.walk(ast.parse(SRC)):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "tabs" and node.args:
            arg = node.args[0]
            if isinstance(arg, ast.List) and all(isinstance(e, ast.Constant) for e in arg.elts):
                out.append([e.value for e in arg.elts])
    return out


def test_every_row_of_tabs_fits_a_360_px_phone_and_never_wraps():
    lists = _tab_label_lists()
    assert lists
    gap = 16          # floodlit.CSS: the tab gap on a phone
    for labels in lists:
        width = sum(len(t) for t in labels) * TAB_CHAR_PX + gap * (len(labels) - 1)
        assert width <= PHONE_CONTENT_PX, (labels, width)
    assert "flex-wrap: nowrap !important; overflow-x: auto" in floodlit.CSS.split('[data-baseweb="tab-list"] {')[1]


# ── H2: the Money card ─────────────────────────────────────────────────────────────────────────────

def test_the_money_cards_figures_go_one_a_row_when_two_dont_fit():
    rule = floodlit.CSS.split(".fl-stats {")[1].split("}")[0]
    assert f"repeat(auto-fit, minmax({floodlit.STAT_MIN_PX}px, 1fr))" in rule


# ── H12, H13: the not-started screen ───────────────────────────────────────────────────────────────

@pytest.mark.smoke
def test_the_not_started_tables_use_short_names_and_go_through_show_table(monkeypatch, fresh_streamlit_cache):
    import fpl_phase1_model as p1

    def not_started(team_id, current_gw, history=None):
        raise p1.TeamNotStarted(team_id, int(current_gw) + 1)

    monkeypatch.setattr(p1, "fetch_transfer_info", not_started)
    at = _app()
    raw = _markdown(at)
    assert "plays its first gameweek" in " ".join(str(m.value) for m in at.markdown
                                                  if "fl-notice" in str(m.value) and "<style" not in str(m.value))
    tables = [d.value for d in at.dataframe]
    assert len(tables) == 4 and all(list(t.columns) == ["Player", "Team", "xPts"] for t in tables)
    teams = set().union(*(set(t["Team"]) for t in tables))
    assert teams and all(len(x) <= 4 for x in teams), teams                   # FPL's short club names
    assert raw.count("class='fl-rows'") >= 4                                  # each with its phone rows
