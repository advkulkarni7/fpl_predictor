"""The layout check's fixes (20 Dec 2026), part 3: what looked untidy, and polish. Each test fails on the code before.

IDs are the layout check's: A5 numbers and units, A6 Streamlit's colours, A7 the type scale, C1/C2 Chips, E1-E3 the
entry screen, G1-G5 Settings, H14/H15 the not-started screen, P3 stat cards, S1-S7 Season.
"""
import html
import re
import tomllib

import pytest

import floodlit
import ui_html
from conftest import ROOT, TEAM_ID, goto

SRC = (ROOT / "fpl_dashboard.py").read_text(encoding="utf-8")
UI = (ROOT / "ui_html.py").read_text(encoding="utf-8")
TYPE_SCALE_PX = {13, 15, 16, 22, 32}     # labels, card titles, body, big numbers, page title (the design brief)


def _app(page=None, team=TEAM_ID, gate=True):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.query_params["team_id"] = str(team)
    if gate:
        at.session_state["cfg_team_id"] = team
        at.session_state["entry_gate_done"] = True
    if page:
        goto(at, page)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def _text(at) -> str:
    return html.unescape(" ".join(str(m.value) for m in at.markdown if "<style" not in str(m.value)))


# ── A5: a number never split from its unit ────────────────────────────────────────────────────────

@pytest.mark.parametrize("plain, joined", [
    ("Safe Haaland (79% owned)", "Safe Haaland (79%\u00a0owned)"),
    ("Beats rolling by 1.1 pts over 6 GWs.", "Beats rolling by 1.1\u00a0pts over 6\u00a0GWs."),
    ("+0.1 pts for using now", "+0.1\u00a0pts for using now"),
    ("\u00a30.3M left", "\u00a30.3M\u00a0left"),
    ("Groß (4% owned, 5.1 xPts)", "Groß (4%\u00a0owned, 5.1\u00a0xPts)"),
    ("GW17: Saka \u2192 Palmer", "GW17: Saka \u2192 Palmer"),          # no unit after a number: unchanged
])
def test_a_number_and_its_unit_are_joined(plain, joined):
    assert ui_html.nowrap_units(plain) == joined


def test_cards_banners_and_stat_cards_keep_numbers_with_units():
    card = ui_html.call_card_html("Captain", "Haaland", [("2.4 ahead of Gabriel, 12.4 pts", "help")])
    assert "12.4\u00a0pts" in card
    assert "1.5\u00a0pts" in ui_html.decision_banner_html("T", "A", ["by 1.5 pts"])
    assert "16.0\u00a0pts in 6\u00a0GWs" in ui_html.identity_html("<svg></svg>", "Saka", "ARS", "16.0 pts in 6 GWs")


@pytest.mark.smoke
def test_chips_bench_upgrades_keep_each_number_with_its_unit():
    """Its '+1.7 pts' ended a line at 360 and 430 px on 21 Dec (layout check A5)."""
    line = next((t for t in (str(m.value) for m in _app("Use Chips").markdown) if t.startswith("Bench upgrades for GW")), None)
    if line is None:
        pytest.skip("no Bench Boost upgrades in today's data")
    assert " pts" not in line and "\u00a0pts" in line


# ── P3, S1, S3: stat cards in one grid ────────────────────────────────────────────────────────────

def test_stat_cards_are_one_grid_that_fits_as_many_a_row_as_the_width_allows():
    h = ui_html.stat_cards_html([{"label": "Team value", "value": "\u00a3103.3M", "delta": "GW1"},
                                 {"label": "Money", "value": "\u00a3101.1M", "delta": "+2.1 pts", "help": "why",
                                  "tone": "positive"}])
    assert h.startswith("<div class='fl-kpis'>") and h.count("class='kpi-block'") == 2
    assert "&#9432;" in h and "title='why'" in h and "+2.1\u00a0pts" in h
    rule = floodlit.CSS.split(".fl-kpis {")[1].split("}")[0]
    assert f"repeat(auto-fit, minmax({floodlit.KPI_MIN_PX}px, 1fr))" in rule
    assert 4 * floodlit.KPI_MIN_PX + 3 * 12 <= 768 - 48          # four in a row on a 768 px tablet (P3)


@pytest.mark.smoke
def test_season_has_no_streamlit_metric_cards_and_a_readable_value_chart():
    import json
    at = _app("Season Tracker")
    assert not at.metric, "Streamlit's metric cards are back (S1)"
    raw = _text(at)
    assert "class='fl-kpis'" in raw and "Team value and bank by GW" in raw
    charts = [json.loads(c.proto.spec) for c in at.get("plotly_chart")]
    value = next(c for c in charts if any(t.get("name") == "Bank" for t in c["data"]))
    assert value["layout"]["xaxis"]["tickprefix"] == "GW" and isinstance(value["data"][0]["x"][0], int)   # S4
    assert value["layout"]["yaxis"]["automargin"] and value["layout"]["legend"]["y"] > 1              # S5, S6
    first = min(value["data"][0]["x"])
    assert first - 1 < value["layout"]["xaxis"]["range"][0] < first     # no tick before the first GW ("GW0" at 390)


# ── A7: the type scale; no capitals or letter-spacing in labels ──────────────────────────────────

def test_every_font_size_in_the_pages_is_on_the_type_scale():
    sizes = re.findall(r"font-size: ?([0-9.]+)(px|rem|em)", SRC + UI)
    assert sizes
    off = sorted({f"{n}{u}" for n, u in sizes if u != "px" or int(float(n)) not in TYPE_SCALE_PX})
    assert not off, off


def test_no_label_is_set_in_capitals_or_spaced_out():
    for text in (SRC, UI):
        assert "text-transform: uppercase" not in text and "text-transform:uppercase" not in text
        assert not re.search(r"letter-spacing: ?0\.[1-9]", text)
    assert "VICE CAPTAIN" not in SRC and "section-header" not in SRC


# ── A6, C2: Streamlit's own parts in the Floodlit colours ─────────────────────────────────────────

def test_tables_code_expanders_and_placeholders_use_the_palette():
    theme = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))["theme"]
    assert theme["dataframeHeaderBackgroundColor"] == floodlit.CARD and theme["dataframeBorderColor"] == floodlit.BORDER
    assert theme["codeBackgroundColor"] == floodlit.PAGE
    css = floodlit.CSS
    assert '[data-testid="stExpander"] summary' in css and "background: var(--fl-card) !important" in css
    assert '[data-testid="stSkeleton"] {' in css


# ── A10, G4, G5: targets at least 44 px ───────────────────────────────────────────────────────────

def test_slider_knobs_dialog_close_and_help_icons_are_44_px_targets():
    css = floodlit.CSS
    knob = css.split('[data-baseweb="slider"] [role="slider"] {')[1].split("}")[0]
    assert f"width: {floodlit.TAP_PX}px" in knob and f"height: {floodlit.TAP_PX}px" in knob
    assert '[data-testid="stDialog"] button[aria-label="Close"]' in css
    assert '[data-testid="stTooltipIcon"]' in css
    assert "https://fantasy.premierleague.com/entry/12345" not in SRC   # the dialog's example isn't a tiny link


# ── C1: no page sends you to My Squad ─────────────────────────────────────────────────────────────

@pytest.mark.smoke
def test_chips_never_mentions_my_squad():
    at = _app("Use Chips")
    words = _text(at) + " ".join(str(c.value) for c in at.caption) + " ".join(str(i.value) for i in at.info)
    assert "My Squad" not in words


# ── G1, G3: Settings ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.smoke
def test_settings_shows_the_data_status_once_and_the_id_hint_above_its_box():
    at = _app("Settings")
    status = _text(at).count("Data as of") + sum("Data as of" in str(c.value) for c in at.caption)
    assert status == 1, status
    hint = next(i for i, c in enumerate(at.caption) if "fantasy.premierleague.com/entry" in str(c.value))
    assert hint == 0                                                    # the first caption: above the ID box
    assert f".st-key-fl_settings {{ max-width: {floodlit.SETTINGS_MAX_PX}px; }}" in floodlit.CSS


# ── E2, E3: the entry screen ──────────────────────────────────────────────────────────────────────

@pytest.mark.smoke
def test_a_link_with_a_bad_team_id_says_so_on_the_entry_screen():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.query_params["team_id"] = "abc"
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert any("isn't a team ID" in str(w.value) for w in at.warning), [str(w.value) for w in at.warning]
    raw = " ".join(str(m.value) for m in at.markdown)
    assert "letter-spacing:0.12em" not in raw and "FPL website" in " ".join(str(b.label) for b in at.get("link_button"))


# ── H14, H15: the not-started screen ──────────────────────────────────────────────────────────────

@pytest.mark.smoke
def test_the_not_started_screen_has_its_data_status_and_one_way_of_writing_the_deadline(monkeypatch, fresh_streamlit_cache):
    import fpl_phase1_model as p1

    def not_started(team_id, current_gw, history=None):
        raise p1.TeamNotStarted(team_id, int(current_gw) + 1)

    monkeypatch.setattr(p1, "fetch_transfer_info", not_started)
    at = _app()
    raw = _text(at)
    assert "Data as of" in raw or "Data age unknown" in raw                          # H14
    info = html.unescape(" ".join(str(m.value) for m in at.markdown
                                  if "fl-notice" in str(m.value) and "<style" not in str(m.value)))   # the notice
    assert "plays its first gameweek" in info and not re.search(r"\d{4}-\d\d-\d\d \d\d:\d\d UTC", info)   # H15
