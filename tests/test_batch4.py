"""Batch 4 (23 Dec 2026), from the audit (docs/AUDIT_2026-12-22.md): the Medium and Low findings that are display,
text, layout, accessibility, docs and tests. Each test fails on the code before the fix. Nothing here changes a
transfer, captain or chip call, or a projection.
"""
import ast
import html
import json
import re
import sys
import tomllib
from datetime import datetime, timezone

import pandas as pd
import pytest

import app_nav
import floodlit
import planner
import top1k
import transfer_maths as tm
import transfer_view as tv
import ui_html
from conftest import ROOT, TEAM_ID

SRC = (ROOT / "fpl_dashboard.py").read_text(encoding="utf-8")


# ── A1-01: tests that skipped on most days ────────────────────────────────────────────────────────

def test_the_freshness_smoke_tests_no_longer_skip_on_the_day():
    src = (ROOT / "tests" / "test_freshness_label.py").read_text(encoding="utf-8")
    assert "pytest.skip" not in src and "no deadline in the last 29 h" not in src


# ── A4-01 (and A14-08's part): Home's call card says what Transfers' says ──────────────────────────

def _close_call_result():
    """54837's kind of week: use and roll 0.29 pts apart over the plan (a near tie), the planner's pick 'use'."""
    def week(gw, moves):
        return planner.Week(gw, None, moves, 1, 0, 60.0, [], None, [])
    use = planner.Plan([week(17, [(1, 2)]), week(18, [])], 336.45, 337.45, 1)
    roll = planner.Plan([week(17, []), week(18, [(1, 2)])], 336.16, 337.16, 1)
    return {"use": use, "roll": roll, "call": "use", "close": False, "precise": True}


def test_home_and_transfers_draw_the_call_cards_lines_from_one_list():
    names = {1: "Jacquet", 2: "Gabriel"}
    result = _close_call_result()
    label, reasons = planner.transfer_call(result, 1, names)
    move = planner.first_week_line(result, names)
    lines = tv.call_card_lines(move, reasons[0], reasons, "help")
    assert label == planner.CLOSE_CALL_LABEL and lines[0] == "GW17: Jacquet \u2192 Gabriel."
    # the close-call line, which Home left out (it showed the plans' totals line instead)
    assert any(isinstance(x, str) and "closer than the projections can tell apart" in x for x in lines), lines
    assert not any(str(x).startswith("Use now") for x in lines)
    # a margin line keeps its ⓘ
    beats = ["Beats rolling by 1.5 pts over 6 GWs.", "Use now: 330.0 pts over 6 GWs \u00b7 Roll: 328.5 pts over 6 GWs",
             "GW17: Saka \u2192 Palmer."]
    assert tv.call_card_lines("GW17: Saka \u2192 Palmer.", beats[0], beats, "help") == [
        "GW17: Saka \u2192 Palmer.", ("Beats rolling by 1.5 pts over 6 GWs.", "help")]
    # both pages build the card with it, and nothing else builds its lines
    assert SRC.count("transfer_view.call_card_lines(") == 2
    assert "[transfer_move, (transfer_compare, PLAN_TOTALS_HELP)" not in SRC


def test_homes_card_test_compares_the_whole_card():
    src = (ROOT / "tests" / "test_home.py").read_text(encoding="utf-8")
    assert '_whole_card(at, "Transfer") == home_card' in src


# ── A4-03: Single moves say their figures are the gain to your best XI ────────────────────────────

def test_single_moves_say_they_count_the_gain_to_your_best_xi():
    note = tv.SINGLE_MOVES_NOTE
    assert "best XI" in note and "bench adds nothing" in note and "Why this transfer" in note
    assert f"{tm.HORIZON_GWS} GWs" in note
    title = SRC.index("<div class='fl-card-title'>Single moves</div>")
    assert "transfer_view.SINGLE_MOVES_NOTE" in SRC[title:title + 300]


# ── A4-04: one rounding, at display ───────────────────────────────────────────────────────────────

def test_why_this_transfer_adds_the_unrounded_weeks_and_rounds_once():
    # Evanilson's weeks: 2.94 3.16 3.33 2.66 3.84 2.94 = 18.87, shown 18.9 (the rounded weeks added: 18.8)
    pts = [2.94, 3.16, 3.33, 2.66, 3.84, 2.94]
    row = pd.Series({"team_id": 1, **{f"p{g}": p for g, p in zip(range(17, 23), pts)}})
    rows = tv.why_rows(row, {g: f"p{g}" for g in range(17, 23)}, [], {})
    assert [r["pts"] for r in rows] == pts                                   # unrounded
    other = [{"gw": g, "fixture": "x", "pts": 0.0} for g in range(17, 23)]
    h = ui_html.why_html(("", "Evanilson", ""), ("", "Other", ""), rows, other)
    assert "<td><b>18.9</b></td>" in h and "<b>2.9</b>" in h and "18.8" not in h
    assert f"title='{ui_html.safe_text(ui_html.WHY_TOTAL_HELP)}'" in h and "&#9432;" in h
    assert "<b>-0.0</b>" not in ui_html.why_html(("", "A", ""), ("", "B", ""), [{"gw": 17, "fixture": "x", "pts": -0.01}],
                                                 [{"gw": 17, "fixture": "x", "pts": 0.0}])


def test_the_top_1000_column_is_never_cut_down_and_still_sorts():
    """Players' column showed 99 for 99.8% (cut down to a whole number). It now shows his unrounded share to one
    decimal (99.8%), a number so the column still sorts; the cards and his page say '>99%' (top1k.pct_text)."""
    assert top1k.pct_text(99.8) == ">99%" and top1k.pct_text(0.3) == "<1%" and top1k.pct_text(78.0) == "78%"
    assert '{"top1k": pool["player_id"].map(lambda p: top1k.owned_pct(TOP1K, p))}' in SRC
    assert 'format="%.1f%%", help=f"The share of the top 1,000 managers' in SRC and "top1k.whole_pct(" not in SRC


def test_players_points_are_one_decimal():
    assert 'ONE_DECIMAL_POINTS = {c: st.column_config.NumberColumn(format="%.1f") for c in ("xPts", HORIZON_PTS, ' \
           '"pts/£M")}' in SRC
    assert SRC.count("**ONE_DECIMAL_POINTS") == 3                    # Players' table, its shortlist, Fixtures' targets
    players = SRC[SRC.index('elif page == "Scout":'):SRC.index('elif page == "Season Tracker"')]
    for two in (":.2f}", "%.2f", ":.2f\""):
        assert two not in players, two
    assert '"Pts/£M"' not in SRC                                       # one spelling: pts/£M


# ── A4-05, A10-02: Players' stat cards and the Value chart (the app, FPL's data) ─────────────────────

@pytest.mark.smoke
def test_players_cards_chart_and_table_say_their_sets_in_one_style(fresh_streamlit_cache):
    from streamlit.testing.v1 import AppTest
    from conftest import goto
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.query_params["team_id"] = str(TEAM_ID)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    goto(at, "Scout")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    raw = html.unescape(" ".join(str(m.value) for m in at.markdown))
    cards = re.findall(r"<div class='kpi-label'>([^<]*)</div><div class='kpi-value'[^>]*>([^<]*)</div>"
                       r"<div class='kpi-delta'>([^<]*)</div>", raw)
    by = {k: (v, d) for k, v, d in cards}
    assert re.fullmatch(r"£\d+\.\dM", by["Median Price"][0]), by                      # A10-02: £4.9M
    assert re.fullmatch(r"\d+\.\d", by["Avg xPts"][0]) and re.fullmatch(r"\d+\.\d", by["Top xPts"][0]), by
    assert re.fullmatch(r"All \d+ shown", by["Median Price"][1]), by                  # A4-05: its set
    notes = " ".join(str(a.get("text", "")) for c in at.get("plotly_chart")
                     for a in json.loads(c.proto.spec).get("layout", {}).get("annotations", []))
    assert "Median price of active players (£" in notes and "Median xPts of active players (" in notes, notes
    assert "Reference lines use active-player medians only (xPts > 0.5)" in " ".join(str(c.value) for c in at.caption)
    assert not re.search(r"#\d</span>\s*<span class='xi-role'>\d+\.\d\d ", raw)       # Top Picks: one decimal
    assert "<div class='fl-card-title'>Scout</div>" not in raw                         # A14-10: the old name
    # the table's phone rows: points to one decimal
    rows = raw[raw.index("class='fl-rows'"):]
    assert re.search(r"xPts</span> \d+\.\d<", rows) and not re.search(r"(xPts|pts)</span> \d+\.\d\d", rows)
    tops = [d.value for d in at.dataframe if any(str(c).startswith("Top 1k GW") for c in d.value.columns)]
    if tops:                                                                         # this gameweek's file is there
        col = next(c for c in tops[0].columns if str(c).startswith("Top 1k GW"))
        # a number (the column sorts by it), unrounded: 99.8 is never cut down to 99 (shown "99.8%")
        assert pd.api.types.is_float_dtype(tops[0][col]), tops[0][col].dtype
        assert (tops[0][col] % 1 != 0).any(), tops[0][col].head()


# ── A6-04: an unknown page keeps the team in the URL ──────────────────────────────────────────────

def test_an_unknown_page_is_told_from_the_apps_pages():
    pages = {"h0": "", "h1": "transfers", "h2": "players"}
    assert app_nav.unknown_page(None, "nonexistent", pages)
    assert app_nav.unknown_page("", "home", pages)                   # Home's own path is "/", as Streamlit has it
    assert app_nav.unknown_page("stale-hash", None, pages)
    for asked in ((None, None), ("", ""), (None, "transfers"), ("h2", None), ("h1", "transfers")):
        assert not app_nav.unknown_page(*asked, pages), asked
    # the dashboard sends the team back to the URL when Streamlit opens Home for an unknown page
    i = SRC.index("app_nav.unknown_page(")
    assert 'st.query_params["team_id"] = st.query_params["team_id"]' in SRC[i:i + 500]
    assert SRC.index("_nav_page = st.navigation(") < i < SRC.index("_nav_page.run()")


# ── A9-02, A9-04, A9-05, A11-02: phone layout ─────────────────────────────────────────────────────

def test_fixtures_gw_range_shows_its_values_in_its_label_as_players_sliders():
    assert '.st-key-px_filters [data-testid="stSliderThumbValue"], .st-key-fp_gws [data-testid="stSliderThumbValue"]' \
        in SRC
    assert '.st-key-px_filters [data-baseweb="slider"], .st-key-fp_gws [data-baseweb="slider"]' in SRC
    assert 'f"GW range GW{int(_gw_lo)}"' in SRC


def test_a_phone_rows_number_stays_with_its_unit():
    h = ui_html.row_html({"Chip": "Free Hit", "Why": "+2.8 pts (vs your best XI) \u00b7 +0.5 over 6 GWs (the GW19 "
                                                      "move isn't made)"}, "Chip", ["Why"], {}, {})
    assert "+0.5 over 6\u00a0GWs" in h and "+2.8\u00a0pts" in h
    # planner's own text is unchanged (the AI reads it)
    assert planner.plan_gain_text({"pts": 0.5, "why": "", "gws": 6}).endswith("over 6 GWs")


def test_the_phone_bar_is_no_wider_than_the_screen():
    bar = floodlit.CSS.split(".st-key-fl_bottombar { display: flex !important;")[1].split("}")[0]
    assert "width: auto !important" in bar and "left: 0; right: 0" in bar


def test_radios_and_switches_are_44_px_on_phones():
    phone = [b for b in floodlit.CSS.split(f"@media (max-width: {floodlit.PHONE_MAX_PX}px)") if "stCheckbox" in b]
    assert phone, "no phone rule for switches"
    assert (f'.stRadio [role="radiogroup"] label, .stCheckbox label {{ min-height: {floodlit.TAP_PX}px; '
            f'align-items: center !important; }}') in phone[0]
    # not the multiselect's chips: 44 px chips made Fixtures' team list grow after it drew (a layout shift)
    assert '.stMultiSelect [data-baseweb="tag"] { min-height' not in floodlit.CSS
    assert floodlit.RADIO_PHONE_PX == 116                              # Fixtures' radio held at its new height


# ── A10-04: the deadline names its time zone ──────────────────────────────────────────────────────

@pytest.mark.parametrize("zone,text", [
    ("America/New_York", "06:00\u00a0EST"), ("Europe/London", "11:00\u00a0GMT"), ("Asia/Kolkata", "16:30\u00a0IST"),
    ("Asia/Dubai", "15:00\u00a0UTC+4"), ("America/Sao_Paulo", "08:00\u00a0UTC\u22123"),
    ("Asia/Kathmandu", "16:45\u00a0UTC+5:45"), (None, "11:00\u00a0UTC"), ("Not/AZone", "11:00\u00a0UTC")])
def test_the_deadline_says_its_time_zone(zone, text):
    d = datetime(2026, 12, 26, 11, 0, tzinfo=timezone.utc)
    assert ui_html.deadline_long_text(d, zone) == f"Deadline Saturday 26 December at\u00a0{text}"


# ── A11-03: the fixture grid's text contrast ──────────────────────────────────────────────────────

def _contrast(a: str, b: str) -> float:
    def lum(h):
        c = [int(h.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        c = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_every_difficulty_colour_has_readable_text():
    for band, (cell, text) in floodlit.FDR_COLOURS.items():
        assert _contrast(cell, text) >= 4.5, (band, cell, text, round(_contrast(cell, text), 2))
    sys.path.insert(0, str(ROOT / "tools" / "ui_audit"))
    import layout_checks as lc
    assert all(lc.near_palette(lc.hex_rgb(bg)) for bg, _ in floodlit.FDR_COLOURS.values())   # the check knows it


# ── A13-03, A13-04, A13-05: security ──────────────────────────────────────────────────────────────

def test_a_crash_shows_visitors_the_error_type_only():
    cfg = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert cfg["client"]["showErrorDetails"] == "type"


def test_the_links_text_in_a_notice_is_letters_and_digits_only():
    assert ui_html.link_word("[x](https://evil.example)") == "xhttpsevilexample"
    assert ui_html.link_word("**bold** www.evil.com") == "boldwwwevilcom" and ui_html.link_word(None) == ""
    assert len(ui_html.link_word("a" * 50)) == 20
    gate = SRC[SRC.index("def render_entry_gate"):SRC.index("def render_entry_gate") + 1500]
    assert "ui_html.link_word(_bad_id)" in gate and "_bad_id[:20]" not in gate
    assert "ui_html.link_word(_asked)" in SRC                         # the player page's notice: the same helper


@pytest.mark.smoke
def test_a_crafted_link_shows_no_link_in_the_entry_screens_notice():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.query_params["team_id"] = "[click](https://evil.example)"
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    warn = [str(w.value) for w in at.warning if "isn't a team ID" in str(w.value)]
    assert warn and "](" not in warn[0] and "https://" not in warn[0], warn


def test_claudes_local_folder_is_ignored():
    assert ".claude/" in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()


# ── A14-05: a chip played for the next GW isn't seen ──────────────────────────────────────────────

def test_the_pending_transfers_notice_says_a_chip_played_this_gw_isnt_seen():
    t = ui_html.pending_transfers_text(["Saka \u2192 Palmer", "Gabriel \u2192 Saliba"], 17, 0, 4)
    assert t == ("Includes the 2 transfers you've made for GW17: Saka \u2192 Palmer, Gabriel \u2192 Saliba. 0 free "
                 "transfers left, \u22124 hit taken (unless you've played a Wildcard or Free Hit this GW).")
    assert ui_html.pending_transfers_text(["A \u2192 B"], 17, 1, 0).endswith(
        "1 free transfer left (unless you've played a Wildcard or Free Hit this GW).")
    assert "st.info(ui_html.pending_transfers_text(" in SRC


# ── A14-10: today's page names ────────────────────────────────────────────────────────────────────

OLD_NAMES = ("Transfer Planner", "Take a Hit", "Scout", "Use Chips", "Season Tracker", "Fixture Planner", "My Squad")
APP_MODULES = ("fpl_dashboard", "planner", "transfer_maths", "chip_planner", "ui_html", "transfer_view", "team_view",
               "captain_view", "player_view", "season_record", "news", "top1k", "fpl_phase7_analyst", "app_nav")


def _user_strings(module: str) -> list[str]:
    """Every string in a module's code that isn't a docstring, an internal page name (app_nav.PAGE_OF's, the pages'
    keys) or a comment."""
    tree = ast.parse((ROOT / f"{module}.py").read_text(encoding="utf-8"))
    docs = {id(n.body[0].value) for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and n.body
            and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    keys = set(app_nav.PAGE_OF.values()) | set(app_nav.WHERE)
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
            and id(n) not in docs and n.value.strip() not in keys]


def test_no_old_page_name_in_what_users_read():
    found = [(m, s) for m in APP_MODULES for s in _user_strings(m) if any(o in s for o in OLD_NAMES)]
    assert not found, found
    # a title that is exactly a page's key: "Scout" over Players' first card
    assert not re.search(r"render_section_header\(\"(" + "|".join(OLD_NAMES) + r")\"\)", SRC)
    assert planner.wildcard_call(None, 19) == ("Hold", "Planned on Transfers")
    assert tm.recommendation(0.0, 0, None, False, None)[1] == [
        "No free transfers left: any move costs a \u22124 hit (see Moves worth a hit on Transfers)."]


# ── A14-12: dead code ─────────────────────────────────────────────────────────────────────────────

def test_the_quick_check_wording_and_homes_unplanned_chip_branch_are_gone():
    r = _close_call_result()
    r.update(use=planner.Plan(r["use"].weeks, 340.0, 341.0, 1), close=True, precise=False)
    label, reasons = planner.transfer_call(r, 1, {})
    assert label == "BORDERLINE" and not any("quick check" in x for x in reasons)
    assert "week_planned" not in SRC and ", _planned = " not in SRC
    assert "def week_plan_and_chips(schedule: dict | None, compute: bool) -> tuple[dict | None, dict | None]:" in SRC
