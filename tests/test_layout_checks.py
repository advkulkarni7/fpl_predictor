"""The layout check's checks (20 Dec 2026, its section 4), part 5: the browser checks in tools/ui_audit/layout_checks.py
(run by capture.py --only layout) have their helpers tested here, and what needs no browser is checked on every page
with AppTest, so none of the layout check's mistakes can come back unseen."""
import html
import os
import re
import sys
from pathlib import Path

import pytest

import floodlit
import photos
from conftest import ROOT, TEAM_ID, goto

sys.path.insert(0, str(ROOT / "tools" / "ui_audit"))
import layout_checks as lc  # noqa: E402

SRC = (ROOT / "fpl_dashboard.py").read_text(encoding="utf-8")
DATA_DIR = Path(os.environ.get("FPL_DATA_DIR") or ROOT / "data")    # the data the app under test reads
CHECKS_SRC = (ROOT / "tools" / "ui_audit" / "layout_checks.py").read_text(encoding="utf-8")
CAPTURE_SRC = (ROOT / "tools" / "ui_audit" / "capture.py").read_text(encoding="utf-8")
# every kind of mistake in the layout check's section 4, by the name its check goes by
REPORT_CHECKS = ("phone_row_links", "column_holes", "layout_shift", "top_bar", "tab_rows", "card_overflow",
                 "broken_images", "chart_text", "table_scroll", "old_style", "details_close", "split_units",
                 "off_palette", "off_scale_type", "small_taps", "status_line", "gaps", "first_screen",
                 "bad_team_id", "safe_area")
PAGES = ["Home", "Transfer Planner", "Use Chips", "Scout", "Fixture Planner", "Player", "Season Tracker", "Settings",
         "More"]


# ── every kind of mistake has its check, and capture.py fails on them ─────────────────────────────

@pytest.mark.parametrize("name", REPORT_CHECKS)
def test_every_kind_of_mistake_in_the_report_has_a_check(name):
    doc = lc.__doc__
    assert f"  {name} " in doc, f"{name} isn't listed in layout_checks' doc"
    assert f"out.{name} = " in CHECKS_SRC or f'"{name}"' in CHECKS_SRC or f"def check_{name}(" in CHECKS_SRC, name


def test_capture_runs_the_layout_checks_and_fails_when_they_find_a_problem():
    assert '"layout", "all"' in CAPTURE_SRC and "layout_checks.run(" in CAPTURE_SRC
    assert "layout_checks.problems(" in CAPTURE_SRC and "sys.exit(1)" in CAPTURE_SRC


def test_the_checks_also_cover_the_other_teams_and_states():
    # the not-started team's Home shifted 0.16-0.36 while the checks only loaded team 5558831
    run_src = CHECKS_SRC.split("def run(")[1]
    assert "check_other_teams(pw, base, others, stub_base, stub_team)" in run_src
    assert "args.others" in CAPTURE_SRC and "11452068" in CAPTURE_SRC.split("OTHER_TEAMS = ")[1].split("\n")[0]
    other = CHECKS_SRC.split("def check_other_teams(")[1].split("\ndef ")[0]
    assert '("entry", base, None' in other and '("abc", base, "abc"' in other and "STUB_WEEKS" in other
    assert "check_layout_shift(pw, base, t, size)" in other
    assert '(("entry", None), ("abc", "abc"))' in other and 'check_layout_shift(\n                pw, base, team, size, {"home": ""})' in other
    assert all(lc.SIZES[s][2] == "chromium" for s in lc.OTHER_SHIFT_SIZES)       # WebKit can't measure layout shift
    assert set(lc.STUB_PAGES) <= set(lc.PAGES)


# ── A2, A3: the top bar at its own height, everything inside it ───────────────────────────────────────

def test_the_top_bar_keeps_its_height_in_its_slot():
    # in the bars' slot Streamlit's flex: 1 1 0% shrank the bar to 37 px and the 44 px tabs stuck out of it
    bar = floodlit.CSS.split(".st-key-fl_topbar { z-index: 999980;")[1].split("}")[0]   # the bar's own rule
    assert f"height: {floodlit.BAR_PX}px" in bar and "flex: 0 0 auto !important" in bar
    assert floodlit.BAR_PX >= floodlit.TAP_PX


def test_the_top_bar_reads_fpl_analytics_wherever_the_tab_names_show():
    """21 Dec: the full name wherever it fits, with the AI Analyst's tab too (it read "FPL" at every width with it);
    shortened only in width bands below where the tabs show their names (measured with a 20-character team name)."""
    import app_nav
    css = floodlit.CSS
    short = re.findall(r"@media ([^{]*)\{\s*\.st-key-fl_topbar[^{]*\.fl-brand b \{ display: none; \}", css)
    assert short and css.count(".fl-brand b { display: none; }") == len(short)    # only inside width bands
    gone = re.findall(r"@media ([^{]*)\{\s*\.st-key-fl_topbar[^{]*> div:first-child \{ display: none !important; \}", css)
    for media in short + gone:
        widths = [int(w) for w in re.findall(r"max-width: (\d+)px", media)]
        assert widths and max(widths) < floodlit.TOPBAR_LABELS_PX, media             # never where the names show
    assert ".st-key-fl_nav_analyst { min-width:" in css                    # its width kept while it loads (A1)
    assert set(floodlit.TAB_WIDTHS_PX) >= set(app_nav.laptop_tabs(True))
    assert "overflow: hidden" in css.split(".fl-hdr-who {")[1].split("}")[0]           # a long team name ends in "..."


def test_the_top_bar_stays_at_the_top_on_laptops_and_the_phones_header_scrolls_away():
    # it never stuck (Streamlit's wrappers): fixed from 640 px up, in line with the content; phones unchanged
    css = floodlit.CSS
    rule = ('[data-testid="stLayoutWrapper"]:has(> .st-key-fl_bars) { position: fixed !important; top: 0 !important; '
            'left: auto !important;')
    at = css.index(rule)
    assert css.rfind(f"@media (min-width: {floodlit.PHONE_MAX_PX + 1}px)", 0, at) > css.rfind("@media (max-width", 0, at)
    assert f"calc((min({floodlit.STREAMLIT_BOX_PX}px, 100vw)" in css[at:].split("}")[0]   # in line with the content
    assert "position: sticky" not in css                          # the old rules that never worked are gone
    phone = css.split(f"@media (max-width: {floodlit.PHONE_MAX_PX}px)")
    assert all("position: fixed" not in part.split(".st-key-fl_topbar", 1)[-1].split("}")[0] for part in phone[1:])


def test_the_scrolled_bar_rule():
    ok = {"top": 0, "left": 83, "right": 1283, "scrolled": 600, "title": 107}
    assert lc.sticky_problems(1366, ok, phone=False) == []
    assert lc.sticky_problems(1366, {**ok, "top": -600}, phone=False) == ["1366 px: the top bar scrolled away (top -600)"]
    assert lc.sticky_problems(1366, {**ok, "left": 90}, phone=False)[0].startswith("1366 px: the top bar isn't in line")
    assert lc.sticky_problems(390, {**ok, "top": -600}, phone=True) == []
    assert lc.sticky_problems(390, ok, phone=True) == ["390 px: the phone's header stayed at the top (0)"]
    assert lc.sticky_problems(1366, {**ok, "scrolled": 0}, phone=False)[0].startswith("1366 px: the page didn't scroll")
    assert "sticky_problems(w, p.evaluate(STICKY_JS)" in CHECKS_SRC.split("def check_top_bar(")[1].split("\ndef ")[0]


def test_the_top_bar_check_sweeps_with_the_ai_analysts_tab_and_finds_what_is_clipped():
    assert "'clipped: '" in lc.TOP_BAR_JS
    assert "check_top_bar(pw, analyst_base, team, analyst=True)" in CHECKS_SRC.split("def run(")[1]
    assert "--analyst-base" in CAPTURE_SRC and "args.analyst_base" in CAPTURE_SRC


def test_the_top_bar_check_looks_up_and_down_and_at_the_phone_sizes():
    assert "q.top < br.top - 1" in lc.TOP_BAR_JS and "q.bottom > br.bottom + 1" in lc.TOP_BAR_JS
    assert '[data-testid="stPageLink"] a' in lc.TOP_BAR_JS                     # the tab's pill, not only its text
    assert "BAR_PHONE_WIDTHS" in CHECKS_SRC.split("def check_top_bar(")[1].split("\ndef ")[0]
    assert all(lc.SIZES[str(w)][3] for w in lc.BAR_PHONE_WIDTHS)


# ── A1 on a first visit: Streamlit's raw-HTML chunk loads after the first elements can arrive ────────────────
# (Chrome measured 0.1-0.78 on Home at 360 and 1024 px with a fresh browser: the bars and Home's title drew before
# the CSS applied, and the page's block, the bars and the title moved when it did)

def test_nothing_is_drawn_unstyled_and_nothing_in_the_page_moves_when_the_css_applies():
    top = SRC.split('TOP_SLOT = st.container(key="fl_top", height=1, border=False)')
    assert len(top) == 2 and top[1].lstrip().startswith(
        "with TOP_SLOT:\n    PAGE_HEAD = st.empty()\n    st.markdown(floodlit.one_style(")      # the head first, then the CSS
    assert "with PAGE_HEAD.container():          # in the page's top slot (render_entry_gate)\n        render_entry_gate()" in SRC
    assert "st.columns(" not in SRC.split("def render_entry_gate():")[1].split("\ndef ")[0].split("st.columns(2)")[0]
    assert 'with st.container(key="fl_bars", height=1, border=False):' in SRC              # held at 1 px
    head = SRC.split('if section == "home":\n    with TOP_SLOT:')[1].split("\ndef ")[0]
    assert "_head.markdown(_wide(HOME_HEAD_HTML + (ui_html.plan_wait_html(" in head        # one element
    clear = SRC.split("def _clear_wait() -> None:")[1].split("\ndef ")[0]
    assert "PLAN_WAIT.markdown(_wide(HOME_HEAD_HTML)" in clear                             # the title stays
    css = floodlit.CSS
    block = '[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"]'
    assert f"{block} > *, .fl-wide {{ max-width: none !important;" in css                  # widened from inside
    assert '[data-testid="stMainBlockContainer"] { padding-bottom: 48px !important; }' in css  # Streamlit's top kept
    assert f'{block} > [data-testid="stLayoutWrapper"]:has(> .st-key-fl_top) {{\n  width: 100% !important; margin-left: 0 !important; }}' in css
    assert ('[data-testid="stLayoutWrapper"]:has(> .st-key-fl_bars) { position: absolute !important; '
            f"top: -{floodlit.STREAMLIT_TOP_PX}px;") in css
    assert ('[data-testid="stLayoutWrapper"]:has(> .st-key-fl_top):not(:has(.fl-title, .fl-wait-wrap, '
            '.st-key-entry_gate_card, .fl-notice)) {\n  display: none') in css


def test_the_phones_tab_bar_is_drawn_once_the_page_is_on_a_sessions_first_run():
    assert SRC.count("draw_bottom_bar()") == 3 + 1                         # its def, at once, in _stop, at the end
    assert 'if st.session_state.get("_bottom_bar_seen"):' in SRC.split("HEADER_SLOT, BOTTOM_SLOT = render_nav_bars(")[1][:120]
    assert "draw_bottom_bar()" in SRC.split("def _stop() -> None:")[1].split("\n    st.stop()")[0]
    assert SRC.rstrip().endswith("draw_bottom_bar()         # on a session's first run, once the page is drawn")
    after_bars = SRC.split("HEADER_SLOT, BOTTOM_SLOT = render_nav_bars(")[1]
    assert after_bars.count("\n    st.stop()") == 1 and "st.stop()\n" not in after_bars.replace(
        "\n    st.stop()\n", "", 1)                                         # every exit goes through _stop


@pytest.mark.smoke
@pytest.mark.parametrize("started", [True, False])
def test_the_phones_tab_bar_is_there_after_a_first_run_and_after_one_that_stops_early(monkeypatch, started):
    import fpl_phase1_model as p1
    from streamlit.testing.v1 import AppTest
    if not started:
        def not_started(team_id, current_gw, history=None):
            raise p1.TeamNotStarted(team_id, int(current_gw) + 1)
        monkeypatch.setattr(p1, "fetch_transfer_info", not_started)
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.query_params["team_id"] = str(TEAM_ID)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    labels = [str(p.proto.label) for p in at.get("page_link")]
    assert labels.count("More") == 1 and labels.count("Home") == 2, labels   # the bottom bar's five tabs, once
    assert at.session_state["_bottom_bar_seen"]


# ── A1 on the not-started screen (11452068): nothing drawn under Home's placeholder, tables at their height ──

def test_the_pages_that_stop_early_take_homes_placeholder_down_before_they_draw():
    load = SRC.split("data = load_all_data(int(team_id_input), team_refresh_n())")[1]
    assert load.index("_clear_wait()") < load.index("notice_in_top_slot(team_not_started_line(")
    assert load.index("_clear_wait()") < load.index("notice_in_top_slot(_line)")
    missing = SRC.split('if data.get("projections_missing"):')[1]
    assert missing.index("_clear_wait()") < missing.index("st.info(PROJECTIONS_MISSING_NOTICE)")


@pytest.mark.smoke
def test_the_not_started_notice_comes_with_the_css_in_the_pages_top_slot(monkeypatch, fresh_streamlit_cache):
    """As an st.info it was painted before the CSS, in Streamlit's narrow column, and moved when the CSS applied:
    layout shift 0.133 on Settings with the AI Analyst's tab (21 Dec)."""
    import fpl_phase1_model as p1
    from streamlit.testing.v1 import AppTest

    def not_started(team_id, current_gw, history=None):
        raise p1.TeamNotStarted(team_id, int(current_gw) + 1)
    monkeypatch.setattr(p1, "fetch_transfer_info", not_started)
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.query_params["team_id"] = str(TEAM_ID)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    goto(at, "Settings")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert not any("first gameweek" in str(i.value) for i in at.info)               # no st.info: painted early
    notice = [str(m.value) for m in at.markdown if "fl-notice" in str(m.value) and "<style" not in str(m.value)]
    assert len(notice) == 1 and notice[0].startswith("<div class='fl-wide'><div class='fl-notice'>")
    assert "plays its first gameweek" in notice[0]
    body = SRC.split("def notice_in_top_slot(")[1].split("\ndef ")[0]
    assert "with TOP_SLOT:" in body                                                  # held with the CSS until it applies
    assert ":not(:has(.fl-title, .fl-wait-wrap, .st-key-entry_gate_card, .fl-notice))" in floodlit.CSS   # shown there


@pytest.mark.smoke
@pytest.mark.parametrize("page", ["Home", "Season Tracker"])
def test_the_fpl_isnt_answering_notice_is_drawn_in_the_pages_top_slot(page, monkeypatch, fresh_streamlit_cache):
    """Like the not-started notice: an st.info was painted before the CSS and jumped when it applied."""
    import requests
    import fpl_phase1_model as p1
    from streamlit.testing.v1 import AppTest
    from conftest import notices

    def timeout(*_a, **_k):
        raise requests.Timeout("Read timed out (15 s)")
    monkeypatch.setattr(p1, "fetch_transfers", timeout)
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    goto(at, page)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert not any("isn't answering" in str(i.value) for i in at.info)              # no st.info: painted early
    raw = [str(m.value) for m in at.markdown if "fl-notice" in str(m.value) and "<style" not in str(m.value)]
    assert len(raw) == 1 and raw[0].startswith("<div class='fl-wide'><div class='fl-notice'>"), raw
    assert notices(at) == ["FPL isn't answering right now, so there's no advice until it does. "
                           "Try again in a few minutes."]


def test_the_ai_tab_case_stays_in_the_layout_check():
    assert lc.NOT_STARTED_TEAM == 11452068 and lc.ANALYST_SHIFT_PAGES == ("settings", "season")
    assert lc.ANALYST_SHIFT_SIZE == "1366" and lc.COLD_LOADS == 3
    run = CHECKS_SRC[CHECKS_SRC.index("def run("):]
    assert ('res["global"]["analyst_shift"] = check_cold_shift(pw, analyst_base, NOT_STARTED_TEAM, ANALYST_SHIFT_SIZE,'
            in run)


def test_the_team_free_tables_keep_their_height_while_streamlit_loads_them():
    body = SRC.split("def _render_projections_without_team(")[1].split("\ndef ")[0]
    assert 'st.container(key="fl_top_proj")' in body and "height=floodlit.TOP_TABLE_PX" in body
    rule = '.st-key-fl_top_proj [class*="st-key-fl_wide_"] { min-height: ' + f"{floodlit.TOP_TABLE_PX}px; }}"
    assert rule in floodlit.CSS


def test_the_checks_cover_every_size_page_and_stub_week_the_layout_check_used():
    assert set(lc.SIZES) == {"360", "390", "430", "768", "1024", "1366", "1440", "1920"}
    assert set(lc.PAGES) == {"home", "transfers", "chips", "players", "fixtures", "player", "season", "settings", "more"}
    assert set(lc.STUB_WEEKS) == {"roll", "close", "hit", "wildcard", "bb", "tc"} and set(lc.FIT_SIZES) == {"390", "1366"}
    assert min(lc.BAR_WIDTHS) == 640 and max(lc.BAR_WIDTHS) == 1920


# ── the helpers the browser checks use ─────────────────────────────────────────────────────────────

def test_the_palette_check_passes_the_design_colours_and_flags_streamlits():
    for c in (floodlit.PAGE, floodlit.CARD, floodlit.BORDER, floodlit.TEXT, floodlit.TEXT_2, floodlit.ACCENT):
        assert lc.near_palette(lc.hex_rgb(c)), c
    assert all(lc.near_palette(lc.hex_rgb(bg)) for bg, _ in floodlit.FDR_COLOURS.values())   # FPL's difficulty colours
    for c in ("#FF4B4B", "#3DD56D", "#1A1C24", "#132240", "#808495"):                         # Streamlit's, as found
        assert not lc.near_palette(lc.hex_rgb(c)), c
    assert lc.near_palette((25, 42, 77))                                                     # within 18 of the card


def test_the_type_scale_check():
    assert all(lc.on_type_scale(px) for px in (13, 15, 16, 22, 32, 15.9))
    assert not any(lc.on_type_scale(px) for px in (14.1, 15.4, 16.6, 18, 18.4, 20, 24))   # as found, and others


def test_items_on_one_line_and_on_two():
    assert lc.line_count([8, 9.5, 12]) == 1 and lc.line_count([8, 60]) == 2 and lc.line_count([]) == 0


def test_layout_shift_is_scored_as_chromium_scores_it():
    assert lc.session_cls([(100, 0.05), (400, 0.04), (3000, 0.02)]) == 0.09      # a gap over 1 s starts a new window
    assert lc.session_cls([(0, 0.03), (900, 0.03), (1800, 0.03), (2700, 0.03), (3600, 0.03), (4500, 0.03), (5400, 0.03)]) \
        == pytest.approx(0.18)                                                   # a window is at most 5 s long
    assert lc.session_cls([]) == 0.0


def test_numbers_and_units_on_an_ordinary_space_are_found():
    assert lc.unjoined_units("Safe Haaland (79% owned) · +1.1 pts over 6 GWs") == ["79% owned", "+1.1 pts", "6 GWs"]
    assert lc.unjoined_units("Safe Haaland (79%\u00a0owned)") == [] and lc.unjoined_units("GW17: Saka") == []


def test_problems_are_listed_by_size_page_and_check():
    res = {"sizes": {"360": {"home": {"gaps": ["120 px empty"], "card_overflow": []}}}, "global": {"top_bar": ["768 px 2 lines"]}}
    assert lc.problems(res) == ["360 home gaps: 120 px empty", "top_bar: 768 px 2 lines"]
    assert lc.problems({"sizes": {}, "global": {}}) == []


# ── what needs no browser, on every page (AppTest) ─────────────────────────────────────────────────

def test_the_source_draws_no_streamlit_metric_or_photo_and_pads_for_the_home_bar():
    assert not re.search(r"\.metric\(", SRC), "Streamlit's metric cards are back (S1, F3)"
    assert "<img" not in SRC
    bar = floodlit.CSS.split(".st-key-fl_bottombar {{ display: flex !important;".replace("{{", "{"))[1].split("}")[0]
    assert "max(" in bar and "env(safe-area-inset-bottom)" in bar                        # A9


@pytest.mark.smoke
@pytest.mark.parametrize("page", PAGES)
def test_every_page_shows_the_data_status_once_no_photo_and_phone_rows_without_links(page):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.query_params["team_id"] = str(TEAM_ID)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    goto(at, page)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    md = [str(m.value) for m in at.markdown if "<style" not in str(m.value)]
    raw = html.unescape(" ".join(md))
    status = raw.count("Data as of") + raw.count("Data age unknown") + sum(
        ("Data as of" in str(c.value)) for c in at.caption)
    assert status == 1, (page, status)                                                   # G1, H14
    ok_photos, ok_logos = photos.load_status(DATA_DIR / "photos.json")
    allowed = {photos.photo_url(c) for c in ok_photos} | {photos.badge_url(c) for c in ok_logos}
    srcs = set(re.findall(r"<img [^>]*src='([^']+)'", raw))
    assert srcs <= allowed, (page, srcs - allowed)          # T1: only images the data job found load (step 2b)
    for rows in (m for m in md if "class='fl-rows'" in m):
        assert not re.search(r"https?://|data:image", rows), (page, rows[:200])          # F1, P1
        starts = re.findall(r"<span class='k'>Starts</span> ([^<]*)</span>", rows)      # Players: as laptops show
        assert all(s.endswith("%") or s == "\u2014" for s in starts), (page, starts[:5])  # it, "93%", not "0.93"
    assert not at.metric, page                                                           # S1, F3

# ── Images the page's requests load (ImageWatch): this page's only, and none still loading ─────────────────

class _FakePage:
    """Playwright's page events, delivered by hand."""
    def __init__(self):
        self.handlers, self.waited = {}, 0

    def on(self, event, fn):
        self.handlers[event] = fn

    def emit(self, event, x):
        self.handlers[event](x)

    def wait_for_timeout(self, ms):
        self.waited += ms


class _Request:
    def __init__(self, url, kind="image"):
        self.url, self.resource_type = url, kind


class _Response:
    def __init__(self, request, status):
        self.request, self.status, self.url = request, status, request.url


def test_image_watch_counts_this_pages_images_and_any_still_loading():
    page = _FakePage()
    watch = lc.ImageWatch(page)
    before = _Request("https://img/before.png")
    page.emit("request", before)
    watch.clear()                                  # the next page
    page.emit("requestfailed", before)             # cut off by leaving the page before: not this page's
    ok, gone, missing, slow = (_Request(f"https://img/{n}.png") for n in ("ok", "gone", "404", "slow"))
    script = _Request("https://app/a.js", kind="script")
    for rq in (ok, gone, missing, slow, script):
        page.emit("request", rq)
    page.emit("requestfinished", ok)
    page.emit("requestfailed", gone)
    page.emit("response", _Response(missing, 404))
    page.emit("requestfinished", missing)
    page.emit("requestfailed", script)             # not an image
    assert watch.settle(page, timeout=0.3) == ["404 https://img/404.png", "failed https://img/gone.png",
                                               "still loading after 0.3 s: https://img/slow.png"]
    assert page.waited > 0                         # it waited for the slow one before calling it
    page.emit("requestfinished", slow)
    assert watch.settle(page, timeout=0.3)[-1].startswith("failed")   # loaded now: only the real failures remain
