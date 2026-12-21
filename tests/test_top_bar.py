"""The top bar before main (21 Dec 2026): Settings as a gear after the team's name on laptops (phones keep it under
More), "FPL Analytics" wherever it fits, no countdown pill, and the header's figures: this GW's points, the next
GW's projection (Use Chips' "your XI"), then the rank, shortened rather than wrapped."""
import html
import re
from types import SimpleNamespace

import pandas as pd
import pytest

import app_nav
import chip_planner
import floodlit
import team_view
import ui_html
from conftest import ROOT, TEAM_ID

SRC = (ROOT / "fpl_dashboard.py").read_text(encoding="utf-8")
ENTRY = {"name": "Dexter", "current_event": 16, "summary_event_points": 61, "summary_overall_rank": 1937013,
         "summary_overall_points": 942}
EVENTS = [{"id": 15, "finished": True}, {"id": 16, "finished": True, "is_current": True},
          {"id": 17, "finished": False, "is_next": True}]


# ── 1. Settings is a gear on laptops ────────────────────────────────────────────────────────────────

def test_the_laptop_tabs_have_no_settings_tab():
    assert "settings" not in app_nav.laptop_tabs(False) and "settings" not in app_nav.laptop_tabs(True)
    assert app_nav.LAPTOP_GEAR == "settings" == floodlit.GEAR_KEY
    assert "settings" in app_nav.more_items(False)                           # phones: still under More
    assert "settings" not in floodlit.TAB_WIDTHS_PX                          # no tab width kept for it


def test_the_gear_is_44_px_named_settings_and_hidden_on_phones():
    css = floodlit.CSS
    gear = ".st-key-fl_nav_settings [data-testid=\"stPageLink\"] a"
    rule = css.split(gear + " {")[1].split("}")[0]
    assert f"width: {floodlit.TAP_PX}px" in rule and f"height: {floodlit.TAP_PX}px" in rule   # at least 44 px
    assert "clip-path: inset(50%)" in css.split(gear + " p {")[1].split("}")[0]             # its name: screen readers
    # Streamlit's icon is a ligature whose text joined the name ("settings Settings"): left out, the gear drawn instead
    assert gear + " > span:has([data-testid=\"stIconMaterial\"]) { display: none !important; }" in css
    assert "mask: url(\"data:image/svg+xml" in css.split(gear + "::before {")[1].split("}")[0]
    at = css.index(".st-key-fl_hdr > div:has(> .st-key-fl_nav_settings) { display: none !important; }")
    assert css.rfind("@media", 0, at) == css.rfind(f"@media (max-width: {floodlit.PHONE_MAX_PX}px)", 0, at)  # phones
    lit = floodlit.active_tab_css("more", "settings")                       # lit like a tab on Settings
    assert ".st-key-fl_nav_settings [data-testid='stPageLink'] a { background: var(--fl-accent) !important; }" in lit
    assert ".st-key-fl_nav_settings [data-testid='stPageLink'] a::before { background-color: var(--fl-on-accent)" in lit


def _app(page=None, **patch):
    from streamlit.testing.v1 import AppTest

    from conftest import goto
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.query_params["team_id"] = str(TEAM_ID)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    if page:
        goto(at, page)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


@pytest.mark.smoke
def test_the_gear_links_to_settings_with_the_team_and_is_named_settings():
    at = _app()
    links = [p.proto for p in at.get("page_link") if str(p.proto.label) == "Settings"]
    assert len(links) == 1                                                   # the gear: no Settings tab
    gear = links[0]
    assert gear.query_string == f"team_id={TEAM_ID}" and gear.help == "Settings"
    assert "settings" in str(gear.page).lower()
    tabs = [str(p.proto.label) for p in at.get("page_link")]
    assert tabs.count("Home") == 2 and "Season" in tabs                    # the top bar's and the phone's, Season a tab
    bars = SRC.split("def render_nav_bars(")[1].split("\ndef ")[0]
    assert bars.index('st.container(key="fl_hdr"') < bars.index("header = st.empty()") < bars.index("LAPTOP_GEAR")


# ── 2. The full name ─────────────────────────────────────────────────────────────────────────────────

def test_the_bar_shows_fpl_analytics():
    assert ui_html.brand_html(app_nav.APP_NAME) == "<div class='fl-brand'>FPL <b>Analytics</b></div>"
    css = floodlit.CSS
    # the second word is hidden only in width bands under where the tabs show their names (with the AI tab it was
    # hidden at every width), so at those widths the bar reads "FPL Analytics"
    assert "\n.st-key-fl_topbar:has(.st-key-fl_nav_analyst) .fl-brand b { display: none; }" not in css
    assert max(floodlit.TOPBAR_BRAND_PX, floodlit.TOPBAR_BRAND_AI_PX) < floodlit.TOPBAR_LABELS_PX
    assert floodlit.TOPBAR_META_PX <= floodlit.TOPBAR_NO_BRAND_AI_PX < floodlit.TOPBAR_BRAND_AI_PX


# ── 3. No countdown pill ─────────────────────────────────────────────────────────────────────────────

def test_there_is_no_countdown_pill():
    h = ui_html.team_header_html("Dexter", TEAM_ID, 16, 61, False, 17, 51.9, 1937013)
    assert "fl-pill" not in h and "hdr-ok" not in h and not re.search(r"GW\d+ \u00b7 \d+d \d+h", h)
    for gone in ("countdown_text", "deadline_status", "points_text", "DEADLINE_AMBER_HOURS", "DEADLINE_RED_HOURS"):
        assert not hasattr(ui_html, gone), gone
    assert ".fpl-header .fl-pill" not in floodlit.CSS and "hdr-passed" not in SRC
    assert not re.search(r"(?<!\w)deadline_status\b", SRC) and "countdown_text" not in SRC   # (the analyst has its own)


# ── 4. The header's figures ──────────────────────────────────────────────────────────────────────────

def test_the_header_in_a_normal_week():
    f = team_view.header_figures(ENTRY, EVENTS)
    assert f == {"gw": 16, "gw_points": 61, "live": False, "next_gw": 17, "rank": 1937013}
    h = ui_html.team_header_html("Dexter", TEAM_ID, f["gw"], f["gw_points"], f["live"], f["next_gw"], 51.94, f["rank"])
    assert ("<span>GW16 61\u00a0pts</span> \u00b7 <span>GW17 projected 51.9</span> \u00b7 "
            "<span class='rk-full'>Rank 1,937,013</span><span class='rk-short'>Rank 1.94M</span>") in h
    assert "title=" not in h.split("fl-meta")[1] and "942" not in h           # not live; no overall points


def test_the_header_while_a_gameweek_is_being_played():
    events = [{"id": 16, "finished": True}, {"id": 17, "finished": False, "is_current": True},
              {"id": 18, "finished": False, "is_next": True}]
    f = team_view.header_figures({**ENTRY, "current_event": 17, "summary_event_points": 23}, events)
    assert f == {"gw": 17, "gw_points": 23, "live": True, "next_gw": 18, "rank": 1937013}
    h = html.unescape(ui_html.team_header_html("Dexter", TEAM_ID, f["gw"], f["gw_points"], f["live"], f["next_gw"],
                                               48.2, f["rank"]))
    assert "GW17 23\u00a0pts</span>" in h and "GW18 projected 48.2" in h        # FPL's live total so far
    assert "title='GW17's matches are still being played: FPL's live total so far.'" in h
    # a team that hasn't played a GW: no points part, the rest as it is
    f2 = team_view.header_figures({"name": "New", "current_event": None, "summary_overall_rank": None}, events)
    assert f2["gw"] is None and f2["live"] is False and f2["next_gw"] == 18


@pytest.mark.parametrize("rank, short", [(1937013, "Rank 1.94M"), (12345678, "Rank 12.3M"), (999700, "Rank 1M"),
                                         (812345, "Rank 812K"), (12345, "Rank 12.3K"), (9876, "Rank 9,876")])
def test_the_rank_shortens_to_three_figures(rank, short):
    assert ui_html.rank_text(rank, short=True) == short and ui_html.rank_text(rank) == f"Rank {rank:,}"


def test_the_short_rank_shows_only_where_the_full_line_cant_fit():
    css = floodlit.CSS
    assert ".fl-meta .rk-short { display: none; }" in css
    assert (f"@container fl-hdr (max-width: {floodlit.HDR_FULL_RANK_PX - 1}px) {{ .fl-meta .rk-full {{ display: none; }}"
            " .fl-meta .rk-short { display: inline; } }") in css
    assert "container: fl-hdr / inline-size" in css.split(".st-key-fl_hdr > div:first-child {")[1].split("}")[0]
    assert "white-space: nowrap" in css.split(".fl-hdr-who .hdr-team, .fl-hdr-who .fl-meta {")[1].split("}")[0]


# ── The projection is Use Chips' "your XI" ───────────────────────────────────────────────────────────

def _squad() -> pd.DataFrame:
    rows = [(1, "Goalkeeper", 4.0), (2, "Goalkeeper", 2.0)] + [(10 + i, "Defender", 3.0 + i) for i in range(5)] + \
           [(20 + i, "Midfielder", 4.0 + i) for i in range(5)] + [(30 + i, "Forward", 5.0 + i) for i in range(3)]
    return pd.DataFrame({"player_id": [r[0] for r in rows], "position": [r[1] for r in rows],
                         "player_name": [f"P{r[0]}" for r in rows], "proj_gw17": [r[2] for r in rows],
                         "price": 5.0, "team_id": 1})


@pytest.mark.parametrize("fh_best", [None, 40.0, 80.43])
def test_the_projection_is_use_chips_your_xi_figure(fh_best):
    sq = _squad()
    fh = chip_planner.gw_chip_values(sq, 17, 17, fh_best or 0.0)["Free Hit"]
    pick = SimpleNamespace(budget=100.0, cost=99.0, squad=sq)
    shown = chip_planner.free_hit_summary(pick, fh, set(sq["player_id"]))["own_total"]   # Use Chips' "your XI"
    assert chip_planner.xi_projection(sq, 17, 17, fh_best) == shown
    if fh_best is None:
        assert shown == round(fh["own"], 1)                                   # no Free Hit: the XI's own total


@pytest.mark.smoke
def test_the_header_projection_equals_use_chips_your_xi_on_the_page():
    import fpl_phase1_model as p1
    nxt = next(e["id"] for e in p1.fetch_bootstrap()["events"] if e.get("is_next"))
    at = _app("Use Chips")
    if not any(s.key == "uc_fh_gw" for s in at.selectbox):
        pytest.skip("this team has no Free Hit, so Use Chips shows no 'your XI' figure")
    at.selectbox(key="uc_fh_gw").set_value(nxt).run()
    raw = html.unescape(" ".join(str(m.value) for m in at.markdown))
    chips = re.search(rf"GW{nxt}: Free Hit XI \*\*[\d.]+ pts\*\* vs \*\*([\d.]+)\*\* for your XI", raw)
    header = re.search(rf"GW{nxt} projected ([\d.]+)", raw)
    assert chips and header, (bool(chips), bool(header))
    assert header.group(1) == chips.group(1)
