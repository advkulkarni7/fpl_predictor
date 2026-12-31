"""
FPL Analytics: the Streamlit app (deployed on Streamlit Cloud from main).

Sections (app_nav.py): Home, Transfers, Chips, Players, More (Season, Settings, AI Analyst), each with its
own URL; the look is floodlit.py.
Team data comes live from the FPL API; projections from the data/ files that precompute.py writes
in GitHub Actions. Transfer, XI and value maths: transfer_maths.py; chips: chip_planner.py.

Run locally:  streamlit run fpl_dashboard.py
"""

import os
import json
import requests
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime, timezone

import streamlit as st
from streamlit.delta_generator import DeltaGenerator
from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def caption(text: str) -> None:
    """st.caption with each number kept with its unit (ui_html.nowrap_units: layout check A5)."""
    st.caption(ui_html.nowrap_units(text))


def _load_last_team_id() -> int | None:
    """
    Read team ID from the URL query parameter ?team_id=XXXXX.

    st.query_params is scoped to the individual user's browser tab — each user
    has their own URL, so there is no sharing between users. The ID persists as
    long as the user keeps the URL (or bookmarks it), giving them the convenience
    of not re-entering it every visit without any cross-user leakage.

    Returns None if the parameter is absent or invalid.
    """
    # the Settings box's rule (one parser): an FPL link's /entry/ number or a run of digits (A6-01, A6-02)
    return app_nav.team_id_from_text(st.query_params.get("team_id", ""))


def _save_last_team_id(team_id: int | str):
    """
    Persist team ID to the URL query parameter ?team_id=XXXXX.

    This is per-user (scoped to their browser tab/URL) and survives page
    refreshes. The user can bookmark the URL to skip the entry gate on return.
    No server-side file is written — no cross-user leakage.
    """
    try:
        digits_only = "".join(ch for ch in str(team_id).strip() if ch.isdigit())
        if digits_only and int(digits_only) > 0 and st.query_params.get("team_id") != digits_only:
            st.query_params["team_id"] = digits_only
    except (TypeError, ValueError) as exc:
        logging.getLogger(__name__).debug("team_id not put in the URL: %s", exc)

# ── Reload safeguard (backend_reload.py) ─────────────────────────────────────
# After a push Streamlit Cloud reruns the new dashboard with the old phase modules still in memory;
# reload the stale ones before importing, and reload all and retry once on an ImportError.
from backend_reload import reload_stale as reload_backend_modules

reload_backend_modules()

import app_nav     # noqa: E402  pure modules (no other local imports): the sections and the look
import floodlit    # noqa: E402
import shirts      # noqa: E402
import photos      # noqa: E402  FPL's photos and logos, where they load (data/photos.json)
import team_view   # noqa: E402
import player_view    # noqa: E402  the player page's season, weeks and Why this number
import top1k       # noqa: E402  what the top 1,000 own, start and captain (display only: no figure or call uses it)
import player_search   # noqa: E402  the Players page's name search (case, accents and typos forgiven)

# Every module that imports the back end, in one try: a failed import is said on the page (after set_page_config),
# never a crash before it (audit A14-13).
APP_FAILED_TEXT = "The app couldn't start. Please reload the page in a minute."
for _import_attempt in range(2):
    try:
        import captain_view   # Why this captain, from the data job's fixture details
        import transfer_view
        import news        # the news facts (display only: no figure or call uses them)
        import season_record   # the Season page's records (display only)
        import chip_planner
        import planner
        from fpl_phase1_model import (
            fetch_bootstrap, fetch_fixtures, fetch_current_gw,
            fetch_my_team, fetch_transfer_info, fetch_entry_history, TeamNotStarted, fetch_entry,
            compute_selling_prices, fetch_transfers, free_hit_played_in, apply_pending_transfers,
            configure_logging,
            fetch_gw_live,
        )
        from fpl_phase2_fixtures import (
            build_chip_status, compute_chip_availability, FIXTURE_LOOKAHEAD,
            fixture_difficulty, fixture_swing, team_presets, target_avoid,
        )
        from fpl_phase3_constraints import (
            validate_squad, get_differential_picks,
            track_squad_value, last_vs_prior, PERIOD_GWS,
        )
        import transfer_maths as tm
        import fpl_season
        import ui_html
        from ui_html import (safe_text as _safe_text, html_one_line, decision_banner_html,
                             freshness_label as data_age_label, last_passed_deadline, availability_html,
                             start_text, fpl_flag_text, team_label,
                             captain_gain_text, safety_left_out_text, free_hit_list_html,
                             chip_weeks_html, age_text as ui_age_text, ROTATION_TEXT as ui_rotation_text,
                             free_hit_record_html)
        BACKEND_AVAILABLE = True
        break
    except ImportError as e:
        if _import_attempt == 0:
            # Most likely a module kept in memory from before a deploy: reload all and retry once.
            reload_backend_modules(force=True)
            continue
        BACKEND_AVAILABLE = False
        IMPORT_ERROR = str(e)


try:
    from chip_planner import plan_chips
except ImportError:
    plan_chips = None

try:
    from fpl_phase7_analyst import (
        run_analyst, QUICK_QUESTIONS, SESSION_QUESTIONS, session_questions_left,
        analyst_status, generate_proactive_alerts,
        get_deadline_status, build_chips_context,
    )
    ANALYST_AVAILABLE = True
except ImportError as e:
    ANALYST_AVAILABLE = False
    ANALYST_ERROR = str(e)
    analyst_status = dict   # no analyst module: an empty status
    get_deadline_status = None

reload_backend_modules()   # stamp every freshly imported backend module (chip_planner, phase 7 too)
if BACKEND_AVAILABLE:
    configure_logging()    # INFO to stdout (Streamlit Cloud's logs); a no-op once set up

st.set_page_config(
    page_title=app_nav.APP_NAME,
    page_icon="⚽",
    # Streamlit's centred layout: its main box is drawn there before the script runs, and floodlit.CSS widens the
    # content inside it, so the box never moves (the wide layout moved it on every laptop's first load: A1)
    initial_sidebar_state="collapsed",   # no sidebar: the tab bars (app_nav) replace it
)
if not BACKEND_AVAILABLE:     # before anything uses the back end (audit A14-13: it crashed before this line)
    logging.getLogger(__name__).error("Backend import failed: %s", IMPORT_ERROR)
    st.error(APP_FAILED_TEXT)
    st.stop()


# The app's base styles: injected with the others in one block (below), before anything shows
BASE_CSS = """
<style>

:root {
    --bg: #0F1B33;
    --surface: #17284D;
    --surface-soft: #17284D;
    --primary: #FFD45C;
    --accent: #A9B6CF;
    --warning: #FF9F5A;
    --danger: #FFB98A;
    --text: #F3F6FB;
    --muted: #A9B6CF;
    --line: #2B3D66;
    --radius-md: 12px;
    --radius-sm: 10px;
    --shadow: 0 10px 28px rgba(4, 9, 20, 0.55);
}

html, body {
    font-family: var(--fl-font);
    background: radial-gradient(1200px 600px at 5% -10%, #0F1B33 0%, var(--bg) 45%),
                radial-gradient(900px 500px at 95% 0%, #0F1B33 0%, var(--bg) 40%),
                var(--bg);
    color: var(--text);
}

.main .block-container {
    font-family: var(--fl-font);
}


[data-testid="stAppViewContainer"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0F1B33 0%, #0F1B33 100%);
    border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] * {
    color: #F3F6FB !important;
}



.fpl-card {
    background: linear-gradient(160deg, var(--surface) 0%, var(--surface-soft) 100%);
    border: 1px solid var(--line);
    border-radius: var(--radius-md);
    padding: 1rem 1.15rem;
    margin-bottom: 0.9rem;
    box-shadow: var(--shadow);
    transform: translateY(0);
    transition: transform 220ms ease, border-color 220ms ease, box-shadow 220ms ease;
    animation: cardIn 360ms ease both;
}
.fpl-card:hover {
    transform: translateY(-2px);
    border-color: #2B3D66;
    box-shadow: 0 12px 30px rgba(10, 18, 36, 0.65);
}

.kpi-block {
    background: linear-gradient(155deg, #17284D 0%, #17284D 100%);
    border: 1px solid var(--line);
    border-radius: var(--radius-sm);
    padding: 0.9rem 1rem;
    text-align: center;
    animation: cardIn 320ms ease both;
}
.kpi-label {
    font-family: var(--fl-font);
    font-size: 13px;
    color: var(--accent);
    margin-bottom: 0.3rem;
}
.kpi-value {
    font-size: 22px;
    font-weight: 800;
    color: var(--primary);
    line-height: 1;
}
.kpi-delta {
    font-family: var(--fl-font);
    font-size: 13px;
    color: var(--muted);
    margin-top: 0.2rem;
}

.transfer-card {
    background: linear-gradient(160deg, #17284D 0%, #17284D 100%);
    border: 1px solid var(--line);
    border-radius: var(--radius-md);
    padding: 1rem 1.1rem;
    margin-bottom: 0.75rem;
    transition: border-color 220ms ease, transform 220ms ease;
    animation: cardIn 360ms ease both;
}
.transfer-card:hover {
    transform: translateY(-2px);
    border-color: var(--primary);
}
.transfer-out { color: var(--danger); font-weight: 700; }
.transfer-in  { color: var(--primary); font-weight: 700; }
.transfer-gain {
    font-family: var(--fl-font);
    font-size: 16px;
    color: var(--primary);
}

.badge-low  { color: var(--danger); font-weight: 700; font-size: 13px; }
.badge-med  { color: var(--warning); font-weight: 700; font-size: 13px; }
.badge-ok   { color: var(--primary); font-weight: 700; font-size: 13px; }

.rec-box {
    background: linear-gradient(160deg, #17284D 0%, #17284D 100%);
    border: 1px solid var(--primary);
    border-radius: var(--radius-md);
    padding: 1.05rem 1.2rem;
    margin: 1rem 0;
    box-shadow: var(--shadow);
    animation: cardIn 360ms ease both;
}
.rec-box.warning {
    background: linear-gradient(160deg, #17284D 0%, #17284D 100%);
    border-color: var(--warning);
}
.rec-box.danger {
    background: linear-gradient(160deg, #17284D 0%, #17284D 100%);
    border-color: var(--danger);
}

.lineup-board {
    position: relative;
    border: 1px solid #3A4E7C;
    border-radius: 14px;
    padding: 1rem 0.9rem 0.9rem;
    background: var(--fl-card);        /* Floodlit: the card colour, dashed pitch lines */
    border-style: dashed !important;
    box-shadow: none;
}
.lineup-row {
    display: flex;
    justify-content: center;
    gap: 0.65rem;
    margin: 0.55rem 0;
    flex-wrap: wrap;
}
.lineup-label {
    text-align: center;
    font-family: var(--fl-font);
    font-size: 13px;
    color: #A9B6CF;
    margin-top: 0.35rem;
}
.xi-tile {
    width: clamp(122px, 24vw, 150px);
    min-width: 118px;
    max-width: 100%;
    border: 1px solid #3A4E7C;
    background: var(--fl-page);
    border-radius: 11px;
    padding: 0.45rem 0.5rem;
    transition: transform 160ms ease, border-color 160ms ease;
}
.xi-tile:hover {
    transform: translateY(-2px);
    border-color: #3A4E7C;
}
.xi-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.26rem;
}
.xi-pts {
    font-family: var(--fl-font);
    font-size: 13px;
    font-weight: 700;
    border-radius: 999px;
    padding: 0.1rem 0.42rem;
    border: 1px solid transparent;
}
.xi-pts.elite { color: #FFD45C; border-color: rgba(255,212,92,0.45); background: rgba(255,212,92,0.08); }
.xi-pts.good  { color: #A9B6CF; border-color: rgba(169,182,207,0.45); background: rgba(169,182,207,0.08); }
.xi-pts.mid   { color: #FF9F5A; border-color: rgba(255,159,90,0.45); background: rgba(255,159,90,0.08); }
.xi-pts.low   { color: #FFB98A; border-color: rgba(255,185,138,0.45); background: rgba(255,185,138,0.08); }
.xi-name {
    color: #F3F6FB;            /* the pitch is dark green in both themes */
    font-size: 13px;
    font-weight: 700;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.xi-meta {
    display: flex;
    align-items: center;
    gap: 0.3rem;
    color: #A9B6CF;
    font-size: 13px;
    margin-top: 0.2rem;
}
.xi-role {
    font-family: var(--fl-font);
    font-size: 13px;
    border-radius: 999px;
    padding: 0.09rem 0.36rem;
    border: 1px solid #2B3D66;
    color: #A9B6CF;
}
.xi-role.cap { border-color: #FF9F5A; color: #FFB98A; }
.xi-role.vc { border-color: #A9B6CF; color: #A9B6CF; }
.xi-role.blank { border-color: #FFB98A; color: #FFB98A; }
.xi-role.dgw { border-color: #FFD45C; color: #FFE48F; }

[data-testid="stTabs"] button {
    font-family: var(--fl-font);
    font-weight: 700;
    font-size: 13px;
    color: #A9B6CF;
    transition: color 180ms ease, transform 180ms ease;
}
[data-testid="stTabs"] button:hover {
    color: var(--accent);
    transform: translateY(-1px);
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: var(--primary) !important;
    border-bottom-color: var(--primary) !important;
}

.dataframe {
    font-family: var(--fl-font);
    font-size: 13px;
}

.js-plotly-plot {
    border-radius: var(--radius-sm);
    overflow: hidden;
    border: 1px solid var(--line);
}
.js-plotly-plot .modebar {
    display: none !important;
}

[data-testid="stMetric"] {
    background: linear-gradient(160deg, #17284D 0%, #17284D 100%);
    border: 1px solid var(--line);
    border-radius: var(--radius-sm);
    padding: 0.72rem 0.95rem;
    box-shadow: var(--shadow);
    transition: transform 180ms ease, border-color 180ms ease;
}
[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    border-color: #2B3D66;
}
[data-testid="stMetricLabel"] {
    color: var(--accent) !important;
    font-size: 13px !important;
}
[data-testid="stMetricValue"] {
    color: var(--primary) !important;
    font-size: 22px !important;
}
[data-testid="stMetricDelta"] {
    color: var(--muted) !important;
}

[data-testid="stDivider"] {
    border-color: #2B3D66;
}

.skeleton-card {
    border: 1px solid var(--line);
    border-radius: var(--radius-sm);
    background: linear-gradient(90deg, #17284D 25%, #2B3D66 50%, #17284D 75%);
    background-size: 200% 100%;
    animation: shimmer 1.25s ease-in-out infinite;
}
.skeleton-sm { height: 42px; margin: 0.25rem 0; }
.skeleton-md { height: 88px; margin: 0.45rem 0; }
.skeleton-lg { height: 220px; margin: 0.55rem 0; }

@keyframes cardIn {
    from {
        opacity: 0;
        transform: translateY(8px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes shimmer {
    0% { background-position: 200% 0; }
    100% { background-position: -200% 0; }
}

@media (max-width: 980px) {
    .main .block-container {
        padding: 1rem 0.8rem 1.3rem;
    }
    [data-testid="stMetricValue"] {
        font-size: 22px !important;
    }
    .xi-tile {
        width: clamp(114px, 40vw, 138px);
        padding: 0.4rem 0.45rem;
    }
    .xi-name { font-size: 13px; }
    .xi-meta { font-size: 13px; }
}

@media (prefers-reduced-motion: reduce) {
    * {
        animation: none !important;
        transition: none !important;
    }
}
</style>
"""


# Dark for everyone until track 1 step 3 (.streamlit/config.toml has one dark theme); the light tokens
# below come back then, once every label reads at 4.5:1 in both themes (docs/PLAN.md, step 3).
APP_THEME = "dark"


def get_theme_tokens(theme_name: str) -> dict:
    """Return UI theme tokens for light/dark modes."""
    themes = {
        "light": {
            "name": "light",
            "bg": "#F2EFE9",
            "bg_alt": "#EAE5DB",
            "surface": "#FBF9F4",
            "surface_soft": "#F5F1E8",
            "panel": "#BFB48F",
            "sidebar": "#564E58",
            "sidebar_2": "#4E4750",
            "primary": "#0A7354",       # the app's teal, darkened: 5.1:1 on bg (light mode returns in step 3)
            "accent": "#6A7480",
            "warning": "#C38B4F",
            "danger": "#B74D54",
            "text": "#252627",
            "muted": "#6E6966",
            "line": "#D6D0C4",
            "line_strong": "#C9C1B2",
            "shadow": "0 8px 20px rgba(37, 38, 39, 0.08)",
            "input_bg": "#F8F4EC",
            "input_text": "#252627",
            "chip_bg": "rgba(10,115,84,0.08)",
            "topbar_bg": "rgba(251, 249, 244, 0.92)",
        },
        "dark": floodlit.theme_tokens(),     # concept A, "Floodlit" (floodlit.py)
    }
    return themes.get(str(theme_name).lower(), themes["light"])


def build_plotly_theme(tokens: dict) -> dict:
    """The charts' layout: the Floodlit colours and font (floodlit.plotly_layout)."""
    return floodlit.plotly_layout()


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Convert #RRGGBB to rgba(...) for Plotly fills/markers."""
    h = str(hex_color).strip().lstrip("#")
    if len(h) != 6:
        return f"rgba(0,0,0,{float(alpha):.3f})"
    r = int(h[0:2], 16)
    g = int(h[2:4], 16)
    b = int(h[4:6], 16)
    return f"rgba({r},{g},{b},{float(alpha):.3f})"


def global_styles_css(tokens: dict) -> str:
    """The theme overrides and shell styling on top of the base CSS (one <style> block)."""
    is_light = tokens.get("name") == "light"
    sidebar_text = "#F2EFE9" if is_light else tokens["text"]
    sidebar_hover = "rgba(242,239,233,0.08)" if is_light else "rgba(255,255,255,0.05)"
    active_bg = "rgba(255,212,92,0.16)" if is_light else "rgba(255,212,92,0.12)"
    active_border = tokens["panel"] if is_light else tokens["primary"]
    card_hover = "rgba(10,115,84,0.22)" if is_light else "rgba(255,212,92,0.22)"
    rec_warning_bg = "rgba(195,139,79,0.10)" if is_light else "rgba(213,164,106,0.10)"
    rec_danger_bg = "rgba(183,77,84,0.10)" if is_light else "rgba(211,108,115,0.11)"
    table_header_bg = "rgba(86,78,88,0.06)" if is_light else "rgba(255,255,255,0.03)"
    table_row_hover = "rgba(10,115,84,0.05)" if is_light else "rgba(255,212,92,0.05)"
    dropdown_bg     = "#F4F1EB" if is_light else tokens["surface"]
    dropdown_text   = "#2F3038" if is_light else tokens["text"]
    dropdown_hover  = "rgba(10,115,84,0.14)" if is_light else "#2B3D66"  # dark: visible navy highlight
    dropdown_hover2 = "rgba(10,115,84,0.22)" if is_light else "#3A4E7C"  # stronger for selected
    nav_radio_key = "Navigation"

    return (
        f"""
        <style>

        :root {{
            --bg: {tokens["bg"]};
            --surface: {tokens["surface"]};
            --surface-soft: {tokens["surface_soft"]};
            --primary: {tokens["primary"]};
            --accent: {tokens["accent"]};
            --warning: {tokens["warning"]};
            --danger: {tokens["danger"]};
            --text: {tokens["text"]};
            --muted: {tokens["muted"]};
            --line: {tokens["line"]};
            --shadow: {tokens["shadow"]};
        }}

        html, body, [data-testid="stAppViewContainer"] {{
            color: {tokens["text"]} !important;
            background:
                radial-gradient(900px 400px at 0% 0%, {tokens["bg_alt"]} 0%, {tokens["bg"]} 55%),
                {tokens["bg"]} !important;
            font-family: var(--fl-font) !important;
            scrollbar-color: {tokens["primary"]} {tokens["surface"]};
        }}
        h1, h2, h3, h4, h5, h6 {{
            color: {tokens["text"]};
            font-family: var(--fl-font) !important;
            letter-spacing: -0.015em;
        }}
        p, li {{
            color: {tokens["text"]};
        }}
        a {{
            color: {tokens["primary"]};
        }}
        a:hover {{
            color: {tokens["accent"]};
        }}
        code, pre {{
            font-family: var(--fl-font) !important;
        }}
        code {{
            background: rgba(0,0,0,0.04);
            border: 1px solid {tokens["line"]};
            border-radius: 6px;
            padding: 0.08rem 0.28rem;
        }}
        img {{
            max-width: 100%;
        }}
        *:focus-visible {{
            outline: 2px solid {tokens["primary"]} !important;
            outline-offset: 2px !important;
            border-radius: 6px;
        }}


        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, {tokens["sidebar"]} 0%, {tokens["sidebar_2"]} 100%) !important;
            border-right: 1px solid rgba(255,255,255,0.08) !important;
            color: {sidebar_text} !important;
        }}
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] div {{
            color: {sidebar_text};
        }}
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h4,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h5,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h6,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] a,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] em {{
            font-family: var(--fl-font) !important;
        }}
        /* Preserve icon fonts used by Streamlit expanders/material icons */
        [data-testid="stSidebar"] [class*="material"],
        [data-testid="stSidebar"] [class*="icon"],
        [data-testid="stSidebar"] [data-testid="stExpander"] summary svg,
        [data-testid="stSidebar"] [data-testid="stExpander"] summary [role="img"] {{
            font-family: unset !important;
        }}
        [data-testid="stSidebar"] div[data-testid="stRadio"]:has(input[aria-label="{nav_radio_key}"]) > div {{
            gap: 0.25rem;
        }}
        [data-testid="stSidebar"] div[data-testid="stRadio"]:has(input[aria-label="{nav_radio_key}"]) label {{
            border-radius: 10px;
            padding: 0.45rem 0.55rem;
            margin: 0.08rem 0;
            background: transparent;
            border: 1px solid transparent;
            transition: background 160ms ease, border-color 160ms ease;
        }}
        [data-testid="stSidebar"] div[data-testid="stRadio"]:has(input[aria-label="{nav_radio_key}"]) label:hover {{
            background: {sidebar_hover};
            border-color: rgba(255,255,255,0.08);
        }}
        [data-testid="stSidebar"] div[data-testid="stRadio"]:has(input[aria-label="{nav_radio_key}"]) label:has(input:checked) {{
            background: {active_bg};
            border-color: {active_border};
            box-shadow: inset 3px 0 0 {active_border};
        }}
        [data-testid="stSidebar"] div[data-testid="stRadio"]:has(input[aria-label="{nav_radio_key}"]) label p {{
            font-size: 13px !important;
            font-weight: 700 !important;
            letter-spacing: 0.01em;
        }}
        [data-testid="stSidebar"] [data-testid="stExpander"] {{
            border: 1px solid rgba(255,255,255,0.10);
            border-radius: 12px;
            background: rgba(255,255,255,0.04);
            margin-bottom: 0.35rem;
        }}
        [data-testid="stSidebar"] [data-testid="stExpander"] summary {{
            font-weight: 700;
        }}
        [data-testid="stSidebar"] [data-testid="stExpander"] summary p {{
            margin: 0;
            font-weight: 700 !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] {{
            padding-top: 0.02rem;
            padding-left: 0.45rem;
            padding-right: 0.45rem;
            padding-bottom: 0.28rem;
        }}
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] .stCaption {{
            margin-bottom: 0.08rem !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] .stNumberInput,
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] .stSelectbox,
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] .stRadio,
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] .stToggle,
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] .stButton {{
            margin-bottom: 0.2rem !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] .stNumberInput label,
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] .stSelectbox label,
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] .stToggle label {{
            font-size: 13px !important;
            margin-bottom: 0.06rem !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] .stToggle label p {{
            white-space: nowrap !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] .stNumberInput [data-baseweb="input"] {{
            min-height: 1.95rem !important;
            border-radius: 10px !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] .stTextInput [data-baseweb="input"] {{
            min-height: 2.05rem !important;
            border-radius: 10px !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] .st-key-team_id_row [data-testid="stHorizontalBlock"] {{
            gap: 0 !important;
            align-items: stretch !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] .st-key-team_id_row [data-testid="stColumn"] {{
            padding-left: 0 !important;
            padding-right: 0 !important;
            margin: 0 !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] .st-key-cfg_team_id_text [data-baseweb="input"] {{
            min-height: 2.1rem !important;
            height: 2.1rem !important;
            border-top-right-radius: 0 !important;
            border-bottom-right-radius: 0 !important;
            border-right-width: 0 !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] .st-key-cfg_team_id_text [data-baseweb="input"] > div {{
            min-height: 2.1rem !important;
            height: 2.1rem !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] .st-key-cfg_team_id_text [data-baseweb="input"] input {{
            height: 100% !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] .stNumberInput [data-baseweb="input"] input {{
            font-size: 13px !important;
            padding-top: 0.2rem !important;
            padding-bottom: 0.2rem !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] .stTextInput [data-baseweb="input"] input {{
            font-size: 13px !important;
            padding-top: 0.2rem !important;
            padding-bottom: 0.2rem !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] [data-baseweb="input"] {{
            background: rgba(0,0,0,0.16) !important;
            border-color: {tokens["line"]} !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] [data-baseweb="input"] input {{
            color: {sidebar_text} !important;
            -webkit-text-fill-color: {sidebar_text} !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] [data-baseweb="select"] *,
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] [data-baseweb="select"] div,
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] [data-baseweb="select"] span {{
            color: {sidebar_text} !important;
            -webkit-text-fill-color: {sidebar_text} !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] [data-baseweb="input"] input::placeholder {{
            color: {tokens["muted"]} !important;
            opacity: 0.95 !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] .stNumberInput button {{
            min-width: 1.95rem !important;
            width: 1.95rem !important;
            height: 1.95rem !important;
            min-height: 1.95rem !important;
            padding: 0 !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] .stNumberInput button {{
            display: none !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] .stNumberInput button p {{
            font-size: 16px !important;
            line-height: 1 !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] .stNumberInput [data-baseweb="input"] input {{
            padding-right: 0.55rem !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] .stButton > button {{
            min-height: 2.05rem !important;
            padding-top: 0.24rem !important;
            padding-bottom: 0.24rem !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] .st-key-apply_team_id_btn button {{
            min-height: 2.1rem !important;
            height: 2.1rem !important;
            min-width: 3.2rem !important;
            margin-top: 0 !important;
            border-top-left-radius: 0 !important;
            border-bottom-left-radius: 0 !important;
            border-left-width: 0 !important;
            padding-top: 0 !important;
            padding-bottom: 0 !important;
            line-height: 1 !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] .st-key-apply_team_id_btn {{
            margin-left: 0 !important;
            display: flex !important;
            align-items: stretch !important;
        }}
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] .st-key-apply_team_id_btn button p {{
            white-space: nowrap !important;
            overflow: visible !important;
            text-overflow: clip !important;
            line-height: 1.0 !important;
            letter-spacing: 0 !important;
            font-size: 16px !important;
        }}

        /* The status line (ui_html.money_line_html and the data status): its spans */
        .fpl-header {{
            display: flex; flex-wrap: wrap; align-items: baseline; gap: 0.25rem 0.9rem;
            background: {tokens["topbar_bg"]};
            border: 1px solid {tokens["line"]};
            border-radius: 12px;
            padding: 0.6rem 0.9rem;
            margin-bottom: 0.9rem;
            color: {tokens["muted"]};
            font-size: 13px;
        }}
        .fpl-header .hdr-page {{ font-size: 22px; font-weight: 800; color: {tokens["text"]}; }}
        .fpl-header .hdr-team {{ font-weight: 700; color: {tokens["text"]}; }}
        .fpl-header .hdr-item + .hdr-item::before {{ content: "\\00b7"; margin-right: 0.9rem; color: {tokens["line_strong"]}; }}
        .fpl-header .hdr-waiting, .fpl-header .hdr-unknown {{ color: {tokens["warning"]}; font-weight: 700; }}
        .fpl-header .hdr-stale {{ color: {tokens["danger"]}; font-weight: 700; }}
        .fpl-header .hdr-fresh {{ color: {tokens["primary"]}; }}
        /* badges ("Starts 85%", roles) off the dark-green pitch take the theme's colours */
        .xi-role:not(.cap):not(.vc):not(.blank):not(.dgw):not(.lineup-board .xi-role) {{
            color: {tokens["muted"]}; border-color: {tokens["line_strong"]};
        }}

        .fpl-card, .transfer-card, .rec-box, [data-testid="stMetric"] {{
            background: linear-gradient(180deg, {tokens["surface"]} 0%, {tokens["surface_soft"]} 100%) !important;
            border: 1px solid {tokens["line"]} !important;
            box-shadow: {tokens["shadow"]} !important;
        }}
        .home-decision-card {{
            padding: 0.72rem 0.8rem !important;
            min-height: 112px;
        }}
        .home-decision-value {{
            font-size: clamp(0.96rem, 2.15vw, 1.08rem);
            font-weight: 800;
            color: {tokens["text"]};
            line-height: 1.18;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .home-decision-sub {{
            font-size: clamp(0.8125rem, 1.95vw, 0.8rem);
            color: {tokens["muted"]};
            margin-top: 0.24rem;
            line-height: 1.3;
            display: -webkit-box;
            -webkit-line-clamp: 2;
            -webkit-box-orient: vertical;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .home-risk-line {{
            border: 1px solid {tokens["line"]};
            border-radius: 10px;
            padding: 0.42rem 0.58rem;
            margin: 0.2rem 0;
            font-size: 13px;
            color: {tokens["text"]};
            background: linear-gradient(180deg, {tokens["surface"]} 0%, {tokens["surface_soft"]} 100%);
        }}
        .fpl-card:hover, .transfer-card:hover, [data-testid="stMetric"]:hover {{
            border-color: {card_hover} !important;
        }}
        .kpi-block {{
            background: linear-gradient(180deg, {tokens["surface"]} 0%, {tokens["surface_soft"]} 100%) !important;
            border: 1px solid {tokens["line"]} !important;
            box-shadow: none !important;
        }}
        .rec-box {{
            border-color: {tokens["line"]} !important;
            position: relative;
            overflow: hidden;
        }}
        .rec-box.warning {{
            background: linear-gradient(180deg, {tokens["surface"]} 0%, {rec_warning_bg} 100%) !important;
            border-color: {tokens["warning"]} !important;
        }}
        .rec-box.danger {{
            background: linear-gradient(180deg, {tokens["surface"]} 0%, {rec_danger_bg} 100%) !important;
            border-color: {tokens["danger"]} !important;
        }}
        .kpi-label, [data-testid="stMetricLabel"] {{
            color: {tokens["muted"]} !important;
            font-family: var(--fl-font) !important;
        }}
        .kpi-value, [data-testid="stMetricValue"] {{
            color: {tokens["text"]} !important;
            letter-spacing: -0.02em;
        }}
        .kpi-delta, [data-testid="stMetricDelta"] {{
            color: {tokens["muted"]} !important;
        }}

        [data-testid="stMetric"] {{
            padding: 0.65rem 0.8rem !important;
            border-radius: 12px !important;
        }}
        [data-testid="stMetric"] > div {{
            gap: 0.15rem !important;
        }}

        [data-testid="stTabs"] {{
            gap: 0.2rem;
        }}
        [data-testid="stTabs"] [role="tablist"] {{
            border-bottom: 1px solid {tokens["line"]};
        }}
        [data-testid="stTabs"] button {{
            color: {tokens["muted"]} !important;
            font-weight: 700 !important;
            padding-top: 0.5rem !important;
            padding-bottom: 0.5rem !important;
        }}
        [data-testid="stTabs"] button[aria-selected="true"] {{
            color: {tokens["primary"]} !important;
            border-bottom-color: {tokens["primary"]} !important;
        }}
        [data-testid="stTabs"] button:focus-visible {{
            outline-offset: -2px !important;
        }}

        .js-plotly-plot {{
            border-color: {tokens["line"]} !important;
            background: {tokens["surface"]} !important;
        }}

        div[data-testid="stDataFrame"] {{
            border: 1px solid {tokens["line"]};
            border-radius: 12px;
            overflow: auto;
            background: {tokens["surface"]};
        }}
        div[data-testid="stDataFrame"] [role="grid"] {{
            background: {tokens["surface"]} !important;
        }}
        div[data-testid="stDataFrame"] [role="columnheader"] {{
            background: {table_header_bg} !important;
            color: {tokens["text"]} !important;
            border-bottom-color: {tokens["line"]} !important;
            font-weight: 700 !important;
        }}
        div[data-testid="stDataFrame"] [role="gridcell"] {{
            color: {tokens["text"]} !important;
            border-bottom-color: {tokens["line"]} !important;
        }}
        div[data-testid="stDataFrame"] [role="row"]:hover [role="gridcell"] {{
            background: {table_row_hover} !important;
        }}

        [data-baseweb="input"], [data-baseweb="select"], textarea {{
            background: {tokens["input_bg"]} !important;
            color: {tokens["input_text"]} !important;
            border-color: {tokens["line"]} !important;
            border-radius: 10px !important;
        }}
        .stTextInput [data-baseweb="input"] > div,
        .stNumberInput [data-baseweb="input"] > div,
        .stTextArea [data-baseweb="textarea"] > div,
        .stSelectbox [data-baseweb="select"] > div,
        .stMultiSelect [data-baseweb="select"] > div {{
            background: {tokens["input_bg"]} !important;
            color: {tokens["input_text"]} !important;
            border-color: {tokens["line"]} !important;
        }}
        .stTextInput input,
        .stNumberInput input,
        .stTextArea textarea,
        .stSelectbox input,
        .stMultiSelect input {{
            background: {tokens["input_bg"]} !important;
            color: {tokens["input_text"]} !important;
            -webkit-text-fill-color: {tokens["input_text"]} !important;
            caret-color: {tokens["input_text"]} !important;
        }}
        .stTextInput [data-baseweb="input"] > div:hover,
        .stNumberInput [data-baseweb="input"] > div:hover,
        .stTextArea [data-baseweb="textarea"] > div:hover,
        .stSelectbox [data-baseweb="select"] > div:hover,
        .stMultiSelect [data-baseweb="select"] > div:hover,
        .stTextInput [data-baseweb="input"] > div:focus-within,
        .stNumberInput [data-baseweb="input"] > div:focus-within,
        .stTextArea [data-baseweb="textarea"] > div:focus-within,
        .stSelectbox [data-baseweb="select"] > div:focus-within,
        .stMultiSelect [data-baseweb="select"] > div:focus-within {{
            background: {tokens["input_bg"]} !important;
            color: {tokens["input_text"]} !important;
            border-color: {tokens["primary"]} !important;
        }}
        [data-baseweb="select"] * {{
            color: {tokens["input_text"]} !important;
        }}
        .stSelectbox [data-baseweb="select"] > div,
        .stMultiSelect [data-baseweb="select"] > div {{
            background: {tokens["input_bg"]} !important;
            color: {tokens["input_text"]} !important;
        }}
        .stSelectbox [data-baseweb="select"] span,
        .stSelectbox [data-baseweb="select"] div,
        .stMultiSelect [data-baseweb="select"] span,
        .stMultiSelect [data-baseweb="select"] div {{
            color: {tokens["input_text"]} !important;
            -webkit-text-fill-color: {tokens["input_text"]} !important;
        }}
        /* ── Dropdown / listbox / menu — comprehensive BaseWeb override ── */
        [role="listbox"],
        .stSelectbox [role="listbox"],
        .stMultiSelect [role="listbox"],
        [data-baseweb="popover"] [role="listbox"],
        [data-baseweb="menu"],
        [data-baseweb="menu"] ul {{
            background: {dropdown_bg} !important;
            background-color: {dropdown_bg} !important;
            border: 1px solid {tokens["line"]} !important;
            color: {dropdown_text} !important;
        }}

        /* Normal option state */
        [data-baseweb="menu"] li,
        [data-baseweb="menu"] [role="option"],
        [role="option"],
        [data-baseweb="option"] {{
            background: {dropdown_bg} !important;
            background-color: {dropdown_bg} !important;
            color: {dropdown_text} !important;
            -webkit-text-fill-color: {dropdown_text} !important;
        }}
        [data-baseweb="menu"] li *,
        [data-baseweb="menu"] [role="option"] *,
        [role="option"] *,
        [data-baseweb="option"] * {{
            color: {dropdown_text} !important;
            -webkit-text-fill-color: {dropdown_text} !important;
        }}

        /* Hover / focused / highlighted / selected — all BaseWeb states */
        [data-baseweb="menu"] li:hover,
        [data-baseweb="menu"] li:focus,
        [data-baseweb="menu"] li[data-focused="true"],
        [data-baseweb="menu"] li[data-highlighted="true"],
        [data-baseweb="menu"] li[aria-selected="true"],
        [data-baseweb="menu"] li[aria-current="true"],
        [data-baseweb="menu"] li[data-selected="true"],
        [data-baseweb="menu"] [data-focused="true"],
        [data-baseweb="menu"] [data-highlighted="true"],
        [data-baseweb="menu"] [aria-selected="true"],
        [data-baseweb="menu"] [aria-current="true"],
        [role="option"]:hover,
        [role="option"]:focus,
        [role="option"][data-focused="true"],
        [role="option"][data-highlighted="true"],
        [role="option"][aria-selected="true"],
        [data-baseweb="option"]:hover,
        [data-baseweb="option"][data-focused="true"],
        [data-baseweb="option"][aria-selected="true"],
        [data-baseweb="popover"] [role="listbox"] > *:hover,
        [data-baseweb="popover"] [role="listbox"] > *:focus,
        [data-baseweb="popover"] [role="listbox"] > *[data-focused="true"],
        [data-baseweb="popover"] [role="listbox"] > *[aria-selected="true"],
        [data-baseweb="popover"] [role="listbox"] > *[data-highlighted="true"],
        [data-baseweb="popover"] [role="listbox"] > * > *:hover,
        [data-baseweb="popover"] [role="listbox"] > * > *[data-focused="true"],
        [data-baseweb="popover"] [role="listbox"] > * > *[aria-selected="true"] {{
            background: {dropdown_hover} !important;
            background-color: {dropdown_hover} !important;
            color: {dropdown_text} !important;
            -webkit-text-fill-color: {dropdown_text} !important;
        }}
        /* Force text colour on children of hovered items too */
        [data-baseweb="menu"] li:hover *,
        [data-baseweb="menu"] li[data-focused="true"] *,
        [data-baseweb="menu"] li[aria-selected="true"] *,
        [role="option"]:hover *,
        [role="option"][data-focused="true"] *,
        [data-baseweb="option"]:hover *,
        [data-baseweb="option"][data-focused="true"] * {{
            color: {dropdown_text} !important;
            -webkit-text-fill-color: {dropdown_text} !important;
        }}
        /* Popover container */
        [data-baseweb="popover"] [role="listbox"] > *,
        [data-baseweb="popover"] [role="listbox"] > * > * {{
            background: {dropdown_bg} !important;
            background-color: {dropdown_bg} !important;
            color: {dropdown_text} !important;
            -webkit-text-fill-color: {dropdown_text} !important;
        }}
        /* Multiselect selected tags */
        [data-baseweb="tag"] {{
            background: {dropdown_hover2} !important;
            border-color: {tokens["primary"]} !important;
        }}
        [data-baseweb="tag"] span,
        [data-baseweb="tag"] [role="button"] {{
            color: {dropdown_text} !important;
            -webkit-text-fill-color: {dropdown_text} !important;
        }}
                [data-baseweb="input"] input, textarea {{
            color: {tokens["input_text"]} !important;
        }}
        [data-baseweb="input"]:focus-within, [data-baseweb="select"]:focus-within {{
            border-color: {tokens["primary"]} !important;
            box-shadow: 0 0 0 1px {tokens["primary"]} inset !important;
        }}
        textarea {{
            border-radius: 12px !important;
        }}
        .stSelectbox label, .stMultiSelect label, .stNumberInput label,
        .stTextInput label, .stTextArea label, .stSlider label,
        .stToggle label {{
            color: {tokens["muted"]} !important;
            font-size: 13px !important;
            font-weight: 600 !important;
        }}
        .stSlider [role="slider"] {{
            box-shadow: 0 0 0 2px {tokens["surface"]}, 0 0 0 3px {tokens["primary"]} !important;
        }}
        /* Players' filters and Fixtures' GW range (batch 4, audit A9-02: its "17" hung off a phone's left edge): the
           chosen values are in the sliders' labels; the floating ones ran into each other and past the column's edge.
           The track is inset so a knob's tap area at either end stays inside its column (two sliders side by side had
           their knobs' tap areas overlapping): half the tap area, less the half knob Streamlit already insets it by */
        .st-key-px_filters [data-testid="stSliderThumbValue"], .st-key-fp_gws [data-testid="stSliderThumbValue"] {{
            display: none !important;
        }}
        .st-key-px_filters [data-baseweb="slider"], .st-key-fp_gws [data-baseweb="slider"] {{
            margin: 0 {(floodlit.TAP_PX - floodlit.SLIDER_KNOB_PX) // 2}px !important;
            width: calc(100% - {floodlit.TAP_PX - floodlit.SLIDER_KNOB_PX}px) !important;
        }}
        .stToggle [data-baseweb="switch"] > div {{
            background: {tokens["line"]} !important;
        }}
        .stToggle [data-baseweb="switch"] input:checked + div {{
            background: {tokens["primary"]} !important;
        }}
        .stButton > button {{
            border-radius: 10px !important;
            border: 1px solid {tokens["line"]} !important;
            font-weight: 700 !important;
            background: {tokens["surface"]} !important;
            color: {tokens["text"]} !important;
        }}
        .stButton > button[kind="primary"] {{
            background: {tokens["primary"]} !important;
            color: {tokens["bg"]} !important;   /* 5.1:1 light, 12:1 dark on the primary */
            border-color: {tokens["primary"]} !important;
        }}
        .stButton > button[kind="primary"] p {{ color: inherit !important; }}
        .stButton > button:hover {{
            border-color: {tokens["primary"]} !important;
        }}
        .stButton > button:focus-visible {{
            box-shadow: 0 0 0 3px color-mix(in srgb, {tokens["primary"]} 25%, transparent) !important;
        }}

        [data-testid="stDivider"] {{
            border-color: {tokens["line"]} !important;
        }}
        [data-testid="stAlert"] {{
            border-radius: 12px !important;
            border: 1px solid {tokens["line"]} !important;
        }}
        [data-testid="stAlert"] p,
        [data-testid="stAlert"] span,
        [data-testid="stAlert"] div,
        [data-testid="stAlert"] li,
        [data-testid="stAlert"] strong {{
            color: {tokens["text"]} !important;
        }}
        [data-baseweb="popover"] {{
            background: linear-gradient(180deg, {dropdown_bg} 0%, {dropdown_bg} 100%) !important;
            border: 1px solid {tokens["line"]} !important;
            border-radius: 12px !important;
            color: {dropdown_text} !important;
            box-shadow: {tokens["shadow"]} !important;
        }}
        [data-baseweb="popover"] * {{
            color: {tokens["text"]};
        }}
        [data-baseweb="popover"] p,
        [data-baseweb="popover"] li,
        [data-baseweb="popover"] strong,
        [data-baseweb="popover"] h1,
        [data-baseweb="popover"] h2,
        [data-baseweb="popover"] h3,
        [data-baseweb="popover"] h4 {{
            color: {tokens["text"]} !important;
        }}
        [data-baseweb="popover"] code {{
            color: {tokens["primary"]} !important;
            background: rgba(0,0,0,0.03) !important;
            border-color: {tokens["line"]} !important;
        }}
        [data-baseweb="popover"] a {{
            color: {tokens["primary"]} !important;
        }}
        [data-baseweb="popover"] hr {{
            border-color: {tokens["line"]} !important;
        }}
        [data-testid="stDialog"] [role="dialog"] {{
            width: min(92vw, 860px) !important;
            max-width: 860px !important;
            border-radius: 16px !important;
            border: 1px solid {tokens["line"]} !important;
            background: linear-gradient(180deg, {tokens["surface"]} 0%, {tokens["surface_soft"]} 100%) !important;
            color: {tokens["text"]} !important;
            box-shadow: {tokens["shadow"]} !important;
        }}
        [data-testid="stDialog"] [role="dialog"] * {{
            color: {tokens["text"]};
        }}
        [data-testid="stDialog"] [role="dialog"] p,
        [data-testid="stDialog"] [role="dialog"] li,
        [data-testid="stDialog"] [role="dialog"] strong,
        [data-testid="stDialog"] [role="dialog"] h1,
        [data-testid="stDialog"] [role="dialog"] h2,
        [data-testid="stDialog"] [role="dialog"] h3,
        [data-testid="stDialog"] [role="dialog"] h4 {{
            color: {tokens["text"]} !important;
        }}
        [data-testid="stDialog"] [role="dialog"] code {{
            color: {tokens["primary"]} !important;
            background: rgba(0,0,0,0.03) !important;
            border: 1px solid {tokens["line"]} !important;
            border-radius: 6px !important;
        }}
        [data-testid="stExpander"] {{
            border: 1px solid {tokens["line"]};
            border-radius: 12px;
            background: linear-gradient(180deg, {tokens["surface"]} 0%, {tokens["surface_soft"]} 100%);
        }}
        [data-testid="stExpander"] summary {{
            padding-top: 0.08rem;
            padding-bottom: 0.08rem;
        }}
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary * {{
            color: {tokens["text"]} !important;
        }}
        [data-testid="stExpanderDetails"] p,
        [data-testid="stExpanderDetails"] span,
        [data-testid="stExpanderDetails"] li,
        [data-testid="stExpanderDetails"] strong,
        [data-testid="stExpanderDetails"] div {{
            color: {tokens["text"]};
        }}
        .main [data-testid="stMarkdownContainer"] p,
        .main [data-testid="stMarkdownContainer"] li,
        .main [data-testid="stMarkdownContainer"] span,
        .main [data-testid="stMarkdownContainer"] strong {{
            color: {tokens["text"]} !important;
        }}
        [data-testid="stChatMessage"] {{
            border: 1px solid {tokens["line"]};
            border-radius: 12px;
            background: linear-gradient(180deg, {tokens["surface"]} 0%, {tokens["surface_soft"]} 100%);
            padding: 0.25rem 0.35rem;
            margin-bottom: 0.35rem;
        }}
        [data-testid="stChatInput"] {{
            border: 1px solid {tokens["line"]};
            border-radius: 12px;
            padding: 0.35rem 0.5rem;
            margin-top: 0.45rem;
            background: linear-gradient(180deg, {tokens["surface"]} 0%, {tokens["surface_soft"]} 100%);
            box-shadow: {tokens["shadow"]};
        }}
        [data-testid="stChatInput"] textarea {{
            background: {tokens["input_bg"]} !important;
            border-color: {tokens["line"]} !important;
            color: {tokens["input_text"]} !important;
        }}
        [data-testid="stChatInput"] textarea::placeholder {{
            color: {tokens["muted"]} !important;
            opacity: 0.95 !important;
        }}
        /* the send button: Streamlit's is 32 px, the app's tap targets are at least 44 px */
        [data-testid="stChatInputSubmitButton"] {{
            min-width: 44px !important;
            min-height: 44px !important;
        }}
        [data-testid="stSpinner"] {{
            color: {tokens["primary"]} !important;
        }}

        @media (max-width: 980px) {{
            .main .block-container {{
                padding: 0.75rem 0.75rem 1.1rem;
            }}
            [data-testid="stSidebar"] [data-testid="stExpander"] {{
                margin-bottom: 0.45rem;
            }}
        }}
        @media (max-width: 640px) {{
            .fpl-header {{ padding: 0.5rem 0.7rem; margin-bottom: 0.65rem; gap: 0.2rem 0.7rem; }}
            .fpl-header .hdr-item + .hdr-item::before {{ margin-right: 0.7rem; }}
            [data-testid="stMetricValue"] {{
                font-size: 22px !important;
            }}
            [data-testid="stTabs"] button {{
                font-size: 13px !important;
            }}
            .home-decision-card {{
                min-height: 104px;
                padding: 0.65rem 0.7rem !important;
            }}
            .home-decision-value {{
                white-space: nowrap;
            }}
            .home-decision-sub {{
                -webkit-line-clamp: 2;
            }}
            .home-risk-line {{
                font-size: 13px;
                padding: 0.45rem 0.55rem;
            }}
        }}
        </style>
        """
    )


FT_MIN, FT_MAX = 0, tm.MAX_FREE_TRANSFERS     # FPL's free transfers: none up to 5 banked


def _check_free_transfers() -> None:
    """Settings' free transfers: 0 to 5; anything else keeps the last number and says why in one line."""
    v = st.session_state.get("cfg_free_transfers")
    if isinstance(v, (int, float)) and FT_MIN <= v <= FT_MAX:
        st.session_state["cfg_free_transfers"] = int(v)
        st.session_state["_ft_last_ok"] = int(v)
        st.session_state.pop("_ft_message", None)
        return
    keep = int(st.session_state.get("_ft_last_ok", st.session_state.get("cfg_free_transfers_est", 1)) or 0)
    st.session_state["cfg_free_transfers"] = keep
    st.session_state["_ft_message"] = (f"Free transfers go from {FT_MIN} to {FT_MAX}, so it stays at {keep}.")


def _apply_team_id() -> None:
    """Settings' GO: a team ID or a pasted FPL link (app_nav.team_id_from_text)."""
    tid = app_nav.team_id_from_text(st.session_state.get("cfg_team_id_text", ""))
    if tid:
        st.session_state["cfg_team_id"] = tid
        st.session_state["cfg_team_id_text"] = str(tid)
        _save_last_team_id(tid)
        st.session_state["run"] = True
        st.session_state.pop("_team_id_message", None)
    else:
        st.session_state["_team_id_message"] = "Enter your team ID (a number) or paste your FPL team link, then GO."


def render_settings_page(money_md: str) -> None:
    """Settings (under More): team ID, finding it, bank override and the money available, free transfers,
    the bank reminder, Refresh and Report a problem (the old sidebar's contents); the data status is at the page's
    foot, once (layout check G1). One column at most SETTINGS_MAX_PX wide (floodlit.CSS: G3)."""
    st.markdown("<div class='fl-card-title'>Your team</div>", unsafe_allow_html=True)
    # the hint above its field, not under GO on a phone (layout check G3)
    caption("The number in your FPL web address (fantasy.premierleague.com/entry/<ID>/...), or the whole link.")
    team_cols = st.columns([3, 1], gap="small", vertical_alignment="bottom")
    team_cols[0].text_input("FPL team ID or link", key="cfg_team_id_text", placeholder="e.g. 5558831")
    team_cols[1].button("GO", width="stretch", key="apply_team_id_btn", type="primary", on_click=_apply_team_id)
    if st.session_state.get("_team_id_message"):
        st.warning(st.session_state["_team_id_message"])
    if st.button("Find your ID", key="open_team_id_help"):
        st.session_state["show_team_id_help"] = True
        st.rerun()
    st.markdown("<div class='fl-card-title'>Money and transfers</div>", unsafe_allow_html=True)
    st.number_input("Bank override (leave at 0 to use your FPL bank)", key="cfg_bank_override", step=0.1,
                    min_value=0.0)
    st.markdown(money_md, unsafe_allow_html=True)
    st.number_input(
        f"Free transfers ({FT_MIN}\u2013{FT_MAX})", key="cfg_free_transfers", step=1, on_change=_check_free_transfers,
        help=("Free transfers for the next deadline. Pre-filled from your FPL history (+1 per GW, max 5; "
              "Wildcard and Free Hit weeks keep your bank but add none). A number you type is kept until you "
              "change team or the gameweek moves on; lower it if you have already made transfers for the "
              "upcoming gameweek."),
    )
    if st.session_state.get("_ft_message"):
        st.warning(st.session_state["_ft_message"])
    caption("Always check your bank in the FPL app before confirming transfers.")
    if st.button(
        "Refresh Data", width="stretch", type="primary", key="sidebar_refresh_data",
        help="Re-fetch your team (picks, bank, value, chips). A free-transfer number you typed is kept. "
             "Projections come from the scheduled GitHub workflow.",
    ):
        # Team data only: a new key for this user's team caches (picks, bank, chips, transfers, the FT
        # estimate; a typed FT number is kept), so other users' cached data is left alone. Projections are
        # re-read from data/; full rebuilds happen only in the GitHub workflow.
        st.session_state["team_refresh_n"] = team_refresh_n() + 1
        st.session_state["run"] = True
        st.rerun()
    # Report a problem: a new GitHub issue (no team ID: issues are public)
    from urllib.parse import quote as _q
    issue = ("https://github.com/advkulkarni7/fpl_predictor/issues/new?title=" + _q("Problem in the app")
             + "&body=" + _q("Page:\nWhat happened:\n\nWhat I expected:\n"))
    st.link_button("Report a problem", issue)


def render_news_view() -> None:
    """Players · News: the data job's latest facts, each with its source, time and link; my team's players
    unless the switch shows everyone, and a club filter (display only: nothing here changes a call)."""
    clubs = {t["name"]: int(t["id"]) for t in sorted(bootstrap.get("teams", []), key=lambda t: t["name"])}
    _l, _r = st.columns([1, 1])
    everyone = _l.toggle("All players", key="fl_news_all")
    club = _r.selectbox("Club", ["All clubs", *clubs], key="fl_news_club")
    rows = news.view_rows(NEWS, NEWS_NOW, players_raw, bootstrap.get("teams", []),
                          None if everyone else my_team["player_id"], clubs.get(club))
    # when the news last changed, or that the last news run failed (audit A1-05: the data job can't fail on it)
    if line := news.status_line(NEWS, (snapshot_meta or {}).get(news.RUN_META_KEY), NEWS_NOW):
        caption(line)
    if not rows:
        st.markdown("<div class='fl-small'>No news facts here from the last 7 days.</div>", unsafe_allow_html=True)
        return
    with st.container(key="fl_wide_news"):          # the table on laptops; phones get the rows below
        st.markdown(ui_html.news_table_html(rows), unsafe_allow_html=True)
    st.markdown(ui_html.news_rows_html(rows), unsafe_allow_html=True)


def render_more_page() -> None:
    """More (the phone's fifth tab): Season, Settings and, with its key set, the AI Analyst."""
    for k in app_nav.more_items(ANALYST_READY):
        sec = app_nav.SECTION[k]
        with st.container(key=f"fl_more_{k}"):
            st.page_link(NAV_PAGES[k], label=sec.title, icon=sec.icon, query_params=team_link_params(),
                         width="stretch")


def render_team_id_help_dialog():
    """Centered help dialog explaining how to find the FPL Team ID."""
    help_body = """
**How to Find Your FPL Team ID**

Your FPL Team ID is a unique number linked to your Fantasy Premier League account.

**Important**

You must use a web browser — the Team ID is not visible in the official FPL mobile app.

**Steps (2026/27 Season)**

1. Go to the official Fantasy Premier League website and log in.

2. Open either the Pick Team or Points tab.

3. Scroll down and click View Gameweek History or Transfer History.

4. Check your browser’s address bar (URL).

5. Your Team ID is the number between /entry/ and the next /.

Example address (not a link):
`fantasy.premierleague.com/entry/12345/history`

✅ Team ID: 12345

**How to Find a Friend’s Team ID**

1. Open the Leagues & Cups tab.

2. Select a league you both are in.

3. Click on your friend’s Team Name.

4. Check the URL — the number after /entry/ is their Team ID.

**Tip**

If the ID doesn’t show, make sure you’re on the website in a browser, not the FPL app.
"""
    if hasattr(st, "dialog"):
        @st.dialog("How to Find Your FPL Team ID")
        def _team_id_dialog():
            st.link_button(
                "Open Official FPL Website",
                "https://fantasy.premierleague.com/",
                width="stretch",
            )
            st.markdown(help_body)
        _team_id_dialog()
    else:
        # Fallback for older Streamlit versions: still show the full text inline.
        with st.expander("How to Find Your FPL Team ID", expanded=True):
            st.link_button(
                "Open Official FPL Website",
                "https://fantasy.premierleague.com/",
                width="stretch",
            )
            st.markdown(help_body)


# the entry screen's styles, in the page's one style block (layout check A1)
ENTRY_CSS = """<style>
.st-key-entry_gate_card {
    background: var(--fl-card) !important;
    border: 1px solid var(--fl-border) !important;
    border-radius: 28px !important;
    box-shadow: none !important;
    padding: 24px 24px 20px !important;
    margin: 0 auto !important;
    max-width: 660px !important;
}
.entry-kicker {
    font-size: 15px;
    line-height: 22px;
    font-weight: 600;
    color: var(--fl-text-2);
    margin-bottom: 4px;
}
.entry-title {
    font-size: 32px;
    font-weight: 800;
    line-height: 38px;
    color: var(--fl-text);
    margin: 0 0 8px 0;
}
.entry-sub {
    color: var(--fl-text-2);
    font-size: 16px;
    line-height: 22px;
    margin-bottom: 16px;
}
.entry-steps {
    background: var(--fl-page);
    border: 1px solid var(--fl-border);
    border-radius: 20px;
    padding: 14px 16px;
    margin-bottom: 16px;
}
.entry-step {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    margin-bottom: 8px;
    font-size: 16px;
    color: var(--fl-text);
    line-height: 22px;
}
.entry-step:last-child { margin-bottom: 0; }
.entry-step-num {
    background: var(--primary);
    color: var(--bg);
    font-weight: 800;
    font-size: 13px;
    border-radius: 999px;
    min-width: 1.35rem;
    height: 1.35rem;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    margin-top: 0.05rem;
}
.entry-url {
    font-family: var(--fl-font);
    font-size: 13px;
    color: var(--primary);
    background: rgba(255,212,92,0.07);
    border-radius: 5px;
    padding: 0.1rem 0.35rem;
}
@media (max-width: 900px) {
    .st-key-entry_gate_card {
        max-width: 100% !important;
        padding: 1rem 0.85rem 0.9rem !important;
    }
}
</style>"""


def render_entry_gate():
    """The entry screen, before a team is chosen: in the page's top slot (main code), held at 1 px until the CSS
    applies and kept where Streamlit puts it, so it never shows unstyled or moves on a first visit (layout
    check A1). The intro is one element and the ID box comes before the how-to, so little moves when the
    text draws, and the box and buttons are on a phone's first screen."""
    with st.container(key="entry_gate_card"):
        _bad_id = str(st.query_params.get("team_id", "") or "").strip()
        if _bad_id and _load_last_team_id() is None:      # a link with something that isn't a team ID (E3)
            _word = ui_html.link_word(_bad_id)      # letters and digits only: never a link (audit A13-04)
            st.warning((f"\u201c{_word}\u201d in the link isn't a team ID." if _word else "The link has no team ID.")
                       + " Enter the number from your FPL web address, or paste the link.")
        st.markdown(f"<div class='entry-kicker'>{_safe_text(app_nav.APP_NAME)}</div>"
                    "<div class='entry-title'>Your personal FPL decision engine</div>"
                    "<div class='entry-sub'>Transfer advice, captain picks, fixture analysis and AI-powered "
                    "insights — all tailored to <strong>your squad</strong>. Enter your FPL Team ID to get "
                    "started.</div>", unsafe_allow_html=True)
        gate_input = st.text_input(
            "Your FPL Team ID",
            key="entry_gate_team_id",
            placeholder="e.g. 123456, or paste your FPL team link",
            help="The number from the URL on fantasy.premierleague.com, or the whole link",
        )
        go_col, link_col = st.columns(2)        # equal: neither button's words wrap (layout check E1)
        with go_col:
            if st.button("Enter Dashboard →", width="stretch", type="primary", key="entry_gate_go"):
                tid = app_nav.team_id_from_text(gate_input)
                if tid:
                    st.session_state["cfg_team_id"] = tid
                    st.session_state["cfg_team_id_text"] = str(tid)
                    _save_last_team_id(tid)
                    st.session_state["entry_gate_done"] = True
                    st.session_state["run"] = True
                    st.rerun()
                else:
                    st.warning("Enter your team ID (a number) or paste your FPL team link.")
        with link_col:
            st.link_button(
                "FPL website ↗",
                "https://fantasy.premierleague.com/",
                width="stretch",
            )

        st.markdown(html_one_line(
            """
            <div class='entry-steps'>
                <div class='entry-kicker' style='margin-bottom:8px;'>How to find your team ID</div>
                <div class='entry-step'>
                    <div class='entry-step-num'>1</div>
                    <div>Go to <span class='entry-url'>fantasy.premierleague.com</span> and log in
                    <em>(use a browser, not the mobile app)</em></div>
                </div>
                <div class='entry-step'>
                    <div class='entry-step-num'>2</div>
                    <div>Click <strong>Points</strong> or <strong>Pick Team</strong>, then scroll down
                    and open <strong>Gameweek History</strong></div>
                </div>
                <div class='entry-step'>
                    <div class='entry-step-num'>3</div>
                    <div>Look at the URL bar — your Team ID is the number between
                    <span class='entry-url'>/entry/</span> and the next <span class='entry-url'>/</span><br>
                    e.g. <span class='entry-url'>…/entry/<strong>123456</strong>/history</span></div>
                </div>
            </div>
            """),
            unsafe_allow_html=True,
        )

    if st.session_state.get("show_team_id_help", False):
        st.session_state["show_team_id_help"] = False
        render_team_id_help_dialog()


# Precompute job runs every 6 hours (cron "23 */6 * * *") and commits data/.
# Data counts as fresh for 30 hours. Older files are still served, with a
# warning; only the Refresh button runs the (slow) live pipeline.
DATA_FRESH_MAX_HOURS = 30
PRECOMPUTE_MAX_AGE_HOURS = DATA_FRESH_MAX_HOURS
# Your own FPL data (entry, picks, history, transfers) is kept about 5 minutes, and Settings' Refresh fetches it again at
# once (team_refresh_n is in each key). A finished GW's picks and points are kept a day: they never change.
OWN_DATA_TTL_SECONDS = 300
PRECOMPUTE_DIR = Path(os.environ.get("FPL_DATA_DIR") or Path(__file__).with_name("data"))   # tests point it elsewhere
PRECOMPUTE_FIXTURE_SCORES_PATH = PRECOMPUTE_DIR / "player_fixture_scores.csv"
PRECOMPUTE_META_PATH = PRECOMPUTE_DIR / "pipeline_meta.json"
PRECOMPUTE_TEAM_DIFFICULTY_PATH = PRECOMPUTE_DIR / "team_difficulty.json"
PHOTOS_PATH = PRECOMPUTE_DIR / "photos.json"          # which FPL photos and club logos load (the data job, photos.py)
FIXTURE_DETAILS_PATH = PRECOMPUTE_DIR / "fixture_details.csv"   # the model's numbers per player-fixture (the data job)


@st.cache_data(show_spinner=False)
def _fixture_details(path: str, mtime: float) -> pd.DataFrame:
    """captain_view.load_details, read again when the data job writes the file."""
    return captain_view.load_details(Path(path))


@st.cache_data(show_spinner=False)
def _team_difficulty(path: str, mtime: float) -> dict:
    """Each team's defence / attack ratings from precompute ({team_id: {"home", "away", "home_att",
    "away_att"}}); keyed on the file's time so a new run is picked up. {} if missing or unreadable."""
    try:
        teams = json.loads(Path(path).read_text(encoding="utf-8")).get("teams", {})
        return {int(k): v for k, v in teams.items()}
    except (OSError, ValueError, AttributeError) as e:
        logging.getLogger(__name__).warning(f"Team difficulty unreadable: {e}")
        return {}


def load_team_difficulty() -> dict:
    """The current data files' team ratings, or {} (then FPL's own difficulty is used)."""
    p = PRECOMPUTE_TEAM_DIFFICULTY_PATH
    return _team_difficulty(str(p), p.stat().st_mtime) if p.exists() else {}


@st.cache_data(show_spinner=False)
def _news_file(path: str, mtime: float) -> dict:
    """data/news.json, keyed on the file's time so an hourly news commit is picked up."""
    return news.load(path)


def load_news() -> dict:
    """The data job's news facts, or an empty file's contents (then no page shows news)."""
    p = PRECOMPUTE_DIR / news.NEWS_FILE
    return _news_file(str(p), p.stat().st_mtime) if p.exists() else news.empty()


@st.cache_data(show_spinner=False)
def _top1k_file(path: str, mtime: float) -> dict:
    """data/top1k.json, keyed on the file's time so a gameweek's new file is picked up."""
    return top1k.load(path)


def load_top1k(boot: dict, now: datetime) -> dict:
    """What the top 1,000 own, start and captain while it is the last deadline's gameweek (top1k.fresh), else {}:
    then no page shows it."""
    p = PRECOMPUTE_DIR / top1k.TOP1K_FILE
    return top1k.fresh(_top1k_file(str(p), p.stat().st_mtime) if p.exists() else {}, boot, now)


@st.cache_data(show_spinner=False)
def _odds_file(path: str, mtime: float) -> dict:
    """data/odds.json (the next GW's match odds the projections used), keyed on the file's time."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        logging.getLogger(__name__).warning(f"Odds file unreadable: {e}")
        return {}
    return data if isinstance(data, dict) else {}


def load_odds() -> dict:
    """The data job's match odds for the AI Analyst, or {} (then it has none)."""
    p = PRECOMPUTE_DIR / "odds.json"
    return _odds_file(str(p), p.stat().st_mtime) if p.exists() else {}


def _precompute_is_fresh(meta_path: Path, data_path: Path, max_age_hours: float = PRECOMPUTE_MAX_AGE_HOURS) -> tuple[bool, dict | None]:
    """(fresh, the snapshot's meta) for the data files, their age from pipeline_meta.json's own time. Without a
    readable time the age is unknown: logged, created_at None (the status line says "Data age unknown") and not called
    stale. A file's date says when it was checked out, not when it was made (audit A14-04: old data read as fresh)."""
    if not data_path.exists():
        return False, None
    meta: dict = {}
    try:
        loaded = json.loads(meta_path.read_text(encoding="utf-8"))
        meta = loaded if isinstance(loaded, dict) else {}
    except (OSError, ValueError) as exc:
        logging.getLogger(__name__).warning("pipeline_meta.json unreadable (%s): the data's age is unknown", exc)
    dt = next((t for key in ("generated_at", "created_at", "updated_at", "built_at", "timestamp")
               if (t := _coerce_snapshot_datetime(meta.get(key))) is not None), None)
    if dt is None and meta:
        logging.getLogger(__name__).warning("pipeline_meta.json has no time: the data's age is unknown")
    age_hours = max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 3600.0) if dt is not None else None
    snapshot_meta = {
        "id": meta.get("snapshot_id", "file-precompute"),
        "created_at": dt.isoformat() if dt is not None else None,
        "status": str(meta.get("status", "ready")),
        "pipeline_version": meta.get("pipeline_version", "file-precompute"),
        "warnings": list(meta.get("warnings", []) or []),
        "model_v2_status": str((meta.get("model_v2") or {}).get("status", "") or ""),
        news.RUN_META_KEY: meta.get(news.RUN_META_KEY),          # the last news run (the News view's line)
    }
    return age_hours is None or age_hours <= float(max_age_hours), snapshot_meta


def _build_runtime_from_precomputed_files(
    *,
    bootstrap: dict,
    fixtures_df: pd.DataFrame,
    current_gw: int,
    team_data: dict,
    transfer_info: dict,
    chip_info: dict,
    snapshot_meta: dict | None,
) -> dict | None:
    data_path = PRECOMPUTE_FIXTURE_SCORES_PATH
    if not data_path.exists():
        return None

    try:
        enriched_df = pd.read_csv(data_path)
    except (OSError, ValueError) as exc:     # ValueError covers pandas' empty-file and parser errors
        logging.getLogger(__name__).warning("Precomputed data unreadable (%s): %s", data_path.name, exc)
        return None
    if enriched_df.empty or "player_id" not in enriched_df.columns:
        return None

    numeric_cols = [
        "player_id", "team_id", "price",
        "predicted_pts", "expected_pts", "pts_low", "pts_high",
        "captain_ev", "p_plays_full", "predicted_price_change",
        "combined_score", "value_score", "avg_difficulty",
        "blank_gws", "double_gws", "momentum_score",
    ]
    for col in numeric_cols:
        if col in enriched_df.columns:
            enriched_df[col] = pd.to_numeric(enriched_df[col], errors="coerce")

    if "player_id" in enriched_df.columns:
        enriched_df["player_id"] = pd.to_numeric(enriched_df["player_id"], errors="coerce").astype("Int64")
    if "team_id" in enriched_df.columns:
        enriched_df["team_id"] = pd.to_numeric(enriched_df["team_id"], errors="coerce").astype("Int64")

    my_player_ids = [int(p["element"]) for p in team_data.get("picks", []) if "element" in p]
    if not my_player_ids:
        return None

    # A squad player FPL added after the last data run isn't in the files yet: he stays in the squad and the money,
    # at 0 points, flagged "no projection yet" (audit A8-01: he dropped out, the squad was 14 and the money £6.7M less)
    missing = [pid for pid in my_player_ids if pid not in set(enriched_df["player_id"].dropna().astype(int))]
    new_rows = tm.unprojected_rows(enriched_df, missing, bootstrap) if missing else pd.DataFrame()
    if not new_rows.empty:
        enriched_df = pd.concat([enriched_df.assign(**{tm.UNPROJECTED_COL: False}), new_rows], ignore_index=True)
        enriched_df["player_id"] = enriched_df["player_id"].astype("Int64")
        enriched_df["team_id"] = enriched_df["team_id"].astype("Int64")

    # After a deadline, until the next precompute run, the files still describe the week that just
    # started: use their projection for the live next GW instead.
    enriched_df, gw_shifted = tm.shift_to_next_gw(enriched_df, int(current_gw) + 1)

    my_team = enriched_df[enriched_df["player_id"].isin(my_player_ids)].copy()
    others = enriched_df[~enriched_df["player_id"].isin(my_player_ids)].copy()
    if my_team.empty:
        return None

    xi_result = tm.pick_xi(my_team)

    return {
        "bootstrap": bootstrap,
        "fixtures_df": fixtures_df,
        "current_gw": current_gw,
        "my_player_ids": my_player_ids,
        "team_data": team_data,
        "transfer_info": transfer_info,
        "enriched_df": enriched_df,
        "my_team": my_team,
        "others": others,
        "xi_result": xi_result,
        "chip_info": chip_info,
        "snapshot_meta": snapshot_meta,
        "gw_notice": (
            f"The GW{int(current_gw)} deadline has passed and new projections aren't in yet, so the "
            f"advice uses the last update's projections for GW{int(current_gw) + 1}."
        ) if gw_shifted else None,
        "unprojected": new_rows["player_id"].astype(int).tolist() if not new_rows.empty else [],
    }


def _attach_sell_price(my_team: pd.DataFrame, transfer_info: dict) -> pd.DataFrame:
    """sell_price column on the squad: FPL selling price where known, else current price."""
    if not isinstance(my_team, pd.DataFrame) or my_team.empty:
        return my_team
    sp = transfer_info.get("selling_prices", {}) or {}
    my_team = my_team.copy()
    my_team["sell_price"] = my_team["player_id"].map(sp).fillna(my_team["price"]).astype(float)
    return my_team


def _with_selling_prices(runtime: dict, transfer_info: dict) -> dict:
    runtime["my_team"] = _attach_sell_price(runtime.get("my_team"), transfer_info)
    return runtime


# FPL data every team shares, cached once for all users (5 min), not per team.
@st.cache_data(ttl=300, show_spinner=False)
def cached_bootstrap() -> dict:
    return fetch_bootstrap()


@st.cache_data(ttl=300, show_spinner=False)
def cached_fixtures() -> pd.DataFrame:
    return fetch_fixtures()


def team_refresh_n() -> int:
    """This session's Refresh Data count: part of the per-team cache keys, so Refresh refetches only
    this user's team (st.cache_data can only clear a whole cache, i.e. every user's)."""
    return int(st.session_state.get("team_refresh_n", 0))


@st.cache_data(ttl=OWN_DATA_TTL_SECONDS, show_spinner=False)
def cached_entry_history(team_id: int, refresh: int = 0) -> dict:
    """entry/{id}/history/, fetched once per team per 5 min: the FT estimate, bank, value history and
    chips all read it. Raises on failure (not cached)."""
    return fetch_entry_history(int(team_id))


@st.cache_data(ttl=OWN_DATA_TTL_SECONDS, show_spinner=False)
def _cached_entry(team_id: int, refresh: int = 0) -> dict:
    """entry/{id}/ (the header's name, GW points and rank) once per team per 5 min; Refresh (refresh) fetches it
    again. Raises on failure, which isn't cached."""
    return fetch_entry(int(team_id))


def team_name(team_id: int) -> str | None:
    """The team's name for the header, or None when FPL doesn't answer (the header then says 'Team N')."""
    try:
        return str(_cached_entry(int(team_id), team_refresh_n()).get("name") or "") or None
    except (requests.RequestException, ValueError, AttributeError) as exc:
        logging.getLogger(__name__).warning("Team name for %s unavailable: %s", team_id, exc)
        return None


@st.cache_data(ttl=OWN_DATA_TTL_SECONDS, show_spinner=False)
def cached_transfers(team_id: int, refresh: int = 0) -> list:
    """entry/{id}/transfers/ once per team per 5 min: selling prices, pending transfers, FT estimate.
    Raises on failure (not cached)."""
    return fetch_transfers(int(team_id))


@st.cache_data(ttl=OWN_DATA_TTL_SECONDS, show_spinner=False)
def load_all_data(team_id: int, refresh: int = 0):
    """Team data live from the FPL API, projections from the data/ files.
    Cached for 5 mins per team; Refresh Data bumps `refresh` for this user. When the data/ files are missing or
    unreadable it returns the team data only (projections_missing).
    Every FPL call the advice depends on (bootstrap, fixtures, picks, history, transfers) raises on failure:
    the page then says FPL isn't answering and gives no advice, instead of planning on a default bank of 0,
    no chips or no pending transfers (I-DL-1, 19 Dec 2026)."""
    data_warnings: list[str] = []
    bootstrap   = cached_bootstrap()
    fixtures_df = cached_fixtures()
    current_gw  = fetch_current_gw(bootstrap)

    # The history first: a team that hasn't played a GW yet has no picks this GW (FPL answers 404), and
    # fetch_transfer_info says so (TeamNotStarted) instead of it reading as "no such team".
    entry_history = cached_entry_history(team_id, refresh)   # bank, FT estimate, value history, chips
    transfers = cached_transfers(team_id, refresh)           # pending transfers and selling prices
    transfer_info = fetch_transfer_info(team_id, current_gw, history=entry_history)
    transfer_info["transfers"] = transfers

    team_data     = fetch_my_team(team_id, current_gw)
    my_player_ids = [p["element"] for p in team_data["picks"]]

    # Free Hit squads revert after the GW: plan from the squad before the Free Hit.
    chips_played = transfer_info["chips_played"]
    if free_hit_played_in(chips_played, current_gw) and current_gw > 1:
        team_data = fetch_my_team(team_id, current_gw - 1)
        my_player_ids = [p["element"] for p in team_data["picks"]]
        data_warnings.append(f"GW{current_gw} was a Free Hit: planning from your GW{current_gw - 1} squad.")
    chip_info = build_chip_status(bootstrap, fixtures_df, current_gw, chips_played)

    # Transfers already made for the next GW: plan from the squad, bank and FTs after them.
    pend = apply_pending_transfers(my_player_ids, transfer_info["bank_balance"],
                                   int(transfer_info["free_transfers_est"]), transfers, int(current_gw) + 1)
    if pend["pending"]:
        _by_id = {p["element"]: p for p in team_data["picks"]}
        team_data = {**team_data, "picks": [
            _by_id.get(pid, {"element": pid, "position": 0, "multiplier": 1, "is_captain": False,
                             "is_vice_captain": False}) for pid in pend["squad_ids"]]}
        my_player_ids = list(pend["squad_ids"])
        transfer_info["bank_balance"] = pend["bank"]
    transfer_info["pending"] = pend

    # Selling prices (purchase price + half the rise) for every budget: transfers, chips, Free Hit.
    selling = compute_selling_prices(
        transfers, chips_played, my_player_ids,
        {e["id"]: e for e in bootstrap["elements"]}, transfer_info["first_event"],
    )
    transfer_info["selling_prices"] = {pid: v["sell"] for pid, v in selling.items()}
    transfer_info["selling_detail"] = selling
    transfer_info["selling_exact"] = bool(selling) and all(v["exact"] for v in selling.values())

    # Normal path: the data/ files committed by the precompute job, whatever
    # their age. The live pipeline only runs as a last resort, when the files
    # are missing or unreadable.
    try:
        is_fresh, file_snapshot_meta = _precompute_is_fresh(
            meta_path=PRECOMPUTE_META_PATH,
            data_path=PRECOMPUTE_FIXTURE_SCORES_PATH,
        )
        if file_snapshot_meta is not None:
            precomputed_runtime = _build_runtime_from_precomputed_files(
                bootstrap=bootstrap,
                fixtures_df=fixtures_df,
                current_gw=current_gw,
                team_data=team_data,
                transfer_info=transfer_info,
                chip_info=chip_info,
                snapshot_meta=file_snapshot_meta,
            )
            if precomputed_runtime is not None:
                precomputed_runtime["data_warnings"] = data_warnings
                precomputed_runtime["loaded_at"] = datetime.now(timezone.utc).isoformat()
                if not is_fresh:
                    _age_h = (
                        datetime.now(timezone.utc)
                        - _coerce_snapshot_datetime(file_snapshot_meta["created_at"])
                    ).total_seconds() / 3600.0
                    precomputed_runtime["stale_notice"] = (
                        f"Projections are {_age_h:.0f} h old (fresh means under "
                        f"{DATA_FRESH_MAX_HOURS} h), so the scheduled update may have stopped. "
                        "Your team data is live; player projections update when the "
                        "GitHub precompute workflow next succeeds."
                    )
                return _with_selling_prices(precomputed_runtime, transfer_info)
    except Exception as e:
        logging.getLogger(__name__).warning(f"Precomputed file path failed: {e}")

    # The data/ files are missing or unreadable: no projections until the next precompute run.
    # Team data from the FPL API is still shown (squad, money, chips, deadline).
    return {
        "projections_missing": True,
        "bootstrap": bootstrap,
        "fixtures_df": fixtures_df,
        "current_gw": current_gw,
        "my_player_ids": my_player_ids,
        "team_data": team_data,
        "transfer_info": transfer_info,
        "data_warnings": data_warnings,
    }


def _xpts(row) -> float:
    """Use expected_pts when present, else predicted_pts."""
    try:
        v = row.get("expected_pts")
    except AttributeError:
        v = None
    if v is not None and not pd.isna(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            logging.getLogger(__name__).debug("expected_pts not a number: %r", v)
    try:
        return float(row.get("predicted_pts", 0.0))
    except (AttributeError, TypeError, ValueError):
        logging.getLogger(__name__).debug("No projection to read in %r", row)
        return 0.0


dgw_next = tm.dgw_next   # a double NEXT GW (not later in the 5-GW window)


# The price-change model says -0.1 for almost every player (QA B3), so its numbers stay hidden
# until Phase 3's Price watch replaces it.
SHOW_PRICE_PREDICTIONS = False


def _pct(x, dp: int = 1) -> str:
    """'75%' / '1.8%': a percentage without a trailing '.0'."""
    try:
        txt = f"{round(float(x), dp):.{dp}f}"
    except (TypeError, ValueError):
        return "?"
    if "." in txt:
        txt = txt.rstrip("0").rstrip(".")
    return f"{'0' if txt in ('-0', '') else txt}%"


START_HELP = ("Chance he starts GW{gw}, from the minutes model: his recent starts and minutes, returns "
              "from injury and FPL's chance of playing. It doesn't know team news or a manager's plans.")


def start_chance(row, gw=None):
    """Chance of starting GW gw (default: the next GW) from the precomputed start_gw{N} column, or None."""
    gw = gw or globals().get("NEXT_GW")
    if gw is None:
        return None
    try:
        v = row.get(f"start_gw{int(gw)}")
    except (AttributeError, TypeError, ValueError):
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if v != v else v


def start_badge_html(row, gw=None) -> str:
    """The player's one availability figure (ui_html.availability_html): 'Starts 85% ⓘ' ('Starts —'
    when missing), plus FPL's own chance of playing next GW when FPL flags him."""
    gw = int(gw or globals().get("NEXT_GW") or 0)
    pid = row.get("player_id") if hasattr(row, "get") else None
    flag = ((globals().get("chance_map") or {}).get(int(pid))
            if pid is not None and pid == pid and gw == globals().get("NEXT_GW") else None)
    return availability_html(start_chance(row, gw), flag, START_HELP.format(gw=gw))


def _price_tag(change: float) -> str:
    try:
        c = float(change or 0.0)
    except (TypeError, ValueError):
        logging.getLogger(__name__).debug("Price change not a number: %r", change)
        c = 0.0
    if c > 0.05:
        return " ↑"
    if c < -0.05:
        return " ↓"
    return ""


def pick_points_col(df: pd.DataFrame) -> str:
    return "expected_pts" if isinstance(df, pd.DataFrame) and "expected_pts" in df.columns else "predicted_pts"



def render_decision_banner(title: str, primary_action: str, reasons: list) -> None:
    """A decision card: the call and its reasons, each text or (text, ⓘ help) (ui_html.decision_banner_html)."""
    st.markdown(decision_banner_html(title, primary_action, reasons), unsafe_allow_html=True)


def render_section_header(title: str) -> None:
    """A section's title in the Floodlit style: a card title, no rule line, no capitals (layout check S7)."""
    st.markdown(f"<div class='fl-card-title'>{_safe_text(title)}</div>", unsafe_allow_html=True)


def render_stat_cards(cards: list[dict]) -> None:
    """Stat cards in one grid, as many a row as fit (ui_html.stat_cards_html): none alone on a row when all fit
    (layout check P3: the 4th card wrapped on its own at 768 px)."""
    if cards:
        st.markdown(ui_html.stat_cards_html(cards), unsafe_allow_html=True)



_TABLES = [0]   # tables drawn this run: each gets its own keyed container (reset as the script reruns)


PICTURE_COLUMN_TYPES = ("image", "link")   # st.column_config types a phone row leaves out (no words to show)


def _column_formats(column_config: dict | None) -> tuple[dict, dict, set]:
    """(labels, formats (printf, or Streamlit's "percent": ui_html.cell_text), picture and link columns) from
    st.dataframe's column_config."""
    labels, formats, pictures = {}, {}, set()
    for col, cfg in (column_config or {}).items():
        if isinstance(cfg, dict):
            if cfg.get("label"):
                labels[col] = cfg["label"]
            fmt = (cfg.get("type_config") or {}).get("format")
            if isinstance(fmt, str) and ("%" in fmt or fmt == ui_html.PERCENT_FORMAT):
                formats[col] = fmt
            if (cfg.get("type_config") or {}).get("type") in PICTURE_COLUMN_TYPES:
                pictures.add(col)
        elif isinstance(cfg, str):
            labels[col] = cfg
    return labels, formats, pictures


def show_table(data, column_config: dict | None = None, row_ids: list | None = None, on_row=None, **kwargs) -> None:
    """A table: st.dataframe on laptops; on phones (under 640 px, floodlit.CSS) the same rows as stacked cards
    that wrap (ui_html.rows_html), so nothing hides behind a sideways scroll. row_ids and on_row: rows that open
    something (a player's page): a tap on any of a row's cells (laptop) or on its card (phone) calls
    on_row(row_ids[row]), which changes the URL; the page then runs again."""
    df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    _TABLES[0] += 1
    n = _TABLES[0]
    pick = dict(on_select="rerun", selection_mode="single-cell", key=f"fl_pick_table_{n}") if on_row else {}
    with st.container(key=f"fl_wide_{n}"):
        event = st.dataframe(df, column_config=column_config, **pick, **kwargs)
    if on_row:
        row = app_nav.picked_row(event.selection if event is not None else None)
        if row is not None and row < len(row_ids):
            on_row(row_ids[row])
            st.rerun()
    shown = df if kwargs.get("hide_index") else df.reset_index()
    labels, formats, pictures = _column_formats(column_config)
    cols = [str(c) for c in shown.columns if (column_config or {}).get(c, True) is not None]
    rows = shown.rename(columns=str).to_dict("records")
    if not on_row:
        st.markdown(ui_html.rows_html(rows, cols, labels, formats, skip=pictures), unsafe_allow_html=True)
        return
    # each phone card under a button the size of the card (floodlit.CSS): the card looks the same, a tap opens it
    title_col, rest = ui_html.phone_columns(rows, cols, pictures)
    for k, (r, rid) in enumerate(zip(rows[:ui_html.PHONE_TABLE_ROWS], row_ids)):
        with st.container(key=f"fl_rowlink_{n}_{k}"):
            st.markdown("<div class='fl-rows'>" + ui_html.row_html(r, title_col, rest, labels, formats) + "</div>",
                        unsafe_allow_html=True)
            st.button(f"Open {r.get(title_col, '')}", key=f"fl_rowbtn_{n}_{rid}", on_click=on_row, args=(rid,))
    note = ui_html.rows_note(len(rows))
    if note:
        st.markdown(f"<div class='fl-rows'>{note}</div>", unsafe_allow_html=True)


def open_player_page(player_id: int) -> None:
    """A player's page (Players' linked view), the team kept in the URL: a tap on a row of the Players list."""
    st.query_params.update(app_nav.player_page_params(player_id))


COMPACT_TABLE_PX = 360     # a compact table's height: its header and 9 rows at Streamlit's 35 px rows
COMPACT_TABLE_ROWS = 9     # rows that fit in it


def render_insight_table(
    df: pd.DataFrame,
    column_config: dict | None = None,
    default_sort: tuple[str, bool] | None = None,
    row_density: str = "normal",
):
    if df is None or df.empty:
        st.info("No data available for this view.")
        return
    table_df = df.copy()
    if default_sort and default_sort[0] in table_df.columns:
        table_df = table_df.sort_values(default_sort[0], ascending=default_sort[1])
    show_table(
        table_df,
        width="stretch",
        hide_index=True,
        # compact: at most COMPACT_TABLE_PX tall, scrolling; a shorter table is sized to its rows (no empty rows)
        height=COMPACT_TABLE_PX if row_density == "compact" and len(table_df) > COMPACT_TABLE_ROWS else "content",
        column_config=column_config or {},
    )


def _display_name(name: str, max_len: int = 20) -> str:
    """Compact long player names for tight UI cards."""
    txt = str(name or "").strip()
    if len(txt) <= max_len:
        return txt
    parts = [p for p in txt.split(" ") if p]
    if len(parts) >= 2:
        candidate = f"{parts[0]} {parts[-1]}"
        if len(candidate) <= max_len:
            return candidate
    return txt[: max(3, max_len - 3)].rstrip() + "..."


def verify_runtime_schema(my_team_df: pd.DataFrame, others_df: pd.DataFrame, fixtures: pd.DataFrame) -> list[str]:
    issues = []
    core_cols = {"player_id", "player_name", "team_id", "team_name", "position", "price", "predicted_pts"}
    missing_my = sorted(core_cols - set(my_team_df.columns))
    missing_other = sorted(core_cols - set(others_df.columns))
    if missing_my:
        issues.append(f"Your squad missing columns: {', '.join(missing_my)}")
    if missing_other:
        issues.append(f"Player pool missing columns: {', '.join(missing_other)}")
    fixture_cols = {"event", "team_h", "team_a", "team_h_difficulty", "team_a_difficulty"}
    missing_fix = sorted(fixture_cols - set(fixtures.columns))
    if missing_fix:
        issues.append(f"Fixtures missing columns: {', '.join(missing_fix)}")
    return issues



@st.cache_data(ttl=24 * 3600, show_spinner=False)
def _cached_gw_live(gw: int) -> dict:
    """Every player's points and minutes in a finished GW (they don't change once FPL has checked the data)."""
    return fetch_gw_live(int(gw))


@st.cache_data(ttl=OWN_DATA_TTL_SECONDS, show_spinner=False)
def _recent_gw_live(gw: int) -> dict:
    """Every player's points and minutes in a GW whose matches are played but which FPL hasn't finished: its bonus can
    still change, so they're kept as long as your own data, not a day."""
    return fetch_gw_live(int(gw))


def _gw_points(gw: int, finished: bool) -> dict:
    """Every player's points in a GW: a finished one's kept a day (_cached_gw_live), a provisional one's (all its
    matches played, FPL not finished) 5 minutes (_recent_gw_live)."""
    return {pid: v["points"] for pid, v in (_cached_gw_live if finished else _recent_gw_live)(int(gw)).items()}


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def _cached_past_pick_answer(team_id: int, gw: int) -> dict:
    """A team's picks for a finished GW as FPL gives them (entry/{id}/event/{gw}/picks/): the 15 players in their
    places after autosubs, each with his multiplier (the armband's, the vice's when the captain didn't play), the
    chip and the autosubs. A past GW doesn't change."""
    return fetch_my_team(int(team_id), int(gw))


def _cached_past_picks(team_id: int, gw: int) -> list[int]:
    """The 15 players a team picked for a finished GW (_cached_past_pick_answer)."""
    return [int(p["element"]) for p in _cached_past_pick_answer(team_id, gw)["picks"]]


@st.cache_data(ttl=OWN_DATA_TTL_SECONDS, show_spinner=False)
def _recent_pick_answer(team_id: int, gw: int, refresh: int = 0) -> dict:
    """A team's picks for a GW FPL hasn't finished (its autosubs and the vice's armband can still change), as FPL gives
    them: kept 5 minutes like the rest of your own data; Refresh (refresh) fetches them again."""
    return fetch_my_team(int(team_id), int(gw))


def _pick_answer(team_id: int, gw: int, finished: bool, refresh: int = 0) -> dict:
    """A team's picks for a GW: a finished one's kept a day (_cached_past_pick_answer), a provisional one's 5 minutes
    (_recent_pick_answer)."""
    return _cached_past_pick_answer(team_id, gw) if finished else _recent_pick_answer(team_id, gw, refresh)


FETCH_THREADS = 8   # FPL calls at once for the Season page: a season's picks and points in ~3 s, not ~13 s one by one


def _fetch_many(fn, keys: list[tuple]) -> list:
    """[fn(*key) for key in keys], called in parallel (fn: a cached FPL fetch). Each thread gets this run's context,
    so fn's st.cache_data works as it does in the script."""
    ctx = get_script_run_ctx()

    def one(key: tuple):
        add_script_run_ctx(threading.current_thread(), ctx)
        return fn(*key)

    with ThreadPoolExecutor(FETCH_THREADS) as pool:
        return list(pool.map(one, keys))


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_price_history() -> pd.DataFrame | None:
    """data/price_changes.csv (precompute's log of FPL's prices), None before it exists."""
    path = PRECOMPUTE_DIR / "price_changes.csv"
    return pd.read_csv(path, usecols=["run", "player_id", "cost"]) if path.exists() else None


CHIP_SHORT = planner.CHIP_SHORT
PLAN_TOTALS_HELP = (
    "Expected points minus hits over the planned GWs, for the best plan that uses a transfer now and "
    f"the best that rolls. The call also counts free transfers left at the end ({planner.FT_END_VALUE:g} pt each) and chips "
    "kept for later, so it can pick the slightly lower total."
    + (f" A plan that takes a hit next GW must gain at least {planner.HIT_MARGIN:g} pts over the best plan "
       "without one: the hit is certain, the gain only projected. Below that the call skips the hit and says "
       "the hit was close." if planner.HIT_MARGIN > 0 else "")
    + " Prices stay at today's for every GW: if your players' prices fall before a Free Hit week, its "
      "money is a little less than planned (about £1M over 3 GWs, about half a point)."
)


PLAN_STORE_SIZE = 256     # week-by-week plans kept, one per team and data version (oldest dropped)


@st.cache_resource(show_spinner=False)
def _plan_store() -> "OrderedDict[str, dict | None]":
    """Week-by-week plans by plan_key, shared by every session: made by the first page that needs one (Home on a
    first visit; a plan with chips to place can take 20-35 s), then shown on Home, Transfers, Chips and the AI
    Analyst."""
    from collections import OrderedDict
    return OrderedDict()


def plan_key(*parts) -> str:
    """One key per team and data version: a hash of the squad, the player pool and the plan's inputs."""
    import hashlib
    import pickle
    h = hashlib.sha1()
    for p in parts:
        if isinstance(p, pd.DataFrame):
            h.update(repr(list(p.columns)).encode())
            try:
                h.update(pd.util.hash_pandas_object(p, index=True).values.tobytes())
            except TypeError:                  # a column of lists or dicts
                h.update(pickle.dumps(p))
        else:
            h.update(repr(p).encode())
    return h.hexdigest()


def make_week_plan(my_team_df: pd.DataFrame, others_df: pd.DataFrame, bank_balance: float,
                   free_transfers: int, chip_info_json: str, next_gw: int, main_model: bool,
                   chip_plan: dict | None) -> dict | None:
    """planner.plan_team, None if it fails."""
    import pulp
    try:
        return planner.plan_team(my_team_df, others_df, float(bank_balance), int(free_transfers),
                                 json.loads(chip_info_json or "{}"), chip_plan, int(next_gw), main_model)
    except (ValueError, KeyError, TypeError, IndexError, pulp.PulpError) as e:
        logging.getLogger(__name__).warning(f"Week-by-week plan failed: {e}")
        return None


@st.cache_data(ttl=300, show_spinner=False)
def cached_chip_plan(my_team_df: pd.DataFrame, all_players_df: pd.DataFrame,
                     chip_info_json: str, current_gw: int, bank_balance: float) -> dict | None:
    if plan_chips is None:
        return None
    try:
        return plan_chips(my_team_df, all_players_df, json.loads(chip_info_json or "{}"),
                          int(current_gw), float(bank_balance))
    except Exception as e:
        logging.getLogger(__name__).warning(f"Chip plan failed: {e}")
        return None


def chip_lead_figure(row: dict, plan: dict, then: bool = False) -> tuple[str, str]:
    """Home's chip card leads with this, (the figure, why): an expiring Free Hit's gain over the whole plan ('+0.6
    over 6 GWs', ' (the GW17 move waits a week)': planner.plan_gain_parts), else the chip's points that week
    ('+13.8 pts with the plan's squad', ''; 'then' for a later week)."""
    if row.get("plan_gain"):
        return planner.plan_gain_parts(row["plan_gain"])
    return f"{ui_html.signed(float(row.get('gain', 0.0)), 1)} pts {'then ' if then else ''}{planner.chip_basis_text(plan)}", ""


def chip_plan_summary(plan: dict | None, lead: str | None = None) -> str:
    """'BB GW16 · FH GW17 · TC GW19' (+ chips let expire, gaining nothing or not fitting); an expiring Free Hit's gain
    over the plan after it ('FH GW17, +0.6 over 6 GWs (…)'), except for lead, the chip Home's card leads with
    (chip_lead_figure). The AI Analyst's chips line, each figure with its span, is fpl_phase7_analyst's
    build_chips_context."""
    if not plan:
        return ""

    def part(r: dict) -> str:
        name = f"{CHIP_SHORT.get(r['chip'], r['chip'])} GW{r['gw']}"
        over = planner.plan_gain_text(r["plan_gain"]) if r.get("plan_gain") else ""     # planner.chip_plan_after
        return f"{name}, {over}" if over and r["chip"] != lead else name
    parts = [part(r) for r in plan["plan"] if r["gw"]]
    short = lambda rows: "/".join(CHIP_SHORT.get(r["chip"], r["chip"]) for r in rows)
    let = [r for r in plan["plan"] if not r["gw"] and r.get("let_expire")]       # planner.chip_plan_after
    no_gain = [r for r in plan["plan"] if not r["gw"] and r.get("no_gain")]
    unplayed = [r for r in plan["plan"] if not r["gw"] and not r.get("no_gain") and not r.get("let_expire")]
    bits = [f"let {short([r])} expire: {planner.let_expire_text(r['let_expire'])}" for r in let] + (
        [f"{short(no_gain)} won't gain anything before it expires"] if no_gain else []) + (
        [f"let {short(unplayed)} expire: no week left before GW{plan['expires_gw']}" if plan.get("must_use")
         else f"hold {short(unplayed)} for a better week"] if unplayed else [])
    return " · ".join(parts + bits)


def chip_expiry_line(plan: dict | None) -> str:
    """'Your chips expire after GW19 and can't be carried over: WC GW17 · TC GW18 · BB GW19 · let FH expire: …' (the
    plan's use of each, chip_plan_summary): on Transfers and Chips."""
    if not plan or not plan.get("plan"):
        return ""
    return f"{chip_expiry_head(plan) or 'Chips'}: {chip_plan_summary(plan)}"


def chip_expiry_head(plan: dict | None) -> str:
    """'Your chips expire after GW19 and can't be carried over' (chip_planner's expiry), or ''."""
    return (f"Your chips expire after GW{plan['expires_gw']} and can't be carried over"
            if (plan or {}).get("expires_gw") else "")


def _cached_free_transfer_estimate(team_id: int, refresh: int = 0) -> tuple[int, int]:
    """(free transfers left for the next GW, that GW): the history's estimate less transfers already
    made for it. Raises if the history can't be fetched."""
    from fpl_phase1_model import estimate_free_transfers, free_transfers_left
    hist = cached_entry_history(int(team_id), refresh)
    last_gw = max([int(x["event"]) for x in hist.get("current", []) or []] or [0])
    # less the transfers already made for the next GW (load_all_data applies them to the squad too)
    return free_transfers_left(estimate_free_transfers(hist), cached_transfers(int(team_id), refresh), last_gw + 1), \
        last_gw + 1


def _estimate_free_transfers_for_team(team_id: int) -> tuple[int | None, int | None, Exception | None]:
    """(free transfers for the next deadline, that GW, None), or (None, None, the error) when FPL's
    history or transfers can't be fetched: no guessed count is put in the box (I-DL-1)."""
    try:
        return (*_cached_free_transfer_estimate(int(team_id), team_refresh_n()), None)
    except (requests.RequestException, ValueError, KeyError) as e:
        logging.getLogger(__name__).warning(f"Free-transfer estimate failed for {team_id}: {e}")
        return None, None, e


@st.cache_data(ttl=180, show_spinner=False)
def cached_transfer_options(my_team_df: pd.DataFrame, others_df: pd.DataFrame,
                            bank_balance: float, free_transfers: int) -> dict:
    """Every transfer option scored as the change in the best XI's points (transfer_maths):
    single moves, the best single next GW and over the horizon, two-move options and hit options."""
    cols = tm.point_columns(my_team_df)
    singles = tm.single_moves(my_team_df, others_df, bank_balance, cols)
    best_next, best_horizon = tm.best_singles(singles)
    pairs = tm.pair_moves(my_team_df, others_df, bank_balance, free_transfers, cols)
    return {"cols": cols, "singles": singles, "best_next": best_next, "best_horizon": best_horizon,
            "pairs": pairs, "hits": tm.hit_options(singles, pairs, free_transfers)}


AUTOSUB_LABEL = "incl. autosubs"
FREE_HIT_TOTAL_HELP = ("The Free Hit figure on Home: the Free Hit XI against your best XI, each "
                       "the starting XI's projected points with its top scorer counted twice as captain (benches "
                       "and autosubs aren't counted). Your XI is {whose}.")


def autosub_help(xi_result: dict | None, total: float | None = None) -> str:
    """The ⓘ line for an XI total that includes autosubs: the XI's own points and what autosubs add."""
    return ui_html.autosub_help_text((xi_result or {}).get("autosub_xpts", 0.0), total)


@st.cache_data(ttl=300, show_spinner=False)
def cached_free_hit(my_team_df: pd.DataFrame, others_df: pd.DataFrame, gw: int, next_gw: int,
                    bank_balance: float) -> "chip_planner.FreeHitPick":
    """chip_planner.free_hit_pick for one GW (a ~0.5 s solve over every player), per squad and data:
    for a GW the chip plan didn't pick a Free Hit squad for."""
    return chip_planner.free_hit_pick(pd.concat([my_team_df, others_df], ignore_index=True), gw, next_gw,
                                      chip_planner.free_hit_budget(my_team_df, bank_balance))


@st.cache_data(ttl=300, show_spinner=False)
def cached_xi_total(my_team_df: pd.DataFrame) -> tuple:
    """tm.xi_total_and_range (its autosub sum takes ~0.1 s): the same numbers on My Squad and Season Tracker."""
    return tm.xi_total_and_range(my_team_df)


WILDCARD_HELP = (
    "The plan tries the Wildcard next GW and in one later GW: the one where your squad falls furthest "
    "behind the best XI your money buys, never a GW with another chip. It plays it only if that beats "
    f"keeping it, which counts +{chip_planner.WILDCARD_HOLD_VALUE:g} pts while it can still be played later."
)
WILDCARD_EXPIRING_HELP = (
    "The Wildcard expires after GW{gw}, so the plan tries it in every GW up to then with the other chips (one a GW), "
    "the transfers planned again around it, and plays it where the plan scores most. Its figure: the plan's points "
    "over its GWs, plus 1 pt per free transfer left at the end, against the best plan without it. It is let expire "
    f"only if that beats playing it by more than {planner.EXPIRE_MARGIN:g} pts."
)


def transfer_decision(free_transfers: int, chip_plan: dict | None = None, week_plan: dict | None = None,
                      names: dict | None = None) -> tuple[str, list[str]]:
    """(recommendation, reasons): the same call on Home, Transfers and for the AI Analyst: the week-by-week plan's
    roll-or-use call (its first reason: the call's margin over the alternative). A Free Hit the chip plan plays next
    GW overrides it with its one line (planner.first_week_line: the Free Hit and when the next planned move happens).
    Without the plan (the planner failed, or HiGHS is missing) there's no call, and one line says why (audit A14-02:
    an older next-GW rule decided it, unsaid)."""
    chip_now = ((chip_plan or {}).get("this_gw") or {}).get("chip")
    if week_plan and chip_now != "Free Hit":
        return planner.transfer_call(week_plan, free_transfers, names or {})
    if week_plan:
        return "FREE HIT WEEK", [planner.first_week_line(week_plan, names or {})]
    logging.getLogger(__name__).warning("No week-by-week plan: no transfer call")
    return ui_html.NO_CALL, [ui_html.NO_PLAN_TEXT]


def render_ask_ai_bar(page: str) -> None:
    """'Ask AI' box at the foot of My Squad and the Transfer Planner. Hidden without an AI key, as the
    AI Analyst page is off then; the question is answered on the AI Analyst page."""
    if not analyst_status().get("llm_ready", False):
        return
    st.divider()
    _ai_col_q, _ai_col_btn = st.columns([4, 1])
    with _ai_col_q:
        _inline_question = st.text_input(
            "Ask AI",
            placeholder=f"Ask about your squad for GW{current_gw+1}...",
            key=f"inline_ai_{page}",
            label_visibility="collapsed",
        )
    with _ai_col_btn:
        _ask_pressed = st.button("Ask AI ◇", width="stretch", key=f"ask_ai_{page}")
    if _ask_pressed and _inline_question:
        st.session_state["_pending_ai_question"] = _inline_question
        go_to("analyst")


@st.cache_data(ttl=300, show_spinner=False)
def cached_differential_picks(others_df: pd.DataFrame, _bootstrap: dict, top_n: int = 15):
    """Keyed on others_df only: the leading underscore stops Streamlit hashing the 2 MB bootstrap."""
    return get_differential_picks(others_df, _bootstrap, top_n=top_n)


@st.cache_data(ttl=300, show_spinner=False)
def cached_score_all_formations(my_team_df: pd.DataFrame):
    return tm.formation_totals(my_team_df)



def dropdown_css(tokens: dict) -> str:
    """
    The dropdowns' colours (one <style> block). BaseWeb puts its own styles in the page head; ours sit in
    the body, after them, so they win at the same specificity wherever in the body they are.
    Light theme hover matches the chip/tag colour exactly for visual consistency.
    Dark theme uses a visible navy highlight.
    """
    is_light = tokens.get("name") == "light"
    # Light: solid chip colour so BaseWeb black background cannot bleed through
    # Dark: visible navy highlight
    bg       = "#F4F1EB" if is_light else tokens["surface"]
    text     = "#2F3038" if is_light else tokens["text"]
    # Chip colour from the screenshot — solid enough to fully hide BaseWeb default
    chip_bg  = "#DFC5C8" if is_light else "#2B3D66"   # light: solid warm pink matching chips
    chip_bg2 = "#D4B0B4" if is_light else "#3A4E7C"   # selected: slightly deeper
    border   = tokens["line"]
    primary  = tokens["primary"]

    return f"""<style>
    /* ── Dropdown override ── */

    /* Container backgrounds */
    html body [data-baseweb="menu"],
    html body [data-baseweb="menu"] ul,
    html body [role="listbox"] {{
        background: {bg} !important;
        background-color: {bg} !important;
        border: 1px solid {border} !important;
        box-shadow: 0 4px 16px rgba(0,0,0,0.12) !important;
    }}

    /* Default option state — must be fully opaque so hover is visible */
    html body [data-baseweb="menu"] li,
    html body [data-baseweb="menu"] [role="option"],
    html body [role="option"] {{
        background: {bg} !important;
        background-color: {bg} !important;
        color: {text} !important;
        -webkit-text-fill-color: {text} !important;
    }}
    html body [data-baseweb="menu"] li *,
    html body [data-baseweb="menu"] [role="option"] *,
    html body [role="option"] * {{
        color: {text} !important;
        -webkit-text-fill-color: {text} !important;
        background: transparent !important;
    }}

    /* Hover / focused / highlighted / selected — all BaseWeb states covered */
    html body [data-baseweb="menu"] li:hover,
    html body [data-baseweb="menu"] li:focus,
    html body [data-baseweb="menu"] li[data-highlighted="true"],
    html body [data-baseweb="menu"] li[data-focused="true"],
    html body [data-baseweb="menu"] li[aria-selected="true"],
    html body [data-baseweb="menu"] li[aria-current="true"],
    html body [data-baseweb="menu"] [data-highlighted="true"],
    html body [data-baseweb="menu"] [data-focused="true"],
    html body [role="option"]:hover,
    html body [role="option"]:focus,
    html body [role="option"][data-highlighted="true"],
    html body [role="option"][data-focused="true"],
    html body [role="option"][aria-selected="true"] {{
        background: {chip_bg} !important;
        background-color: {chip_bg} !important;
        color: {text} !important;
        -webkit-text-fill-color: {text} !important;
    }}

    /* Force text visible on all children of hovered items */
    html body [data-baseweb="menu"] li:hover *,
    html body [data-baseweb="menu"] li[data-highlighted="true"] *,
    html body [data-baseweb="menu"] li[data-focused="true"] *,
    html body [role="option"]:hover *,
    html body [role="option"][data-highlighted="true"] *,
    html body [role="option"][data-focused="true"] * {{
        color: {text} !important;
        -webkit-text-fill-color: {text} !important;
        background: transparent !important;
    }}

    /* Selected multiselect tags (chips like "Midfielder x") */
    html body [data-baseweb="tag"] {{
        background: {chip_bg2} !important;
        background-color: {chip_bg2} !important;
        border-color: {primary} !important;
    }}
    html body [data-baseweb="tag"] span,
    html body [data-baseweb="tag"] [role="button"],
    html body [data-baseweb="tag"] * {{
        color: {text} !important;
        -webkit-text-fill-color: {text} !important;
    }}
    /* Currently selected item shown greyed at top of dropdown */
    html body [data-baseweb="menu"] li[aria-disabled="true"],
    html body [role="option"][aria-disabled="true"] {{
        background: {bg} !important;
        color: {text} !important;
        opacity: 0.45 !important;
    }}
    </style>"""


def _coerce_snapshot_datetime(value) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        try:
            dt = datetime.fromisoformat(str(value))
        except (TypeError, ValueError):
            return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def get_snapshot_freshness_status(snapshot_meta: dict | None, events: list | None = None) -> dict | None:
    """The data's age and label (ui_html.freshness_label: fresh, waiting for the new GW's projections
    after a deadline, or stale past DATA_FRESH_MAX_HOURS), from the snapshot's own timestamp."""
    if not isinstance(snapshot_meta, dict):
        return None
    dt = _coerce_snapshot_datetime(snapshot_meta.get("created_at"))
    if dt is None:
        return None
    now = datetime.now(timezone.utc)
    age_min = max(0.0, (now - dt).total_seconds() / 60.0)
    label, tone = data_age_label(dt, now, last_passed_deadline(events, now), DATA_FRESH_MAX_HOURS)
    return {
        "label": label,
        "tone": tone,
        "age_min": age_min,
        "created_at": dt,
        "pipeline_status": str(snapshot_meta.get("status", "ready")).lower(),
    }



# Read team ID from ?team_id= URL param — per-user, no server-side sharing.
# Returns None on first visit (no param set), so the entry gate fires.
# Returns the user's own ID on return visits (they kept the URL/bookmark).
saved_team_id = _load_last_team_id()
if "cfg_team_id" not in st.session_state:
    # Use query-param ID if present, otherwise 0 so entry gate fires.
    st.session_state["cfg_team_id"] = int(saved_team_id) if saved_team_id else 0
if "cfg_team_id_text" not in st.session_state:
    st.session_state["cfg_team_id_text"] = str(saved_team_id) if saved_team_id else ""
if "entry_gate_team_id" not in st.session_state:
    st.session_state["entry_gate_team_id"] = str(saved_team_id) if saved_team_id else ""
if "cfg_bank_override" not in st.session_state:
    st.session_state["cfg_bank_override"] = 0.0
if "show_team_id_help" not in st.session_state:
    st.session_state["show_team_id_help"] = False
if "entry_gate_done" not in st.session_state:
    # True only if this user's own URL already has ?team_id= set from a prior visit.
    # False on a brand-new visit (no param) — entry gate always fires for new users.
    st.session_state["entry_gate_done"] = bool(saved_team_id)

# The app's styles match .streamlit/config.toml's dark theme (APP_THEME), injected before the entry gate
# so its first screen is themed too.
ui_tokens = get_theme_tokens(APP_THEME)
PLOTLY_THEME = build_plotly_theme(ui_tokens)
# every chart's defaults (legend and hover text too): the Floodlit colours and font, nothing under 13 px
import plotly.io as pio   # noqa: E402
pio.templates["floodlit"] = go.layout.Template(layout={**PLOTLY_THEME, "legend": {"font": {"size": 13}},
                                                       "hoverlabel": {"font": {"size": 13}}})
pio.templates.default = "plotly_dark+floodlit"
# Streamlit Community Cloud draws its badge and the owner's avatar over the page's foot: there (from the app's own
# address) the phone's tab bar and each page's end keep clear of them; local and other hosts unchanged (audit A9-01)
ON_STREAMLIT_CLOUD = app_nav.on_streamlit_cloud(st.context.url or st.context.headers.get("host", ""))
# every style in one block, the page's first element (layout check A1). On a first visit it applies only once
# Streamlit's raw-HTML chunk has loaded (st.html waits for its own chunk the same way), so it goes in the page's top
# slot, which Streamlit holds at 1 px until the CSS applies (st.container(height=1)): its loading placeholder never
# shows, and nothing shows unstyled. Home's title and placeholder, or the entry screen, go in the same slot, first
# (PAGE_HEAD: the CSS's own element above it would push it when it goes); floodlit.CSS lets the slot grow where
# Streamlit put it, so it never moves, and hides it on the other pages (it holds only the CSS there).
TOP_SLOT = st.container(key="fl_top", height=1, border=False)
with TOP_SLOT:
    PAGE_HEAD = st.empty()
    st.markdown(floodlit.one_style(BASE_CSS, global_styles_css(ui_tokens), dropdown_css(ui_tokens), ENTRY_CSS,
                                   floodlit.CSS, floodlit.cloud_badge_css(ON_STREAMLIT_CLOUD)), unsafe_allow_html=True)

# Settings' values live in its widgets' keys; saved again here so they survive while Settings isn't open
# (Streamlit drops a widget's value on a run that doesn't draw it).
for _k in ("cfg_free_transfers", "cfg_bank_override"):
    if _k in st.session_state:
        st.session_state[_k] = st.session_state[_k]


# ── Navigation (app_nav.py): a URL per section, five tabs; Season, Settings and the AI Analyst under More ──
def _run_page() -> None:
    """Each section's code runs further down this script (app_nav.PAGE_OF names it); st.navigation only
    picks which, from the URL."""


ANALYST_READY = bool(analyst_status().get("llm_ready", False))
# every section has its page (a link to /analyst works); More lists the AI Analyst only with its key set
NAV_PAGES = {s.key: st.Page(_run_page, title=s.title, icon=s.icon, url_path=s.key, default=(s.key == "home"))
             for s in app_nav.SECTIONS}
_nav_page = st.navigation(list(NAV_PAGES.values()), position="hidden")
_pages_asked = getattr(get_script_run_ctx(), "pages_manager", None)    # Streamlit's own: every name read guarded,
_pages_all = getattr(_pages_asked, "get_pages", None)                    # so a later Streamlit only skips this
if (callable(_pages_all) and st.query_params.get("team_id")
        and app_nav.unknown_page(getattr(_pages_asked, "intended_page_script_hash", None),
                                 getattr(_pages_asked, "intended_page_name", None),
                                 {h: str(p.get("url_pathname") or "") for h, p in _pages_all().items()})):
    # an unknown page opens Home, and Streamlit's new URL for it drops the query: the team goes back in (audit A6-04)
    st.query_params["team_id"] = st.query_params["team_id"]
section = next(k for k, p in NAV_PAGES.items() if p is _nav_page)
nav_view = app_nav.view_of(section, st.query_params.get("view"))
page = app_nav.page_of(section, nav_view)
_nav_page.run()


def team_link_params(team_id: int | None = None) -> dict:
    """The query string every link carries: the team shown, so reload, Back and a shared link keep it."""
    tid = int(team_id if team_id is not None else st.session_state.get("cfg_team_id", 0) or 0)
    return {"team_id": str(tid)} if tid > 0 else {}


def go_to(section_key: str) -> None:
    """Open a section from code (a button), keeping the team in the URL."""
    st.switch_page(NAV_PAGES[section_key], query_params=team_link_params())


if not bool(st.session_state.get("entry_gate_done", False)):
    with PAGE_HEAD.container():          # in the page's top slot (render_entry_gate)
        render_entry_gate()
    st.stop()

POSITION_COLOR_MAP = {
    "Goalkeeper": ui_tokens["primary"],
    "Defender": ui_tokens["accent"],
    "Midfielder": ui_tokens["warning"],
    "Forward": ui_tokens["danger"],
}
PLOTLY_PRIMARY = ui_tokens["primary"]
PLOTLY_ACCENT = ui_tokens["accent"]
PLOTLY_WARNING = ui_tokens["warning"]
PLOTLY_DANGER = ui_tokens["danger"]
PLOTLY_TEXT = ui_tokens["text"]
PLOTLY_SURFACE = ui_tokens["surface"]
PLOTLY_XPTS_SCALE = [[0, ui_tokens["line_strong"]], [0.5, ui_tokens["accent"]], [1, ui_tokens["primary"]]]

def _entry_or_empty(team_id: int) -> dict:
    """FPL's entry/{id}/ (name, overall points and rank), or {} when FPL doesn't answer."""
    try:
        return _cached_entry(int(team_id), team_refresh_n()) or {}
    except (requests.RequestException, ValueError, AttributeError) as exc:
        logging.getLogger(__name__).warning("Entry for %s unavailable: %s", team_id, exc)
        return {}


def team_header(team_id: int, projected: float | None = None) -> str:
    """The team's header (ui_html.team_header_html): name, FPL's points for the latest GW from the entry (live while
    its matches are played: FPL's own running total), your XI's projection for the next GW (projected: once the
    team's data has loaded, header_projection) and FPL's overall rank."""
    entry = _entry_or_empty(team_id)
    try:
        events = cached_bootstrap().get("events", [])
    except (requests.RequestException, ValueError) as exc:
        logging.getLogger(__name__).warning("Gameweeks for the header unavailable: %s", exc)
        events = []
    f = team_view.header_figures(entry, events)
    name = str(entry.get("name") or "").strip() or None
    return ui_html.team_header_html(team_label(name, team_id), team_id, f["gw"], f["gw_points"], f["live"],
                                    f["next_gw"], projected, f["rank"])


def render_nav_bars(active_section: str, team_id: int) -> tuple[DeltaGenerator, DeltaGenerator]:
    """The top tab bar (laptop: the app's name, the tabs with More's pages as tabs of their own, the team's
    header on the right, then Settings' gear; phone: the team's header only) and the slot of the phone's bottom tab
    bar (draw_bottom_bar). Every link keeps the team in the URL. Returns the header's slot (the team's name and
    figures go in once FPL's entry has loaded, inside a bar already drawn: nothing moves, layout check A1) and the
    bottom bar's."""
    qp = team_link_params(team_id)
    st.html(floodlit.active_tab_css(app_nav.bar_tab(active_section), active_section))     # CSS only: no room taken
    with st.container(key="fl_topbar", horizontal=True):
        st.markdown(ui_html.brand_html(app_nav.APP_NAME), unsafe_allow_html=True)
        # laptops show More's pages as their own tabs (Streamlit's popover menu fails an accessibility check)
        for k in app_nav.laptop_tabs(ANALYST_READY):
            with st.container(key=f"fl_nav_{k}"):
                st.page_link(NAV_PAGES[k], label=app_nav.SECTION[k].title, query_params=qp,
                             help=app_nav.SECTION[k].title)    # the tooltip when only its icon shows
        # the team's header, then Settings as a gear (its name only for screen readers and the tooltip; phones keep
        # Settings under More); lit like a tab while Settings is open (floodlit.active_tab_css)
        with st.container(key="fl_hdr", horizontal=True):
            header = st.empty()
            gear = app_nav.LAPTOP_GEAR
            with st.container(key=f"fl_nav_{gear}"):
                st.page_link(NAV_PAGES[gear], label=app_nav.SECTION[gear].title, query_params=qp,
                             help=app_nav.SECTION[gear].title)
    return header, st.empty()


BOTTOM_SLOT = None          # the phone's tab bar's slot, in the bars (render_nav_bars)
BOTTOM_DRAWN = False        # drawn this run


def draw_bottom_bar() -> None:
    """The phone's bottom tab bar (the five tabs), into its slot, once a run. On a session's first run it's drawn
    only once the page is (the script's end, or _stop()): on a first visit floodlit.CSS waits for Streamlit's
    raw-HTML chunk, and a bar drawn before it sits in the page's flow and then goes to the foot of the screen,
    which Chrome counts as a layout shift even while the bar is hidden (layout check A1). Later runs draw it at
    once, in place of the last run's."""
    global BOTTOM_DRAWN
    if BOTTOM_SLOT is None or BOTTOM_DRAWN:
        return
    BOTTOM_DRAWN = True
    st.session_state["_bottom_bar_seen"] = True
    qp = team_link_params(team_id_input)
    with BOTTOM_SLOT.container(key="fl_bottombar", horizontal=True):
        for s in app_nav.SECTIONS:
            if s.in_bar:
                with st.container(key=f"fl_tab_{s.key}"):
                    st.page_link(NAV_PAGES[s.key], label=s.title, icon=s.icon, query_params=qp)


if st.session_state.get("show_team_id_help", False):
    st.session_state["show_team_id_help"] = False
    render_team_id_help_dialog()

team_id_input = int(st.session_state["cfg_team_id"])
bank_override = float(st.session_state["cfg_bank_override"])

if team_id_input <= 0:
    st.warning("Team ID is not set. Enter your FPL Team ID in Settings and click GO.")
    st.stop()

# the tab bars at once; the team's header fills in once FPL's entry has loaded. Streamlit holds their slot at 1 px
# until floodlit.CSS applies and lays it over the space above the page, so nothing shows unstyled and nothing in the
# page moves (on a first visit the CSS waits for Streamlit's raw-HTML chunk: layout check A1)
with st.container(key="fl_bars", height=1, border=False):
    HEADER_SLOT, BOTTOM_SLOT = render_nav_bars(section, team_id_input)
if st.session_state.get("_bottom_bar_seen"):      # not the session's first run (draw_bottom_bar)
    draw_bottom_bar()


def _wide(html: str) -> str:
    """HTML for the page's top slot, widened to the content's width from inside (floodlit's .fl-wide: the slot
    keeps Streamlit's own place and width, so it never moves, layout check A1)."""
    return f"<div class='fl-wide'>{html}</div>"


def notice_in_top_slot(text: str) -> None:
    """A page's one plain line when it stops before a team loads (not started yet), in the page's top slot (under
    Home's title): it comes with the page's CSS and in its place (an st.info showed first, unstyled and in
    Streamlit's narrow column, and moved when the CSS applied: layout shift 0.133 on Settings, 21 Dec)."""
    with TOP_SLOT:
        st.markdown(_wide(ui_html.notice_html(text)), unsafe_allow_html=True)


# Home: the title and the deadline at once (from FPL's next event), and on a first visit this session the
# placeholder of the three cards under them, before the team's data loads and the plan is made (a few seconds the
# first time), all one element in the page's top slot, so nothing in it moves when the CSS applies (layout check
# A1); the data status fills in under it. _stop() clears the placeholder on any early exit.
PLAN_WAIT = HOME_STATUS = None     # Home's title with the placeholder (while it's up), and the data status's slot
HOME_HEAD_HTML = ""                # Home's title and deadline, which stay when the placeholder goes
HOME_HEAD_DONE = False
if section == "home":
    with TOP_SLOT:         # the page's top slot, with the CSS: it grows where Streamlit put it (layout check A1)
        try:
            _next_ev = next((e for e in cached_bootstrap().get("events", []) if e.get("is_next")), None)
        except (requests.RequestException, ValueError) as exc:
            logging.getLogger(__name__).warning("Next event for Home's title unavailable: %s", exc)
            _next_ev = None
        if _next_ev:
            _early_deadline = (_coerce_snapshot_datetime(str(_next_ev["deadline_time"]).replace("Z", "+00:00"))
                               if _next_ev.get("deadline_time") else None)
            HOME_HEAD_HTML = (f"<h1 class='fl-title'>Gameweek {int(_next_ev['id'])}</h1>"
                              + (f"<div class='fl-deadline'>{_safe_text(ui_html.deadline_long_text(_early_deadline, st.context.timezone))}"
                                 "</div>" if _early_deadline else ""))
        _waiting = team_id_input not in st.session_state.get("_planned_teams", set())
        _head = PAGE_HEAD
        if HOME_HEAD_HTML or _waiting:     # while the team loads it says if FPL is slow (drawn again without that below)
            _head.markdown(_wide(HOME_HEAD_HTML + (ui_html.plan_wait_html(planner.HORIZON, loading=True)
                                                   if _waiting else "")), unsafe_allow_html=True)
        if _waiting:
            PLAN_WAIT = _head
        if HOME_HEAD_HTML:
            HOME_STATUS = st.empty()
            HOME_HEAD_DONE = True


def _clear_wait() -> None:
    """Take Home's placeholder down (its title and deadline stay): before a page that stops early draws (not
    started, FPL down, no projections), so what it draws isn't pushed up when the placeholder goes (layout check A1)."""
    if PLAN_WAIT is None:
        return
    if HOME_HEAD_HTML:
        PLAN_WAIT.markdown(_wide(HOME_HEAD_HTML), unsafe_allow_html=True)
    else:
        PLAN_WAIT.empty()


def _stop() -> None:
    """st.stop(), clearing Home's placeholder first and drawing the phone's tab bar (draw_bottom_bar)."""
    _clear_wait()
    draw_bottom_bar()
    st.stop()


# Free transfers: the estimate from FPL's history (after Home's placeholder is up: two FPL calls for a new team)
_ft_team = int(st.session_state.get("cfg_team_id", 0) or 0)
_ft_error = None          # FPL's history/transfers failed: no advice this run (raised where the team loads)
if _ft_team > 0:
    # Fill the Free transfers box from the estimate only for a new team or a new gameweek;
    # a number you typed is kept otherwise (Refresh Data included).
    _ft_est, _ft_gw, _ft_error = _estimate_free_transfers_for_team(_ft_team)
if _ft_team > 0 and _ft_error is None:
    _new_team = st.session_state.get("cfg_free_transfers_team") != _ft_team
    _new_gw = _ft_gw is not None and st.session_state.get("cfg_free_transfers_gw") not in (None, _ft_gw)
    # a value still equal to the last estimate wasn't typed: follow the estimate (e.g. a transfer
    # made since, then Refresh)
    _untyped = st.session_state.get("cfg_free_transfers") == st.session_state.get("cfg_free_transfers_est")
    if _new_team or _new_gw or "cfg_free_transfers" not in st.session_state or _untyped:
        st.session_state["cfg_free_transfers"] = _ft_est
        st.session_state["cfg_free_transfers_team"] = _ft_team
    st.session_state["cfg_free_transfers_est"] = _ft_est
    if _ft_gw is not None:
        st.session_state["cfg_free_transfers_gw"] = _ft_gw
if "cfg_free_transfers" not in st.session_state:
    st.session_state["cfg_free_transfers"] = 1

HEADER_SLOT.markdown(team_header(team_id_input), unsafe_allow_html=True)

if "run" not in st.session_state:
    st.session_state["run"] = False

def _is_missing_team(err: Exception) -> bool:
    """True when FPL answered 404 for this team (the ID doesn't exist)."""
    resp = getattr(err, "response", None)
    return getattr(resp, "status_code", None) == 404 or "404 Client Error" in str(err)


def _is_fpl_updating(err: Exception) -> bool:
    """FPL answers 503 ('The game is being updated') for a while after each deadline."""
    resp = getattr(err, "response", None)
    txt = str(err).lower()
    return (getattr(resp, "status_code", None) == 503 or "503" in txt or "being updated" in txt
            or "being updated" in str(getattr(resp, "text", "") or "").lower())


FPL_UPDATING_LINE = "FPL is updating after the deadline, back shortly."
FPL_DOWN_LINE = "FPL isn't answering right now, so there's no advice until it does. Try again in a few minutes."


def fpl_unavailable_line(err: Exception) -> str | None:
    """The one plain line for a failed FPL call the advice depends on (503 / updating, timeout, connection
    error, unreadable answer), or None for anything else. A missing team (404) is not "unavailable"."""
    if _is_missing_team(err):
        return None
    if _is_fpl_updating(err):
        return FPL_UPDATING_LINE
    return FPL_DOWN_LINE if isinstance(err, requests.RequestException) else None


def team_not_started_line(err: Exception, events: list) -> str:
    """The one plain line for a team that hasn't played a GW yet, with its first deadline when known, written as
    the title's deadline is (ui_html.deadline_long_text, the viewer's time: layout check H15)."""
    ev = next((e for e in events or [] if e.get("id") == err.first_gw), None)
    dl = (_coerce_snapshot_datetime(str(ev["deadline_time"]).replace("Z", "+00:00"))
          if ev and ev.get("deadline_time") else None)
    when = f" ({ui_html.deadline_long_text(dl, st.context.timezone).removeprefix('Deadline ')})" if dl else ""
    return (f"Team {err.team_id} plays its first gameweek in GW{err.first_gw}. FPL shows your squad after "
            f"that deadline{when}, and your advice starts then. Meanwhile, here are the top projected players.")


def data_status_text(snapshot_meta: dict | None, events: list | None) -> str:
    """The data status line: 'Data as of 2026-12-20 18:36 UTC · Projections fresh · updated 1h 9m ago' (the data's
    own time, the last deadline and the 30 h rule), or 'Data age unknown'. Home under the deadline, other pages at
    their foot."""
    fresh = get_snapshot_freshness_status(snapshot_meta, events)
    if not fresh:
        return "Data age unknown"
    return f"Data as of {fresh['created_at'].strftime('%Y-%m-%d %H:%M')} UTC \u00b7 {fresh['label']}"


def show_status_without_team(events: list | None) -> None:
    """The data status for the pages that stop before a team loads (not started yet, FPL not answering): under
    Home's deadline, at the foot of the other pages (layout check H14), from the data files' own time."""
    _, meta = _precompute_is_fresh(PRECOMPUTE_META_PATH, PRECOMPUTE_FIXTURE_SCORES_PATH)
    status = data_status_text(meta, events)
    if section == "home" and HOME_STATUS is not None:
        HOME_STATUS.markdown(_wide(f"<div class='fl-small'>{_safe_text(status)}</div>"), unsafe_allow_html=True)
    else:
        st.markdown(ui_html.foot_html(app_nav.APP_NAME, status), unsafe_allow_html=True)


TOP_PLAYERS = 10    # players per position in the team-free projections (floodlit.TOP_TABLE_PX fits 10)


def _render_projections_without_team():
    """What needs no team and no FPL call: the latest precomputed projections, top 10 per position."""
    path = PRECOMPUTE_DIR / "player_fixture_scores.csv"
    if not path.exists():
        return
    try:
        p = pd.read_csv(path)
    except (OSError, ValueError) as exc:
        logging.getLogger(__name__).warning("Projections unreadable: %s", exc)
        caption("The latest projections can't be read right now.")
        return
    if "expected_pts" not in p.columns:
        return
    # FPL's short names for players and clubs: the file's own (precompute.add_short_names), so they show when FPL is
    # down (audit A8-04); a file from before they were stored takes them from the bootstrap when FPL answers
    if "player_short" in p.columns:
        p["player_name"], p["team_name"] = p["player_short"], p.get("team_short", p["team_name"])
    else:
        try:
            boot = cached_bootstrap()
        except (requests.RequestException, ValueError) as exc:
            logging.getLogger(__name__).warning("Short names for the projections unavailable: %s", exc)
            boot = {}
        web = {int(e["id"]): e.get("web_name") for e in boot.get("elements", []) if e.get("web_name")}
        short = {int(t["id"]): t.get("short_name") for t in boot.get("teams", []) if t.get("short_name")}
        if "player_id" in p.columns:
            p["player_name"] = p["player_id"].map(web).fillna(p["player_name"])
        if "team_id" in p.columns:
            p["team_name"] = p["team_id"].map(short).fillna(p["team_name"])
    # two tables a row on laptops, each through show_table (stacked rows on phones: layout check H12, H13), at a
    # fixed height that floodlit.CSS keeps while Streamlit loads them, so nothing below jumps (layout check A1)
    st.markdown("<div class='fl-card-title'>Top projected players next GW</div>", unsafe_allow_html=True)
    with st.container(key="fl_top_proj"):
        for pair in (tm.POS[:2], tm.POS[2:]):
            for c, pos in zip(st.columns(2, gap="medium"), pair):
                with c:
                    st.markdown(f"<div class='fl-card-title'>{_safe_text(pos)}s</div>", unsafe_allow_html=True)
                    g = p[p["position"] == pos].nlargest(TOP_PLAYERS, "expected_pts")
                    show_table(g[["player_name", "team_name", "expected_pts"]].rename(
                        columns={"player_name": "Player", "team_name": "Team", "expected_pts": "xPts"}).round(2),
                        hide_index=True, width="stretch", height=floodlit.TOP_TABLE_PX,
                        column_config={"xPts": st.column_config.NumberColumn(format="%.2f")})


PROJECTIONS_MISSING_NOTICE = "Projections are missing right now; the next update will rebuild them."


def _render_team_without_projections(data: dict):
    """The data/ files are missing or unreadable: what needs no projections, from the FPL API."""
    boot, info = data["bootstrap"], data.get("transfer_info", {}) or {}
    els = {e["id"]: e for e in boot.get("elements", [])}
    teams = {t["id"]: t.get("short_name", t.get("name", "")) for t in boot.get("teams", [])}
    pos = {t["id"]: t.get("singular_name", "") for t in boot.get("element_types", [])}
    sell = info.get("selling_prices", {}) or {}
    rows = []
    for pid in data.get("my_player_ids", []):
        e = els.get(int(pid), {})
        rows.append({"Player": e.get("web_name", str(pid)), "Pos": pos.get(e.get("element_type"), ""),
                     "Club": teams.get(e.get("team"), ""), "£": e.get("now_cost", 0) / 10,
                     "Sells for": float(sell.get(int(pid), e.get("now_cost", 0) / 10)),
                     "News": e.get("news", "") or ""})
    squad = pd.DataFrame(rows)
    bank = float(info.get("bank_balance", 0.0) or 0.0)
    nxt = next((ev for ev in boot.get("events", []) if ev.get("is_next")), None)
    available = float(squad["Sells for"].sum()) + bank if not squad.empty else bank
    dl = (_coerce_snapshot_datetime(str(nxt["deadline_time"]).replace("Z", "+00:00"))
          if nxt and nxt.get("deadline_time") else None)
    render_stat_cards([{"label": "Bank", "value": f"\u00a3{bank:.1f}M", "delta": "", "tone": "neutral"},
                       {"label": "Money available", "value": f"\u00a3{available:.1f}M", "delta": "", "tone": "neutral"}]
                      + ([{"label": f"GW{nxt['id']}", "value": "Deadline", "tone": "neutral",
                           "delta": ui_html.deadline_long_text(dl, st.context.timezone).removeprefix("Deadline ")}]
                         if dl else []))
    try:
        chips = compute_chip_availability(info.get("chips_played", []) or [], boot.get("chips"), int(data["current_gw"]))
        if chips.get("available_chips"):
            caption("Chips left: " + ", ".join(chips["available_chips"]))
    except Exception:
        logging.getLogger(__name__).warning("Chip availability failed", exc_info=True)
    render_section_header("Your squad")
    show_table(squad, hide_index=True, width="stretch",
                 column_config={"£": st.column_config.NumberColumn(format="£%.1f"),
                                "Sells for": st.column_config.NumberColumn(format="£%.1f")})


def _use_typed_team_id():
    digits = "".join(ch for ch in str(st.session_state.get("retry_team_id", "")) if ch.isdigit())
    if digits:
        st.session_state["cfg_team_id"] = int(digits)
        st.session_state["cfg_team_id_text"] = digits
        _save_last_team_id(digits)


try:
    if _ft_error is not None:     # the free-transfer estimate's FPL calls failed: same as a failed load
        raise _ft_error
    data = load_all_data(int(team_id_input), team_refresh_n())
    if PLAN_WAIT is not None:     # FPL has answered: the placeholder stays for the plan, without "FPL is slow"
        PLAN_WAIT.markdown(_wide(HOME_HEAD_HTML + ui_html.plan_wait_html(planner.HORIZON, loading=False)),
                           unsafe_allow_html=True)
except Exception as e:
    _clear_wait()
    logging.getLogger(__name__).warning(f"Loading team {team_id_input} failed: {e}")
    if isinstance(e, TeamNotStarted):
        # A real answer, not a failure: the squad is public only after the team's first deadline.
        notice_in_top_slot(team_not_started_line(e, cached_bootstrap().get("events", [])))
        _render_projections_without_team()
        show_status_without_team(cached_bootstrap().get("events", []))
        _stop()
    if (_line := fpl_unavailable_line(e)) is not None:
        # No advice on missing data: one plain line and the team-free projections (I-DL-1), in the page's top slot
        # like the not-started notice, so it comes with the CSS and doesn't jump on load.
        notice_in_top_slot(_line)
        _render_projections_without_team()
        show_status_without_team(None)
        _stop()
    if _is_missing_team(e):
        st.error(f"No FPL team found with ID {int(team_id_input)}. Check the number in your FPL web address "
                 "(fantasy.premierleague.com/entry/<ID>/event/...).")
    else:
        st.error("Couldn't load your FPL data just now. Check your connection and try again.")
    _tid_col, _go_col = st.columns([3, 1])
    _tid_col.text_input("FPL Team ID", value=str(int(team_id_input)), key="retry_team_id")
    _go_col.button("Load team", on_click=_use_typed_team_id, width="stretch", key="retry_team_go")
    _stop()

_save_last_team_id(team_id_input)   # the URL always carries the team shown, however it was chosen

if data.get("projections_missing"):
    _clear_wait()
    st.info(PROJECTIONS_MISSING_NOTICE)
    _render_team_without_projections(data)
    _stop()

snapshot_meta = data.get("snapshot_meta") if isinstance(data, dict) else None
data_warnings = list(data.get("data_warnings", []) or [])
# Every freshness badge uses the data's own timestamp, the last deadline and the 30 h rule.
runtime_freshness = get_snapshot_freshness_status(snapshot_meta, (data.get("bootstrap") or {}).get("events"))
data_as_of = data_status_text(snapshot_meta, (data.get("bootstrap") or {}).get("events"))

bank_balance_top = float(
    bank_override if bank_override > 0 else float(data.get("transfer_info", {}).get("bank_balance", 0.0))
)

# The section's title; under it on Home the status line (GW, the deadline in the viewer's time, bank, free
# transfers, the data status) and on Transfers bank and free transfers. The other pages give the data status
# at their foot. The team's own header is in the tab bar (render_nav_bars).
_team_id_hdr = int(st.session_state["cfg_team_id"])
_next_event = next((e for e in (data.get("bootstrap") or {}).get("events", [])
                    if e.get("id") == int(data["current_gw"]) + 1), None)
_deadline_at = (_coerce_snapshot_datetime(str(_next_event["deadline_time"]).replace("Z", "+00:00"))
                if _next_event and _next_event.get("deadline_time") else None)
_title = f"Gameweek {int(data['current_gw']) + 1}" if section == "home" else app_nav.SECTION[section].title
if section == "home" and HOME_HEAD_DONE:     # the title and deadline went up before the data: the status now
    HOME_STATUS.markdown(_wide(f"<div class='fl-small'>{_safe_text(data_as_of)}</div>"), unsafe_allow_html=True)
elif section == "home":     # the deadline in the viewer's time, then the data status
    st.markdown(f"<h1 class='fl-title'>{_safe_text(_title)}</h1>"
                + (f"<div class='fl-deadline'>{_safe_text(ui_html.deadline_long_text(_deadline_at, st.context.timezone))}"
                   "</div>" if _deadline_at else "") + f"<div class='fl-small'>{_safe_text(data_as_of)}</div>",
                unsafe_allow_html=True)
else:
    st.markdown(f"<h1 class='fl-title'>{_safe_text(_title)}</h1>", unsafe_allow_html=True)
if section == "transfers":
    st.markdown(ui_html.money_line_html(bank_balance_top, int(st.session_state.get("cfg_free_transfers", 1))),
                unsafe_allow_html=True)


def render_view_switch(section_key: str, current: str | None) -> None:
    """Home's and Players' two views as a switch; the choice goes in the URL (?view=) and only the chosen
    view's code runs. On a view a link opens (a player's page) none is selected: any of them goes back."""
    views = dict(app_nav.VIEWS.get(section_key, ()))
    if not views:
        return
    # a radio drawn as a switch (AppTest can't rerun st.segmented_control in Streamlit 1.53); keyed by the
    # view shown, so Back or a link that changes ?view= shows the right one selected
    keys = list(views)
    choice = st.radio("View", keys, index=keys.index(current) if current in keys else None, format_func=views.get,
                      horizontal=True, key=f"view_{section_key}_{current}", label_visibility="collapsed")
    if choice and choice != current:
        st.query_params["view"] = choice
        st.rerun()


render_view_switch(section, nav_view)
if data.get("stale_notice"):
    st.warning(str(data["stale_notice"]))
if data.get("gw_notice"):
    st.info(str(data["gw_notice"]))
if data.get("unprojected"):      # a squad player new in FPL since the last data run (tm.unprojected_rows)
    _wn = {e["id"]: e.get("web_name", str(e["id"])) for e in data["bootstrap"].get("elements", [])}
    st.info(ui_html.unprojected_text([_wn.get(p, str(p)) for p in data["unprojected"]]))
_pend = (data.get("transfer_info") or {}).get("pending") or {}
if _pend.get("pending"):
    _wn = {e["id"]: e.get("web_name", str(e["id"])) for e in data["bootstrap"].get("elements", [])}
    st.info(ui_html.pending_transfers_text([f"{_wn.get(o, o)} \u2192 {_wn.get(i, i)}" for o, i in _pend["pending"]],
                                           int(data["current_gw"]) + 1, int(_pend["free_transfers"]), int(_pend["hit"])))
# If model v2 failed on the last precompute run, the old model's numbers are in the files.
ON_BACKUP_MODEL = isinstance(snapshot_meta, dict) and snapshot_meta.get("model_v2_status", "ok") not in ("", "ok")
if ON_BACKUP_MODEL:
    st.info("Today's projections use the backup model.")
if data_warnings:
    with st.expander("Data Pipeline Warnings", expanded=False):
        for _warn in data_warnings[:8]:
            st.warning(str(_warn))

# Unpack
bootstrap    = data["bootstrap"]
fixtures_df  = data["fixtures_df"]
current_gw   = data["current_gw"]
NEXT_GW = int(current_gw) + 1   # start_badge_html shows the chance of starting this GW
team_data    = data.get("team_data", {})
transfer_info= data["transfer_info"]
enriched_df  = data["enriched_df"].copy()
my_team      = data["my_team"]
others       = data["others"]
xi_result    = data["xi_result"]
chip_info    = data["chip_info"]

# FPL's short names (web_name) everywhere (QA B10); names two players share get the club's
# short code.
_short_name = {e["id"]: e.get("web_name") or "" for e in bootstrap.get("elements", [])}
_team_short = {t["id"]: t.get("short_name", "") for t in bootstrap.get("teams", [])}
_elem_team = {e["id"]: e.get("team") for e in bootstrap.get("elements", [])}
_web = pd.Series({pid: nm for pid, nm in _short_name.items() if nm})
_dupes = set(_web[_web.duplicated(keep=False)])
_display_names = {pid: (f"{nm} ({_team_short.get(_elem_team.get(pid), '')})" if nm in _dupes else nm)
                  for pid, nm in _web.items()}


def _with_short_names(df):
    if not isinstance(df, pd.DataFrame) or "player_id" not in df.columns or "player_name" not in df.columns:
        return df
    out = df.copy()
    out["player_name"] = out["player_id"].map(_display_names).fillna(out["player_name"])
    return out


enriched_df = _with_short_names(enriched_df)
my_team = _with_short_names(my_team)
others = _with_short_names(others)
# One value measure for every page: points over the plan's 6 GWs per £m, likely starters only (transfer_maths).
enriched_df = tm.add_value_columns(enriched_df)
my_team = tm.add_value_columns(my_team)
others = tm.add_value_columns(others)
# the weeks every multi-week figure covers: the plan's (tm.HORIZON_GWS), or as many as the data has (the backup model has
# 5: audit A14-07 and F03, its "6-GW pts" summed 5 and "over 6 GWs" stood beside "over 5 GWs")
PLAN_GWS = len(tm.point_columns(enriched_df))
HORIZON_PTS = f"{PLAN_GWS}-GW pts"
# Players' tables: points and points per £M to one decimal, as on the rest of the app (audit A4-04, A10-02)
ONE_DECIMAL_POINTS = {c: st.column_config.NumberColumn(format="%.1f") for c in ("xPts", HORIZON_PTS, "pts/£M")}
# the data job's fixture run (avg difficulty, Run, blanks, doubles) covers its own window, FIXTURE_LOOKAHEAD weeks
FIXTURE_WINDOW_NOTE = (f"Avg difficulty, Run, blanks and doubles cover the next {FIXTURE_LOOKAHEAD} GWs (the data's "
                       f"fixture window); points and value cover the plan's {PLAN_GWS}.")
VALUE_HELP = (f"Value = projected points over the next {PLAN_GWS} GWs per £m. Value lists leave out players "
              f"under a {tm.VALUE_MIN_START:.0%} average chance of starting and players you own.")
if isinstance(xi_result, dict):
    xi_result = {k: (_with_short_names(v) if isinstance(v, pd.DataFrame)
                     else _with_short_names(v.to_frame().T).iloc[0] if isinstance(v, pd.Series) and "player_id" in v.index
                     else v)
                 for k, v in xi_result.items()}

if not SHOW_PRICE_PREDICTIONS:
    enriched_df = enriched_df.drop(columns=["predicted_price_change"], errors="ignore")
    my_team = my_team.drop(columns=["predicted_price_change"], errors="ignore")
    others = others.drop(columns=["predicted_price_change"], errors="ignore")
    if isinstance(xi_result, dict):
        xi_result = {k: (v.drop(columns=["predicted_price_change"], errors="ignore") if isinstance(v, pd.DataFrame) else v)
                     for k, v in xi_result.items()}

schema_issues = verify_runtime_schema(my_team, others, fixtures_df)
if schema_issues:
    st.error("Runtime data schema issue detected. Please refresh data or check backend phase outputs.")
    for msg in schema_issues:
        caption(msg)
    _stop()

bank_balance = bank_override if bank_override > 0 else transfer_info["bank_balance"]
# Money available = what the squad sells for (FPL selling prices) + bank: the budget for a
# Wildcard or Free Hit, and the ceiling for any set of transfers.
squad_selling_value = float(
    (my_team["sell_price"] if "sell_price" in my_team.columns else my_team["price"]).astype(float).sum()
)
money_available = squad_selling_value + float(bank_balance)
MONEY_AVAILABLE_HELP = (
    "What you could spend on a Wildcard or Free Hit, and the ceiling for any set of transfers: "
    "the FPL selling prices of your 15 players plus the bank. A player sells for what you paid "
    "plus half of any rise (rounded down to 0.1M), or today's price if it fell, so Money "
    "available is usually below Team Value, which counts everyone at today's price. "
    "Home's Money card lists each player's selling price (Show each player)."
)
MONEY_AVAILABLE_MD = (   # Settings shows it under the bank override
    f"**Money available £{money_available:.1f}M** "
    f"<span title='{_safe_text(MONEY_AVAILABLE_HELP)}' style='cursor:help;'>&#9432;</span>  \n"
    f"<span class='fl-small'>squad sells for £{squad_selling_value:.1f}M + bank £{float(bank_balance):.1f}M"
    + ("" if transfer_info.get("selling_exact") else " · selling prices approximate")
    + "</span>"
)
free_transfers = int(st.session_state.get("cfg_free_transfers", 1))
ft_short = f"{free_transfers} FT"
ft_long = f"{free_transfers} Free Transfer{'s' if free_transfers != 1 else ''}"
available_chips = chip_info.get("available_chips", [])
triple_captain = "Triple Captain" in available_chips
bench_boost    = "Bench Boost" in available_chips
chip_plan = cached_chip_plan(
    my_team, enriched_df, json.dumps(chip_info, default=str), int(current_gw), float(bank_balance)
)
# On the backup model (v2 failed) the plan is shown on My Squad but not acted on: its noisier
# numbers inflate chip gains (Free Hit most), and a chip can't be undone. No PLAY call, no 3x captain,
# transfer advice without chip weeks or hits (planner.plan_team), until the next update brings v2 back.
if chip_plan and ON_BACKUP_MODEL:
    chip_plan = {**chip_plan, "this_gw": None, "backup": True}


def header_projection() -> float | None:
    """Your XI as it stands (your squad with the moves already made), next GW: best lineup, captain twice. The very
    figure Use Chips writes "your XI" for next GW (chip_planner.xi_projection, with that GW's Free Hit XI when the
    chip plan has one; planner.free_hit_squad_at); None without a squad."""
    if my_team is None or my_team.empty:
        return None
    fh = ((chip_plan or {}).get("free_hit") or {}).get(NEXT_GW)
    fh_best = float(fh.points) if fh is not None and not fh.squad.empty else None
    return chip_planner.xi_projection(my_team, NEXT_GW, NEXT_GW, fh_best)


HEADER_SLOT.markdown(team_header(team_id_input, header_projection()), unsafe_allow_html=True)   # now with it
# The week-by-week plan (transfers, rolls, hits, chips) takes 5-10 s the first time: Home, the Transfer
# Planner and Use Chips make it, once per team and data version, and all three show the same stored plan
# (the AI Analyst reads it when it has been made). A placeholder shows while it works; no quicker answer
# comes first. Chips play only in chip_planner's weeks; no chip and no hit on the backup model.
PLAN_PAGES = ("Home", "Transfer Planner", "Use Chips")


def free_hit_squad(fh_gw: int, plan) -> tuple:
    """The Free Hit squad for fh_gw as Use Chips shows it, for that page and the AI Analyst alike: (the pick, its
    summary (chip_planner.free_hit_summary), its 15 rows (chip_planner.free_hit_rows)); the summary and rows are
    None when no squad of 15 fits the money. plan: the week-by-week plan's chosen plan (planner.best_plan)."""
    nxt = int(current_gw) + 1
    fh = (((chip_plan or {}).get("free_hit") or {}).get(int(fh_gw))
          or cached_free_hit(my_team, others, int(fh_gw), nxt, float(bank_balance)))
    if fh.squad.empty:
        return fh, None, None
    # the squad going into that GW (a Free Hit replaces that week's transfers): next GW, your squad as it stands, so
    # "your XI" is the header's projection
    own_sq, _ = planner.free_hit_squad_at(plan, int(fh_gw), my_team, others, float(bank_balance))
    # that GW's Free Hit figure as the chip plan has it (the same squad), so the totals and gain are the figure Home
    # and My Squad show; worked out here for a GW it lacks
    fhv = ((((chip_plan or {}).get("values") or {}).get("Free Hit") or {}).get(int(fh_gw))
           or chip_planner.gw_chip_values(own_sq, int(fh_gw), nxt, fh.points)["Free Hit"])
    own_ids = set(own_sq["player_id"])
    # FPL's flag is about the next GW only, so it shows for a Free Hit next GW
    return (fh, chip_planner.free_hit_summary(fh, fhv, own_ids),
            chip_planner.free_hit_rows(fh, own_ids, team_short_map, chance_map if int(fh_gw) == nxt else None,
                                       ownership_map))


def week_plan_and_chips(schedule: dict | None, compute: bool) -> tuple[dict | None, dict | None]:
    """(the week-by-week plan, chip_planner's schedule as the plan plays it): planned here only if compute is set,
    else read from the store."""
    chip_info_json = json.dumps(chip_info, default=str)
    key = plan_key(my_team, others, float(bank_balance), int(free_transfers), chip_info_json,
                   [(r["chip"], r["gw"]) for r in (schedule or {}).get("plan", [])], int(current_gw) + 1,
                   not ON_BACKUP_MODEL)
    store = _plan_store()
    if key not in store and compute:
        wait = PLAN_WAIT       # the placeholder while the plan is made (Home's went up before the data)
        if wait is None:
            wait = st.empty()
            wait.markdown(ui_html.plan_wait_html(planner.HORIZON), unsafe_allow_html=True)
        store[key] = make_week_plan(my_team, others, float(bank_balance), int(free_transfers), chip_info_json,
                                    int(current_gw) + 1, not ON_BACKUP_MODEL, schedule)
        if wait is PLAN_WAIT:
            _clear_wait()
        else:
            wait.empty()
        while len(store) > PLAN_STORE_SIZE:
            store.popitem(last=False)
    result = store.get(key)
    if ON_BACKUP_MODEL or result is None:
        after = schedule if ON_BACKUP_MODEL else planner.chip_plan_after(schedule, result)
    else:
        # the chip figures restated on the plan's squad (~0.5 s): once per plan, not on every rerun
        chips_key = key + ":chips"
        if chips_key not in store:
            store[chips_key] = planner.chip_plan_after(schedule, result, my_team, others, float(bank_balance))
            while len(store) > PLAN_STORE_SIZE:
                store.popitem(last=False)
        after = store[chips_key]
    return result, after


week_plan = None
if page in PLAN_PAGES:
    week_plan, chip_plan = week_plan_and_chips(chip_plan, compute=True)
if PLAN_WAIT is not None:      # the plan is ready (made or stored): Home's cards replace the placeholder
    _clear_wait()
    st.session_state.setdefault("_planned_teams", set()).add(team_id_input)
PLAYER_NAMES = dict(zip(pd.concat([my_team, others])["player_id"], pd.concat([my_team, others])["player_name"]))
# Triple Captain counts only in the week the chip plan plays it (owning the chip isn't enough), as the
# 6-GW plan plays it (every page that shows a captain has the plan)
tc_this_week = bool(chip_plan and (chip_plan.get("this_gw") or {}).get("chip") == "Triple Captain")
CAP_MULT = 3 if tc_this_week else 2
CAP_OWNERSHIP_HELP = ("Safe and differential picks use FPL's ownership (selected by %), only a stand-in for "
                      "effective ownership: it doesn't know who your rivals own or captain.")
CAP_EV_HELP = f"{ui_html.CAPTAIN_SCORE_HELP} {CAP_OWNERSHIP_HELP}"


def captain_picks_line(xi_result: dict | None) -> str:
    """'Safe Haaland (78% owned) · Differential Groß (4% owned, 5.1 xPts)' from tm.captain_picks."""
    xi = (xi_result or {}).get("starting_xi")
    if xi is None or xi.empty:
        return ""
    picks = tm.captain_picks(xi)
    own = lambda r: _pct(float(r.get("selected_pct", 0) or 0), 0)
    parts = [f"Safe {r['player_name']} ({own(r)} owned)" for r in [picks["safe"]] if r is not None]
    d = picks["differential"]
    parts.append(f"Differential {d['player_name']} ({own(d)} owned, {_xpts(d):.1f} xPts)" if d is not None
                 else f"No differential (under {tm.DIFFERENTIAL_OWNERSHIP:.0f}% owned) within "
                      f"{tm.DIFFERENTIAL_MIN_SHARE:.0%} of the best captain's points")
    return ui_html.nowrap_units(" \u00b7 ".join(parts))


def playing_xi(week_plan: dict | None) -> tuple[dict | None, str]:
    """(the XI pick of the squad that plays next GW, its name) when the called plan plays the Free Hit or the
    Wildcard next GW: the Free Hit list Chips shows (free_hit_squad: its captain and vice, tm.set_xi), or the plan's
    Wildcard squad (planner.plan_squad_at, tm.pick_xi: the plan's own captain rule). (None, '') otherwise: your
    squad plays. Home's captain card and the AI Analyst."""
    plan = planner.best_plan(week_plan) if week_plan else None
    fh = free_hit_squad(plan.first.gw, plan)[0] if plan is not None and plan.first.chip == "Free Hit" else None
    return planner.playing_xi(plan, my_team, others, float(bank_balance), fh)


def analyst_free_hit(week_plan: dict | None, chip_plan: dict | None) -> tuple[dict | None, object]:
    """The Free Hit list for the AI Analyst in whichever week the plan plays the Free Hit (audit A7-04: only next GW's
    was sent): ({"gw", "summary", "rows"}, the list Chips shows (free_hit_squad), and its pick); (None, None) without a
    planned Free Hit."""
    gw = next((int(r["gw"]) for r in (chip_plan or {}).get("plan", [])
               if r.get("chip") == "Free Hit" and r.get("gw")), None)
    if not week_plan or gw is None:
        return None, None
    pick, summary, rows = free_hit_squad(gw, planner.best_plan(week_plan))
    return ({"gw": gw, "summary": summary, "rows": rows} if rows else None), pick


def captain_gap(xi_result: dict | None) -> tuple[str, str]:
    """('about 1.3 pts more than Gabriel as captain', what the figure is, for an ⓘ): the armband's expected gain
    on the XI pick's captain over the next best among the XI's players with a fixture (tm.captain_gain, this
    week's multiplier); ('', '') without a next best. Home, My Squad and the AI Analyst."""
    xi = (xi_result or {}).get("starting_xi")
    if xi is None or xi.empty:
        return "", ""
    blank = (xi["is_blank_next_gw"].fillna(False).astype(bool) if "is_blank_next_gw" in xi.columns
             else pd.Series(False, index=xi.index))
    playing = xi[~blank]
    return captain_gain_text(tm.captain_gain(playing, pick_points_col(playing), CAP_MULT), CAP_MULT)


def player_row(pid) -> pd.Series | None:
    """A player's row (yours, else the pool's), or None when he isn't in today's data."""
    for df in (my_team, others):
        hit = df[df["player_id"] == pid]
        if not hit.empty:
            return hit.iloc[0]
    return None


def week_points(row, gw: int) -> float:
    """A player's projected points for GW gw: his xPts for the next GW, the data job's proj_gw{gw} after it (0 when
    missing). Home's player details and the player page both show these."""
    if int(gw) == NEXT_GW:
        return _xpts(row)
    try:
        return float(row.get(f"proj_gw{int(gw)}") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def start_text_of(pid) -> str:
    """'Starts 85%' for a player (ui_html.start_text), 'Starts —' when unknown."""
    row = player_row(pid)
    return ui_html.start_text(start_chance(row) if row is not None else None)


def transfer_card(call: str, reasons: list[str]) -> tuple[str, str, str]:
    """(the move line, the margin line, the moves' Out -> In HTML) of the transfer card: Home's and Transfers' one
    call, from the stored week-by-week plan (without one, transfer_decision's line saying so). No moves drawn for a
    roll, a Free Hit or a Wildcard: their line says what to do."""
    move, margin = "", ""
    if week_plan and reasons:
        move = planner.first_week_line(week_plan, PLAYER_NAMES)
        if call != "FREE HIT WEEK":         # else the reason is the move line itself (transfer_decision)
            margin = reasons[0]             # the call's margin over the alternative (or the totals)
    elif reasons:
        move = str(reasons[0])
    first = planner.best_plan(week_plan).first if week_plan else None
    html = ""
    if first is not None and first.chip not in tm.CHIP_WEEKS and move:
        html = "".join(ui_html.move_row_html(picture_of(o), PLAYER_NAMES.get(o, str(o)), start_text_of(o),
                                             picture_of(i), PLAYER_NAMES.get(i, str(i)), start_text_of(i))
                       for o, i in first.moves)
        if first.hit:
            html += f"<span class='fl-pill fl-hit'>\u2212{int(first.hit)} hit</span>"
    return move, margin, html


FOCUS_REPLACEMENTS = 5     # Plan a transfer: the best replacements shown (tm.replacements_for)
OTHER_MOVES = 8            # Transfers' "other moves": single moves listed
OTHER_PAIRS = 5            # and two-move options


def _fixtures_records() -> list[dict]:
    """FPL's fixtures as a list of dicts (team_view's input), made once a run."""
    if "_fx" not in _RUN:
        _RUN["_fx"] = fixtures_df.to_dict("records") if isinstance(fixtures_df, pd.DataFrame) else []
    return _RUN["_fx"]


_RUN: dict = {}     # values worked out once a script run


@st.cache_data(ttl=300, show_spinner=False)
def cached_singles(my_team_df: pd.DataFrame, others_df: pd.DataFrame, bank: float, extra: float) -> pd.DataFrame:
    """tm.single_moves over the horizon with extra money beside the bank (what a week's other moves free), so a
    planned move a sale pays for is there to compare with (Transfers' close calls)."""
    return tm.single_moves(my_team_df, others_df, bank, extra_budget=extra)


try:
    squad_violations = validate_squad(my_team)
except Exception:                                   # said, not hidden (audit A14-08)
    logging.getLogger(__name__).exception("Squad check failed")
    squad_violations = ["the squad check couldn't run"]

# Player news map
players_raw = bootstrap["elements"]
news_map = {p["id"]: p.get("news", "") for p in players_raw}
chance_map = {p["id"]: p.get("chance_of_playing_next_round") for p in players_raw}
NEWS_NOW = datetime.now(timezone.utc)
# the data job's news facts (display only), as every page shows them: dated items from the last 7 days, less those a
# match the player has played since has made outdated (news.current)
NEWS = news.current(load_news(), NEWS_NOW, fixtures_df, players_raw)
TOP1K = load_top1k(bootstrap, NEWS_NOW)                       # the top 1,000's picks this gameweek (display only)
ownership_map = {p["id"]: float(p.get("selected_by_percent", 0)) for p in players_raw}

teams_df = pd.DataFrame(bootstrap["teams"])
team_name_map = teams_df.set_index("id")["name"].to_dict()
team_short_map = teams_df.set_index("id")["short_name"].to_dict()
# Pictures: a player's photo from FPL's image server where the data job found it loads (photos.py,
# data/photos.json), else his club's shirt (shirts.py); a club's logo beside its name where it loads. Nothing
# unchecked is shown, so no image can show broken (Streamlit strips an image's fallbacks: layout check T1).
CLUB_CODE = {int(t["id"]): t.get("code") for t in bootstrap.get("teams", [])}
PLAYER_CLUB = {int(e["id"]): CLUB_CODE.get(e.get("team")) for e in bootstrap.get("elements", [])}
PLAYER_CODE = {int(e["id"]): e.get("code") for e in bootstrap.get("elements", [])}
SHIRT_PX = 32              # a picture beside a name (Home's pitch draws its shirts at the same size)


@st.cache_data(show_spinner=False)
def _photo_status(path: str, mtime: float) -> tuple[frozenset, frozenset]:
    """photos.load_status, read again when the data job writes the file."""
    return photos.load_status(Path(path))


PHOTO_OK, LOGO_OK = _photo_status(str(PHOTOS_PATH), PHOTOS_PATH.stat().st_mtime if PHOTOS_PATH.exists() else 0.0)
LOGO_URL = {tid: photos.badge_url(code) for tid, code in CLUB_CODE.items() if code is not None and int(code) in LOGO_OK}
LOGO_BY_CLUB = {**{team_name_map.get(tid): url for tid, url in LOGO_URL.items()},   # by FPL's name and its
                **{team_short_map.get(tid): url for tid, url in LOGO_URL.items()}}  # short name (rows use either)


def picture_of(pid, size: int = SHIRT_PX) -> str:
    """The player's photo where it loads, else his club's shirt (the neutral one when his club is unknown)."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return shirts.shirt_svg(None, size)
    code = PLAYER_CODE.get(pid)
    if code is not None and int(code) in PHOTO_OK:
        return ui_html.photo_html(photos.photo_url(code), size)
    return shirts.shirt_svg(PLAYER_CLUB.get(pid), size)


def picture_column(pids: pd.Series, team_ids: pd.Series) -> pd.Series:
    """Each row's picture for a table's ImageColumn: the photo's URL where it loads, else the club shirt (a data:
    URL). pids and team_ids are aligned with the table's rows."""
    shirt = {tid: shirts.shirt_data_uri(code) for tid, code in CLUB_CODE.items()}

    def one(pid, tid):
        code = PLAYER_CODE.get(int(pid)) if pd.notna(pid) else None
        if code is not None and int(code) in PHOTO_OK:
            return photos.photo_url(code)
        return shirt.get(int(tid)) if pd.notna(tid) and int(tid) in shirt else shirts.shirt_data_uri(None)
    return pd.Series([one(p, t) for p, t in zip(pids, team_ids)], index=pids.index)


def logo_column(team_ids: pd.Series) -> pd.Series:
    """Each row's club logo URL where it loads, else "" (an empty cell, never a broken image: Streamlit's image
    column prints "None" for a missing value, None or NaN alike, and nothing for an empty string)."""
    return team_ids.map(lambda t: LOGO_URL.get(int(t), "") if pd.notna(t) else "")


PHOTO_COL, LOGO_COL = "Photo", "Logo"      # a table's picture columns (left out of the phone's rows)


def with_pictures(df: pd.DataFrame, pids: pd.Series) -> pd.DataFrame:
    """The table with each player's picture in place of its team_id column and his club's logo just before the
    club's name (team_name). pids: the rows' player IDs."""
    out = df.copy()
    out.insert(out.columns.get_loc("team_name"), LOGO_COL, logo_column(out["team_id"]))
    out["team_id"] = picture_column(pids, out["team_id"])
    return out.rename(columns={"team_id": PHOTO_COL})


PHOTO_COL_PX, LOGO_COL_PX = 48, 36         # narrow: Fixtures' targets table must still fit a 768 px tablet unscrolled
PICTURE_CONFIG = {PHOTO_COL: st.column_config.ImageColumn(" ", width=PHOTO_COL_PX),
                  LOGO_COL: st.column_config.ImageColumn("  ", width=LOGO_COL_PX)}
CHART_PX = 320       # a chart's height: the plot, its axes and the legend above it, on a phone too
CHART_TICKS = 8      # at most this many GW labels on an axis (a phone fits 8)
CHART_X_PAD = 0.5    # a GW axis runs half a GW past its first and last GW (a bar's half width), so no tick falls
                     # outside them (Plotly's own padding put a "GW0" on a phone)



if page == "Home":
    # Home (step C): this week's calls and my team. The title "Gameweek N" and the deadline sit above (the
    # header). The transfer card (wide) with the captain and chip cards beside it, the pitch with Worth a look
    # and Money beside it, then More about my team: My Squad's other sections, moved.
    _team_short_name = {int(t["id"]): t.get("short_name", "") for t in bootstrap.get("teams", [])}

    # Transfer decision: the same card as Transfers' (transfer_card)
    transfer_move, transfer_compare, _moves_html = "", "", ""
    try:
        transfer_call, transfer_reasons = transfer_decision(free_transfers, chip_plan, week_plan, PLAYER_NAMES)
        transfer_move, transfer_compare, _moves_html = transfer_card(transfer_call, transfer_reasons)
    except Exception:     # said on the card, not shown as a call (audit A14-01: it read "HOLD · No strong move")
        logging.getLogger(__name__).exception("Home transfer card failed")
        transfer_call, transfer_reasons = ui_html.NO_CALL, []
        transfer_move = ui_html.TRANSFER_CALL_FAILED


    # Captain decision: the XI pick's captain (tm.pick_xi), as on My Squad. One line of why, his lead over the next
    # best; the armband's sum, the vice-captain, any start warning and the safe and differential picks sit behind
    # its ⓘ (a start warning is also in Worth a look). In a Free Hit or Wildcard week the squad that plays picks it.
    _cap_xi, _cap_squad = playing_xi(week_plan)
    _cap_xi = _cap_xi or xi_result
    top_cap_home = _cap_xi.get("captain") if _cap_xi else None   # tm.pick_xi: top Cap EV in the XI
    # Why this captain (display only): the XI's top options on the captain score, with the data job's numbers
    _xi_home = _cap_xi.get("starting_xi") if _cap_xi else None
    _cap_options = (captain_view.captain_options(_xi_home, pick_points_col(_xi_home))
                    if _xi_home is not None and not _xi_home.empty else [])
    _why_cap = {r["pid"]: r for r in captain_view.why_rows(
        _fixture_details(str(FIXTURE_DETAILS_PATH),
                         FIXTURE_DETAILS_PATH.stat().st_mtime if FIXTURE_DETAILS_PATH.exists() else 0.0),
        _cap_options, NEXT_GW, team_short_map)}
    _vice = _cap_xi.get("vice_captain") if _cap_xi else None
    if top_cap_home is not None and not bool(top_cap_home.get("is_blank_next_gw", False) or False):
        captain_pick = str(top_cap_home["player_name"])
        _armband = (f"{CAP_MULT} \u00d7 {_xpts(top_cap_home):.2f} xPts = {_xpts(top_cap_home) * CAP_MULT:.1f} pts"
                    + (" (Triple Captain)" if tc_this_week else ""))
        _gain_txt, _gain_help = captain_gap(_cap_xi)
        captain_line = _gain_txt or _armband
        captain_help = " ".join(p for p in (
            _gain_help, f"{_armband}.", f"Vice-captain: {_vice['player_name']}." if _vice is not None else "",
            *(f"\u26a0 {w}." for w in _cap_xi.get("start_warnings", [])),
            f"{captain_picks_line(_cap_xi)}." if captain_picks_line(_cap_xi) else "", CAP_OWNERSHIP_HELP) if p)
    else:
        captain_pick = "No clear captain"
        captain_line, captain_help = "No captain with a fixture", ""
    # 'Free Hit squad: captain Haaland · vice Saka': why he may not be on your pitch
    captain_squad_line = (f"{_cap_squad}: captain {_display_name(captain_pick)}"
                          + (f" \u00b7 vice {_display_name(str(_vice['player_name']))}" if _vice is not None else "")
                          if _cap_squad and top_cap_home is not None else "")

    # ── Chip card logic: pick the most relevant available chip ───────────────
    # Priority: Bench Boost > Triple Captain > Free Hit > Wildcard
    # For each: decide USE vs HOLD based on context, give a one-line reason
    _chip_label  = "Chip"
    _chip_action = "No chips left"
    _chip_sub    = "All chips used this half"
    _chip_color  = "#A9B6CF"  # muted

    if chip_plan and chip_plan.get("backup"):
        _chip_label  = f"Chips (expire after GW{chip_plan['expires_gw']})"
        _chip_action = "CHECK AFTER UPDATE"
        _chip_sub    = ui_html.BACKUP_CHIPS_TEXT
        _chip_color  = "#FFB98A"
    elif chip_plan and chip_plan.get("plan"):
        # Plan FH / BB / TC across the GWs left before they expire (one per GW).
        _cp_now  = chip_plan.get("this_gw")
        _cp_next = next((r for r in chip_plan["plan"] if r["gw"]), None)
        _cp_exp  = f"expire after GW{chip_plan['expires_gw']}"
        _chip_label = f"Chips ({_cp_exp})"
        if _cp_now:     # Home always has the week-by-week plan here (PLAN_PAGES): it plays the chip planner's week
            _chip_action = f"PLAY {CHIP_SHORT.get(_cp_now['chip'], _cp_now['chip'])}"
            # the call and its figure; why and the plan list (on Chips) only where a phone's first screen isn't the limit
            _lead, _why = chip_lead_figure(_cp_now, chip_plan)
            _chip_sub    = ui_html.CardLine(_lead, f"{_why} \u00b7 plan {chip_plan_summary(chip_plan, lead=_cp_now['chip'])}")
            _chip_color  = "#FFD45C"
        elif _cp_next:
            _chip_action = f"{CHIP_SHORT.get(_cp_next['chip'], _cp_next['chip'])} GW{_cp_next['gw']}"
            _lead, _why = chip_lead_figure(_cp_next, chip_plan, then=True)
            _chip_sub    = ui_html.CardLine(f"No chip this GW \u00b7 {_lead}",
                                            f"{_why} \u00b7 plan {chip_plan_summary(chip_plan, lead=_cp_next['chip'])}")
            _chip_color  = "#FFB98A"
        else:
            _cp_let = [r for r in chip_plan["plan"] if r.get("let_expire")]     # planner.chip_plan_after
            _chip_action = (f"LET {'/'.join(CHIP_SHORT.get(r['chip'], r['chip']) for r in _cp_let)} EXPIRE"
                            if _cp_let else "HOLD CHIPS")
            _chip_sub    = chip_plan_summary(chip_plan) or _cp_exp
            _chip_color  = "#FFB98A"

    elif bench_boost:
        # BB: worth using if bench has strong xPts and no blanks
        _bench_ev_home = (
            float(xi_result["bench"].apply(lambda r: _xpts(r), axis=1).sum())
            if xi_result and not xi_result["bench"].empty else 0.0
        )
        _bb_blanks_home = int(
            (xi_result["bench"].get("is_blank_next_gw", False).fillna(False).astype(bool).sum())
            if xi_result and not xi_result["bench"].empty
            and "is_blank_next_gw" in xi_result["bench"].columns
            else 0
        )
        if _bench_ev_home >= 10.0 and _bb_blanks_home == 0:
            _chip_action = "ACTIVATE BB"
            _chip_sub    = f"Bench xPts {_bench_ev_home:.1f} · No blanks"
            _chip_color  = "#FFD45C"
        else:
            _chip_action = "HOLD BB"
            _chip_sub    = (
                f"Bench xPts {_bench_ev_home:.1f} · {_bb_blanks_home} blank(s)"
                if _bb_blanks_home > 0
                else f"Bench xPts {_bench_ev_home:.1f} · save for better week"
            )
            _chip_color  = "#FFB98A"
        _chip_label = "Bench Boost"

    elif triple_captain:
        # TC: use when top captain has DGW or very high EV
        _tc_has_dgw = False
        _tc_cap_ev  = 0.0
        if top_cap_home is not None:
            _tc_row = top_cap_home
            _tc_has_dgw = dgw_next(_tc_row)
            _tc_cap_ev  = float(_tc_row.get("captain_ev", float(_xpts(_tc_row)) * 2.0))
        if _tc_has_dgw or _tc_cap_ev >= 14.0:
            _chip_action = "USE TC"
            _chip_sub    = f"{_display_name(captain_pick)} · {'DGW' if _tc_has_dgw else f'EV {_tc_cap_ev:.1f}'}"
            _chip_color  = "#FFD45C"
        else:
            _chip_action = "HOLD TC"
            _chip_sub    = f"EV {_tc_cap_ev:.1f} · wait for DGW"
            _chip_color  = "#FFB98A"
        _chip_label = "Triple Captain"

    elif any("Free Hit" in ac for ac in available_chips):
        # FH: flag an upcoming blank gameweek
        _fh_gw = chip_info.get("free_hit_recommendation")
        if _fh_gw:
            _chip_action = f"PLAN FH GW{_fh_gw}"
            _chip_sub    = "Blank gameweek coming"
            _chip_color  = "#FFD45C"
        else:
            _chip_action = "HOLD FH"
            _chip_sub    = "No blank gameweek yet"
            _chip_color  = "#FFB98A"
        _chip_label = "Free Hit"

    elif any("Wildcard" in ac for ac in available_chips):
        # WC on its own: the week-by-week plan's call (a planned Wildcard week shows above, in the plan)
        _wc_exp = planner.team_chips(chip_info).get("Wildcard", 38)
        _wc_call, _wc_why = planner.wildcard_call(week_plan, _wc_exp)
        if _wc_call in ("Hold", "Let it expire"):
            _chip_action = "HOLD WC" if _wc_call == "Hold" else "LET WC EXPIRE"
            _chip_sub, _chip_color = _wc_why, "#A9B6CF"
        else:
            _chip_action = _wc_call.replace("Play GW", "WC GW")
            # an expiring Wildcard's reason is its plan figure (planner.wildcard_call); else its points over keeping it
            _chip_sub    = (_wc_why if ((week_plan or {}).get("chip_gain") or {}).get("Wildcard") else
                            f"{ui_html.signed(planner.wildcard_gain(week_plan), 1)} pts over keeping it · {_wc_why}")
            _chip_color  = "#FFD45C"
        _chip_label = f"Wildcard (expires after GW{_wc_exp})"

    _first = planner.best_plan(week_plan).first if week_plan else None

    qp_team = team_link_params()
    # Two columns (layout check H1): left the transfer card, then the pitch; right the captain and chip cards, Worth a
    # look and Money. In that order on the page, the pitch last, so Tab reaches the three calls before the pitch's 15
    # players (audit A11-05); floodlit.CSS places them in the columns. On a phone the three calls come first, then the
    # pitch and the rest.
    with st.container(key="fl_home_grid"):
        _lead, _right, _left = (st.container(key=k) for k in ("fl_home_lead", "fl_home_right", "fl_home_left"))
    with _lead:
        with st.container(key="fl_home_transfer"):
            st.markdown(ui_html.call_card_html(     # the same lines as Transfers' card (audit A4-01)
                "Transfer", transfer_call,
                transfer_view.call_card_lines(transfer_move, transfer_compare, transfer_reasons, PLAN_TOTALS_HELP),
                _moves_html), unsafe_allow_html=True)
            with st.container(horizontal=True, key="fl_home_links"):
                st.page_link(NAV_PAGES["transfers"], label="See the plan", icon=":material/arrow_forward:",
                             query_params=qp_team)
                if _first is not None and _first.chip == "Free Hit":
                    st.page_link(NAV_PAGES["chips"], label="Free Hit list", icon=":material/list:",
                                 query_params=qp_team)
    with _right:
        with st.container(key="fl_home_captain"):
            st.markdown(ui_html.call_card_html("Captain", _display_name(captain_pick), [
                captain_squad_line,
                (captain_line, captain_help),
                # '' without this gameweek's file; not on a phone, where the three calls fill the first screen (each
                # player's page has his top 1,000 figures)
                ui_html.CardLine(top1k.captain_line(TOP1K, _cap_options, PLAYER_NAMES), wide_only=True),
                news.captain_news(NEWS, top_cap_home["player_id"] if top_cap_home is not None else None,
                                  _vice["player_id"] if _vice is not None else None, players_raw, NEWS_NOW)]),
                        unsafe_allow_html=True)
            _why_open = bool(st.session_state.get("fl_why_cap")) and bool(_cap_options)
            if _why_open:
                st.markdown(ui_html.why_captain_html([_why_cap[p] for p in _cap_options], PLAYER_NAMES,
                                                     int(top_cap_home["player_id"]) if top_cap_home is not None else None),
                            unsafe_allow_html=True)
            if _cap_options:     # at the card's top right (floodlit.CSS): it adds no height to the closed card
                st.button("Hide" if _why_open else "Why?", key="fl_why_cap_btn", type="tertiary",
                          icon=":material/close:" if _why_open else ":material/help:",
                          help="Why this captain: the top options' fixtures, chances and form",
                          on_click=lambda: st.session_state.update(fl_why_cap=not st.session_state.get("fl_why_cap")))
        with st.container(key="fl_home_chip"):
            st.markdown(ui_html.call_card_html(_chip_label, _chip_action, [_chip_sub], value_color=_chip_color),
                        unsafe_allow_html=True)
            st.page_link(NAV_PAGES["chips"], label="Chips", icon=":material/arrow_forward:", query_params=qp_team)

    # ── My team: one row per line of the formation, then the bench in autosub order; a tap opens details ──
    _picked = st.session_state.get("fl_player")
    _cap_id = int(top_cap_home["player_id"]) if top_cap_home is not None else None
    _vice_id = int(_vice["player_id"]) if _vice is not None else None
    _fixtures_list = fixtures_df.to_dict("records") if isinstance(fixtures_df, pd.DataFrame) else []
    _detail_gws = list(range(NEXT_GW, NEXT_GW + team_view.FIXTURES_SHOWN))

    def _pick(pid: int) -> None:
        st.session_state["fl_player"] = None if st.session_state.get("fl_player") == pid else pid
        st.session_state["_show_details"] = st.session_state["fl_player"] is not None   # bring it into view once

    def _details_in_view() -> None:
        """On the tap that opens a player's details, scroll them into view (a row near the foot of a phone's screen
        opened them under the tab bar: layout check H3); the app's scroll box keeps the tab bar's room
        (floodlit.CSS: scroll-padding)."""
        if st.session_state.pop("_show_details", False):
            import streamlit.components.v1 as components
            components.html("<script>const d = window.parent.document.querySelector('.st-key-fl_details');"
                            "if (d) { d.scrollIntoView({block: 'nearest'}); }</script>", height=0)

    def _player_button(row) -> None:
        """A player on the pitch: a real button with his shirt (CSS above), short name, C or V, next
        opponent and projected points, and the start-chance warning in words under the likely-starter line."""
        pid = int(row["player_id"])
        nxt = team_view.next_fixtures(_fixtures_list, int(row.get("team_id") or 0), [NEXT_GW], _team_short_name)
        role = " (C)" if pid == _cap_id else " (V)" if pid == _vice_id else ""
        chance = start_chance(row)
        warn = (f"\n{ui_rotation_text} {round(chance * 100):.0f}%"
                if chance is not None and chance < tm.VALUE_MIN_START else "")
        new = tm.is_unprojected(row)        # new in FPL since the last data run: no points to show
        label = (f"**{PLAYER_NAMES.get(pid, row['player_name'])}{role}**\n{team_view.fixture_text(nxt[NEXT_GW])}"
                 + ("\nNo projection yet \u24d8" if new else f" \u00b7 {_xpts(row):.1f}{warn}"))
        st.button(label, key=f"fl_pl_{pid}", on_click=_pick, args=(pid,),
                  type="primary" if _picked == pid else "secondary", help=tm.UNPROJECTED_TEXT if new else None)

    def _details(pid: int) -> None:
        row = player_row(pid)
        if row is None:
            return
        fx = team_view.next_fixtures(_fixtures_list, int(row.get("team_id") or 0), _detail_gws, _team_short_name)
        fixtures = [(f"GW{g}", team_view.fixture_text(fx[g]),
                     " + ".join(team_view.fdr_text(f.difficulty) for f in fx[g]) or "\u2014") for g in _detail_gws]
        new = tm.is_unprojected(row)          # no projection yet: a dash, not 0.0
        points = [(f"GW{g}", "\u2013" if new else f"{week_points(row, g):.1f}") for g in _detail_gws]
        sell = row.get("sell_price") if pid in set(my_team["player_id"]) else None
        # Close sits at the panel's top right, beside the player tapped, so it is never under the phone's tab
        # bar (layout check H3); Plan a transfer under the details
        st.button("Close", key=f"fl_close_{pid}", on_click=_pick, args=(pid,), icon=":material/close:")
        st.markdown(ui_html.player_details_html(
            PLAYER_NAMES.get(pid, str(row["player_name"])), picture_of(pid, 44),
            str(row.get("team_name", "")), str(row.get("position", "")), float(row.get("price", 0) or 0),
            float(sell) if sell is not None else None, ui_html.start_text(start_chance(row)),
            ui_html.fpl_flag_text(chance_map.get(pid)), str(news_map.get(pid) or ""), fixtures, points,
            news.player_news(NEWS, pid, NEWS_NOW, chance_map.get(pid)),
            logo=LOGO_BY_CLUB.get(str(row.get("team_name", "")), ""),
            why=ui_html.why_captain_lines(_why_cap[pid]) if pid in _why_cap and _why_cap[pid]["fixtures"] else None,
            top1k=top1k.owned_line(TOP1K, pid)),
            unsafe_allow_html=True)
        if st.button("Plan a transfer", key=f"fl_plan_{pid}", type="primary", width="stretch"):
            st.session_state["transfer_focus_player"] = row["player_name"]
            st.session_state["_scroll_top"] = True     # Transfers opens at its top, the focus panel first
            go_to("transfers")
        with st.container(key=f"fl_page_{pid}"):    # his season, next 8 GWs and Why this number: a link, as the bars'
            st.page_link(NAV_PAGES["players"], label="Player page", icon=":material/person:", width="stretch",
                         query_params={**team_link_params(), **app_nav.player_page_params(pid)})

    with _left, st.container(key="fl_home_team"):
        st.markdown("<div class='fl-card-title'>My team</div>", unsafe_allow_html=True)
        if xi_result and not xi_result["starting_xi"].empty:
            # each player's shirt, in his club's colours, behind his button
            _squad_ids = pd.concat([xi_result["starting_xi"], xi_result["bench"]])["player_id"].astype(int)
            st.html("<style>" + "".join(
                f"[class*='st-key-fl_pitch_'] .st-key-fl_pl_{p} .stButton button {{ background: "
                f"url(\"{shirts.shirt_data_uri(PLAYER_CLUB.get(p))}\") center 6px / 32px 32px no-repeat, "
                f"{floodlit.CARD} !important; }}"
                for p in _squad_ids) + "</style>")
            for _pos, _line in team_view.pitch_lines(xi_result["starting_xi"]):
                with st.container(horizontal=True, key=f"fl_pitch_{_pos.lower()}"):
                    for _, _r in _line.iterrows():
                        _player_button(_r)
                if _picked in set(_line["player_id"].astype(int)):
                    with st.container(key="fl_details"):
                        _details(int(_picked))
                    _details_in_view()
            st.markdown("<div class='fl-card-title'>Bench: goalkeeper, then autosub order</div>", unsafe_allow_html=True)
            _b = xi_result["bench"]
            _bench = pd.concat([_b[_b["position"] == "Goalkeeper"], _b[_b["position"] != "Goalkeeper"]])
            with st.container(horizontal=True, key="fl_pitch_bench"):
                for _, _r in _bench.iterrows():
                    _player_button(_r)
            if _picked in set(_bench["player_id"].astype(int)):
                with st.container(key="fl_details"):
                    _details(int(_picked))
                _details_in_view()
    with _right, st.container(key="fl_home_side"):
        _start_map = {int(r["player_id"]): start_chance(r) for _, r in my_team.iterrows()}
        st.markdown(ui_html.worth_a_look_html(
            team_view.worth_a_look(my_team, _start_map, chance_map, tm.VALUE_MIN_START),
            news.ahead_of_fpl(NEWS, my_team["player_id"], players_raw, NEWS_NOW)), unsafe_allow_html=True)
        _value_now = (track_squad_value(transfer_info.get("value_history", [])) or {}).get("current_value")
        st.markdown(ui_html.money_card_html(bank_balance, _value_now, money_available, MONEY_AVAILABLE_HELP,
                                            free_transfers), unsafe_allow_html=True)
        _sd = transfer_info.get("selling_detail") or {}
        if _sd:     # moved from My Squad: each player's selling price
            with st.expander("Show each player", expanded=False):
                _names_sd = dict(zip(my_team["player_id"], my_team["player_name"]))
                _pos_sd = dict(zip(my_team["player_id"], my_team["position"]))
                _sd_df = pd.DataFrame([
                    {"Player": _names_sd.get(pid, str(pid)),
                     "Pos": tm.POS_SHORT.get(_pos_sd.get(pid), ""),
                     "Bought": v["purchase"], "Now": v["now"], "Sells for": v["sell"],
                     "Kept from rise": round(v["sell"] - v["purchase"], 1) if v["now"] > v["purchase"] else 0.0,
                     "Lost to rule": round(v["now"] - v["sell"], 1)}
                    for pid, v in _sd.items()
                ]).sort_values("Sells for", ascending=False)
                show_table(_sd_df, hide_index=True, width="stretch")
                caption(
                    f"Squad sells for £{squad_selling_value:.1f}M + bank £{float(bank_balance):.1f}M = "
                    f"£{money_available:.1f}M. FPL keeps half of any rise (rounded down to £0.1M); "
                    "a fall is taken in full. 'Bought' is your latest purchase price (Free Hit buys "
                    "ignored; start price for your original squad)."
                    + ("" if transfer_info.get("selling_exact") else " Some purchase prices are approximate.")
                )


    # ── More about my team: My Squad's other sections, moved. A switch, not an expander (they hold expanders),
    # off at first: its sections run only when it's on ───────────────────────────────────────────────────
    if st.toggle("More about my team: formations, captain chart, bench, injuries, full stats", key="fl_more_team"):
        # Check if current GW is actually finished before labelling it "Completed"
        _cur_event = next(
            (e for e in bootstrap.get("events", []) if int(e.get("id", 0)) == int(current_gw)),
            None,
        )
        _gw_finished = bool(_cur_event.get("finished", False)) if _cur_event else False
        _squad_header = (
            f"GW{current_gw} Completed → Optimized for GW{current_gw+1}"
            if _gw_finished
            else f"Optimized for GW{current_gw+1}"
        )
        render_section_header(_squad_header)
        if squad_violations:
            st.warning("Squad validation flags: " + " | ".join(str(v) for v in squad_violations[:4]))

        # The same total and range as Season Tracker: best XI, captain counted twice, autosubs, 80% range
        pred_total, lo, hi = cached_xi_total(my_team)
        ft_label = ft_long
        risk_players = (
            int(my_team["blank_gws"].gt(0).sum()) if "blank_gws" in my_team.columns else 0
        ) + int(
            (my_team["player_id"].map(chance_map).fillna(100) < 75).sum()
        )
        bench_cover = float(xi_result["bench"].apply(lambda r: _xpts(r), axis=1).sum()) if xi_result and not xi_result["bench"].empty else 0.0
        # ── Compact squad info strip ──────────────────────────────────────────────
        if xi_result:
            _formation_str  = str(xi_result.get("formation", "Best XI"))
            _risk_color     = "#FFB98A" if risk_players > 4 else "#FFB98A" if risk_players > 2 else "#FFD45C"
            _range_str      = f"{lo:.0f}–{hi:.0f}" if lo is not None else "N/A"
            _ft_chip        = ft_short
            st.markdown(
                "<div class='fpl-card' style='padding:0.55rem 0.9rem;margin-bottom:0.6rem;'>"
                "<div style='display:flex;flex-wrap:wrap;gap:0.5rem 1.2rem;align-items:center;'>"
                f"<span style='font-weight:800;font-size:16px;'>{_safe_text(_formation_str)}</span>"
                f"<span style='font-size:13px;color:#FFD45C;font-weight:700;' title='{_safe_text(autosub_help(xi_result, pred_total))}'>"
                f"{pred_total:.1f} xPts {AUTOSUB_LABEL} &#9432;</span>"
                f"<span style='font-size:13px;color:#A9B6CF;'>Likely {_safe_text(_range_str)}</span>"
                f"<span style='font-size:13px;color:{_risk_color};font-weight:700;'>"
                f"{risk_players} risk flag{'s' if risk_players != 1 else ''}</span>"
                f"<span style='font-size:13px;color:#A9B6CF;'>Bench {bench_cover:.1f} xPts</span>"
                f"<span style='font-size:13px;color:#A9B6CF;'>£{bank_balance:.1f}M bank · {_ft_chip}</span>"
                f"<span style='font-size:13px;color:#A9B6CF;' title='{_safe_text(MONEY_AVAILABLE_HELP)}'>"
                f"£{money_available:.1f}M money available &#9432;</span>"
                "</div></div>",
                unsafe_allow_html=True,
            )
        st.divider()

        if xi_result:
            xi   = xi_result["starting_xi"]
            cap  = xi_result["captain"]
            vc   = xi_result["vice_captain"]
            bench = xi_result["bench"]

            tab_xi, tab_captain = st.tabs(["Formations", "Captain and chips"])     # one line on a 360 px phone

            with tab_xi:
                # ── Interactive player inspector ──────────────────────────────────────
                st.markdown("<div style='margin-top:1.1rem;'>", unsafe_allow_html=True)
                xi_names = xi_result["starting_xi"]["player_name"].tolist()
                bench_names = xi_result["bench"]["player_name"].tolist() if not xi_result["bench"].empty else []
                all_squad_names = xi_names + bench_names

                inspect_col, _ = st.columns([2, 3])
                with inspect_col:
                    selected_player = st.selectbox(
                        "🔍 Pick a player to see details",
                        options=["Select a player..."] + all_squad_names,
                        key="squad_player_inspect",
                        label_visibility="visible",
                    )
                st.markdown("</div>", unsafe_allow_html=True)

                if selected_player and selected_player != "Select a player...":
                    player_rows = enriched_df[enriched_df["player_name"] == selected_player]
                    if not player_rows.empty:
                        pr = player_rows.iloc[0]
                        pid = int(pr["player_id"])
                        chance = chance_map.get(pid)
                        news = news_map.get(pid, "") or ""
                        ownership_pct = float(ownership_map.get(pid, 0))
                        pchg = float(pr.get("predicted_price_change", 0) or 0)
                        is_in_xi = selected_player in xi_names

                        # availability colour — use hex not var(--x) to avoid markdown parser issues
                        avail_color = (
                            "#FFB98A" if chance is not None and chance < 75
                            else "#FFB98A" if chance is not None and chance < 100
                            else "#FFD45C"
                        )
                        avail_text = (
                            f"⚠ {chance}% chance of playing"
                            if chance is not None and chance < 100
                            else "✓ Available"
                        )

                        col_status, col_fixtures, col_replace = st.columns([1.2, 1, 1.6])

                        # ── Status card ───────────────────────────────────────────────
                        with col_status:
                            role_tag = "Starting XI" if is_in_xi else "Bench"
                            # Use inline hex/token colours to avoid var(--x) breaking markdown
                            role_color_val = "#FFD45C" if is_in_xi else "#A9B6CF"
                            cap_tag = ""
                            if pid == int(cap["player_id"]):
                                cap_tag = "<span class='xi-role cap' style='margin-left:0.4rem;'>C</span>"
                            elif pid == int(vc["player_id"]):
                                cap_tag = "<span class='xi-role vc' style='margin-left:0.4rem;'>VC</span>"
                            news_display = _safe_text(
                                (news[:160] + "...") if len(news) > 160 else news
                            ) if news else "No injury news."
                            price_str = f"\u00a3{float(pr.get('price', 0)):.1f}M"
                            xpts_str = f"{_xpts(pr):.2f} xPts"
                            own_str = f"{_pct(ownership_pct)}\u00a0owned"
                            run_str = _safe_text(pr.get("fixture_run_label", "?"))
                            team_str = _safe_text(pr.get("team_name", ""))
                            pos_str = _safe_text(pr.get("position", ""))
                            player_str = _safe_text(selected_player)
                            pchg_str = _price_tag(pchg)
                            # Build as a single string — avoids markdown parser choking on CSS var(--x)
                            _status_html = (
                                "<div class='fpl-card' style='min-height:160px;'>"
                                "<div style='display:flex;align-items:center;gap:0.55rem;margin-bottom:0.5rem;'>"
                                f"{picture_of(pid, 44)}"
                                "<div>"
                                f"<div style='font-weight:800;font-size:16px;line-height:1.1;'>{player_str}{cap_tag}</div>"
                                "<div style='display:flex;align-items:center;gap:0.3rem;margin-top:0.2rem;'>"
                                f"<span style='font-size:13px;color:#A9B6CF;'>{team_str} · {pos_str}</span>"
                                "</div></div></div>"
                                f"<div style='font-size:13px;margin-bottom:0.3rem;'>"
                                f"<span style='color:{role_color_val};font-weight:700;'>{role_tag}</span>"
                                f" · {price_str} · <span style='color:#A9B6CF;'>{xpts_str}</span>{pchg_str}"
                                "</div>"
                                f"<div style='font-size:13px;color:{avail_color};font-weight:700;margin-bottom:0.25rem;'>{avail_text}</div>"
                                f"<div style='font-size:13px;color:#A9B6CF;line-height:1.4;'>{news_display}</div>"
                                f"<div style='font-size:13px;color:#A9B6CF;margin-top:0.35rem;'>{own_str} · Run: {run_str}</div>"
                                "</div>"
                            )
                            st.markdown(_status_html, unsafe_allow_html=True)

                        # ── Next fixtures card ────────────────────────────────────────
                        with col_fixtures:
                            gws_ahead = list(range(current_gw + 1, current_gw + 4))
                            fix_html = "<div class='fpl-card' style='min-height:160px;'><div class='kpi-label'>Next 3 Fixtures</div>"
                            for gw in gws_ahead:
                                opp = str(pr.get(f"gw{gw}_opponent", "?") or "?")
                                diff = pr.get(f"gw{gw}_difficulty", 3)
                                home = pr.get(f"gw{gw}_home", 0)
                                try:
                                    diff_f = float(diff)
                                except (TypeError, ValueError):
                                    logging.getLogger(__name__).debug("Difficulty not a number: %r", diff)
                                    diff_f = 3.0
                                # the app's 1-5 difficulty as the Fixtures grid shows it (ui_html.fdr_chip_html)
                                if opp.upper() in {"BLANK", "B", ""}:
                                    opp_display, diff_chip = "BLANK", "\u2014"
                                else:
                                    opp_display = opp
                                    diff_chip = ui_html.fdr_chip_html(diff_f, bool(home), floodlit.FDR_COLOURS)
                                fix_html += (
                                    f"<div style='display:flex; justify-content:space-between; align-items:center;"
                                    f"padding:0.3rem 0; border-bottom:1px solid var(--line);'>"
                                    f"<span style='font-family:var(--fl-font); font-size:13px; color:var(--muted);'>GW{gw}</span>"
                                    f"<span style='font-size:13px; font-weight:700;'>{_safe_text(opp_display)}</span>"
                                    f"<span style='font-family:var(--fl-font); font-size:13px; font-weight:700;'>"
                                    f"{diff_chip}</span>"
                                    f"</div>"
                                )
                            fix_html += "</div>"
                            st.markdown(fix_html, unsafe_allow_html=True)

                        # ── Best replacements card ────────────────────────────────────
                        with col_replace:
                            # The Transfer Planner's swaps for this player (transfer_maths): gain = your
                            # best XI's points next GW, re-picked after the swap; within bank, 3 per club.
                            _sq_opts = cached_transfer_options(my_team, others, float(bank_balance), int(free_transfers))
                            _sq_moves = tm.replacements_for(_sq_opts.get("singles"), pr["player_id"], n=4)
                            top_reps = others.set_index("player_id").loc[_sq_moves["in_id"]].reset_index()
                            top_reps["_gain"] = _sq_moves["gain_next"].to_numpy()
                            top_reps["_cost"] = _sq_moves["cost"].to_numpy()

                            rep_html = ("<div class='fpl-card' style='min-height:160px;'><div class='kpi-label'>Best Replacements</div>"
                                        "<div style='font-size:13px; color:var(--muted);'>gain = your best XI next GW</div>")
                            if top_reps.empty:
                                rep_html += "<div style='font-size:13px; color:var(--muted); margin-top:0.5rem;'>No affordable alternatives found.</div>"
                            else:
                                for _, rep in top_reps.iterrows():
                                    gain = float(rep["_gain"])
                                    cost_diff = float(rep["_cost"])
                                    gain_color = "var(--primary)" if gain > 0 else "var(--danger)"
                                    rep_html += (
                                        f"<div style='display:flex; justify-content:space-between; align-items:center;"
                                        f"padding:0.28rem 0; border-bottom:1px solid var(--line);'>"
                                        f"<div style='display:flex; align-items:center; gap:0.3rem; min-width:0;'>"
                                        f"{picture_of(rep['player_id'], 22)}"
                                        f"<span style='font-size:13px; font-weight:700; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; max-width:100px;'>"
                                        f"{_safe_text(rep['player_name'])}</span>"
                                        f"</div>"
                                        f"<div style='text-align:right; flex-shrink:0;'>"
                                        f"<span style='font-size:13px; color:{gain_color}; font-weight:700;'>{ui_html.signed(gain, 1)}pts</span>"
                                        f"<span style='font-size:13px; color:var(--muted); margin-left:0.3rem;'>{ui_html.money_delta(cost_diff)}</span>"
                                        f"</div>"
                                        f"</div>"
                                    )
                            rep_html += "</div>"
                            st.markdown(rep_html, unsafe_allow_html=True)

                            # Plan transfer button
                            if st.button(
                                f"Plan transfer for {selected_player} →",
                                key="squad_plan_transfer_btn",
                                width="stretch",
                                type="primary",
                            ):
                                st.session_state["transfer_focus_player"] = selected_player
                                go_to("transfers")

                alt_forms = cached_score_all_formations(my_team)
                if alt_forms:
                    with st.expander("Formation alternatives", expanded=False):
                        alt_df = pd.DataFrame(alt_forms)[["formation", "xpts"]].head(5).copy()
                        # one decimal, rounded once from the unrounded totals: the XI ⓘ shows the same figure
                        alt_df["delta_vs_best"] = (alt_df["xpts"] - float(alt_df["xpts"].max())).round(1) + 0.0
                        alt_df["xpts"] = alt_df["xpts"].round(1)
                        alt_df = alt_df.rename(columns={"formation": "Formation", "xpts": "xPts", "delta_vs_best": "vs Best"})
                        render_insight_table(
                            alt_df,
                            default_sort=("xPts", False),
                            row_density="compact",
                            column_config={
                                "xPts": st.column_config.NumberColumn(format="%.1f"),
                                "vs Best": st.column_config.NumberColumn(format="%+.1f"),
                            },
                        )


            with tab_captain:
                render_section_header("Captain & Chips")

                # ── Chip availability strip ───────────────────────────────────────
                _chips_list = [("Wildcard", "wildcard"), ("Free Hit", "freehit"),
                               ("Triple Captain", "3xc"), ("Bench Boost", "bboost")]
                _chips_used_map = chip_info.get("chips_used", {}) or {}
                _chip_cols = st.columns(4)
                for _ci, (_chip, _chip_key) in enumerate(_chips_list):
                    _avail = any(_chip in ac for ac in available_chips)
                    _avail_color = "#FFD45C" if _avail else "#FFB98A"
                    _used_gws = sorted(_chips_used_map.get(_chip_key, []) or [])
                    _used_txt = "Used" + (f" (GW{', GW'.join(str(g) for g in _used_gws)})" if _used_gws else "")
                    _chip_cols[_ci].markdown(
                        f"<div class='kpi-block'><div class='kpi-label'>{_chip}</div>"
                        f"<div style='font-size:22px;font-weight:800;color:{_avail_color};'>"
                        f"{'Available' if _avail else _used_txt}</div></div>",
                        unsafe_allow_html=True,
                    )

                # ── Chip plan across the GWs left in this half ────────────────────
                if chip_plan and chip_plan.get("plan"):
                    _hz = chip_plan["horizon"]
                    st.markdown(
                        f"**Chip plan GW{_hz[0]}–{_hz[-1]}** · one chip per GW · "
                        f"FH/BB/TC expire after GW{chip_plan['expires_gw']}"
                    )
                    _plan_by_chip = {r["chip"]: r for r in chip_plan["plan"]}
                    _rows = []
                    for _chip_name, _gw_vals in chip_plan["values"].items():
                        if _chip_name not in _plan_by_chip:
                            continue
                        _pr = _plan_by_chip[_chip_name]
                        _row = {"Chip": _chip_name,
                                "Planned": (f"GW{_pr['gw']}" if _pr["gw"]
                                            else "Hold" if _pr.get("hold_value") else "Not played"),
                                "Expires": f"after GW{_pr['expires_gw']}"}
                        for _g in _hz:
                            _v = _gw_vals.get(_g, {}).get("gain", 0.0)
                            _row[f"GW{_g}"] = f"{'▶ ' if _pr['gw'] == _g else ''}+{_v:.1f}"
                        _row["Why"] = (_pr["detail"] if _pr["gw"]
                                       else f"No week beats +{_pr['hold_value']:.1f}, what it typically gains later in the half"
                                       if _pr.get("hold_value") else "")
                        _rows.append(_row)
                    if chip_plan.get("backup"):
                        st.warning("These numbers use the backup model (model v2 failed on the last update), "
                                   "which overstates chip gains. Don't play a chip on them: check again after the next update.")
                    show_table(pd.DataFrame(_rows), hide_index=True, width="stretch")
                    caption(
                        f"Projected points gained by playing each chip in each GW (▶ = planned), "
                        f"{planner.chip_basis_text(chip_plan)}"
                        + (" (its transfers up to that GW)" if chip_plan.get("basis") == "plan" else "") + ". "
                        "Each GW uses the model's own weekly projections (fixtures, returning players, "
                        "doubles and blanks); Free Hit is the best XI your money buys minus your own. "
                        "Later weeks are less certain: re-check each week as projections update. "
                        "A chip that doesn't expire in these weeks is held unless a week beats what it "
                        "typically gains later in the half (e.g. a double)."
                    )

                # ── Bench Boost: the chip plan's call and figure, the same as Use Chips and Home ─────
                _bb_row = (next((r for r in planner.chip_calls(week_plan, chip_plan, planner.team_chips(chip_info))
                                 if r["chip"] == "Bench Boost"), None)
                           if bench_boost and chip_plan and not ON_BACKUP_MODEL else None)
                if _bb_row is not None:
                    _bb_plan = next((r for r in chip_plan.get("plan", []) if r["chip"] == "Bench Boost"), None)
                    render_decision_banner(
                        title="Bench Boost",
                        primary_action=_bb_row["call"],
                        reasons=[f"{_bb_row['reason']} {planner.chip_basis_text(chip_plan)}."]
                        + ([f"Expires after GW{_bb_plan['expires_gw']}."] if _bb_plan and _bb_plan.get("expires_gw") else []),
                    )
                    # Start chances for the week Bench Boost is planned, with that week's bench
                    _bb_gw = int(_bb_plan["gw"]) if _bb_plan is not None and _bb_plan.get("gw") else int(NEXT_GW)
                    _bb_bench = xi_result["bench"] if xi_result else my_team.head(0)
                    if _bb_gw != int(NEXT_GW) or week_plan is not None:
                        # that week's bench: the plan's squad once the plan exists, today's before
                        _sq, _ = planner.plan_squad_at(planner.best_plan(week_plan), _bb_gw, my_team, others,
                                                       float(bank_balance))
                        _sq = _sq.assign(_p=chip_planner.project_gw_points(_sq, _bb_gw, int(NEXT_GW)))
                        _bb_bench = _sq[~_sq["player_id"].isin(tm.lineup(_sq, "_p")[0]["player_id"])]
                    _bb_starts = [f"<span style='display:inline-block; white-space:nowrap; margin:0 12px 4px 0;'>{_safe_text(r['player_name'])} {start_badge_html(r, _bb_gw)}</span>"
                                  for _, r in _bb_bench.iterrows()]
                    if _bb_starts:
                        st.markdown(f"<div style='font-size:13px;margin:-0.3rem 0 0.6rem;'>Bench in GW{_bb_gw}: "
                                    + "".join(_bb_starts) + "</div>", unsafe_allow_html=True)

                st.divider()

                # ── Captain scoring ───────────────────────────────────────────────
                cap_df = (
                    xi_result["starting_xi"].copy()
                    if xi_result and "starting_xi" in xi_result and not xi_result["starting_xi"].empty
                    else my_team.copy()
                )
                # the one minutes figure: the start chance next GW (missing stays missing, never 100%)
                cap_df["start_next"] = pd.to_numeric(cap_df.apply(start_chance, axis=1), errors="coerce")
                cap_df["xpts_val"] = cap_df.apply(lambda r: _xpts(r), axis=1)
                has_cap_ev = "captain_ev" in cap_df.columns
                cap_df["_cap_sort"] = tm.captain_score(cap_df, pick_points_col(cap_df))   # what the pick is made on
                _blank_mask_cap = (
                    cap_df["is_blank_next_gw"].fillna(False).astype(bool)
                    if "is_blank_next_gw" in cap_df.columns
                    else pd.Series(False, index=cap_df.index)
                )
                # The armband's points: 2 x xPts, 3 x in a Triple Captain week (FPL moves it to the vice too)
                cap_df["captain_expected_return"] = cap_df["xpts_val"].astype(float) * CAP_MULT

                _non_blank_cap = cap_df[~_blank_mask_cap]
                top3_cap = _non_blank_cap.nlargest(3, "_cap_sort")
                # the gap to the next-best captain, on the score the pick is made on
                _cap_gap_txt, _cap_gap_help = captain_gap(xi_result)
                # the one vice-captain: the XI pick's (tm.vice_captain), as on the lineup board
                _vc_row = xi_result.get("vice_captain") if xi_result else None

                if not top3_cap.empty:
                    _cap_row = top3_cap.iloc[0]
                    _vc_name = str(_vc_row["player_name"]) if _vc_row is not None else "No clear VC"
                    render_decision_banner(
                        title="Captain Decision",
                        primary_action=f"Captain {_cap_row['player_name']} | VC {_vc_name}",
                        reasons=[
                            f"Captain return {CAP_MULT} \u00d7 {_xpts(_cap_row):.2f} xPts = {float(_cap_row['captain_expected_return']):.1f} pts"
                            + (f" \u00b7 captain score {float(_cap_row['captain_ev']):.1f}" if has_cap_ev else ""),
                        ] + ([(_cap_gap_txt + ".", _cap_gap_help)] if _cap_gap_txt else [])
                          + (["Double gameweek next GW."] if dgw_next(_cap_row) else [])
                          + ([captain_picks_line(xi_result) + " \u24d8 ownership is only a stand-in for effective ownership"]
                             if captain_picks_line(xi_result) else [])
                          + tm.low_start_warnings({"Captain": _cap_row, "Vice-captain": _vc_row}),
                    )
                    render_stat_cards([
                        {"label": "Captain", "value": str(_cap_row["player_name"]), "delta": _cap_gap_txt or "The only captain option",
                         "tone": "positive", "help": _cap_gap_help},
                        {"label": "VC", "value": str(_vc_name), "delta": "Takes the armband if the captain doesn't play", "tone": "neutral"},
                        {"label": "Captain Return", "value": f"{float(_cap_row['captain_expected_return']):.1f} pts", "delta": f"{CAP_MULT} \u00d7 {_xpts(_cap_row):.2f} xPts", "tone": "positive", "help": CAP_EV_HELP},
                    ])

                    # Captain podium
                    st.markdown("**Captain Recommendations**")
                    _medals_list = ["TC Captain (3x)" if tc_this_week else "Captain", "Vice Captain Option", "3rd Option"]
                    _cap_pod_cols = st.columns(3)
                    for _pi, (_, _prow) in enumerate(top3_cap.iterrows()):
                        with _cap_pod_cols[_pi % 3]:
                            _pmult = CAP_MULT
                            _pdgw  = dgw_next(_prow)
                            _pev_txt = (
                                f"{_pmult} \u00d7 xPts = {_xpts(_prow) * _pmult:.1f} if captained"
                                + (f" \u00b7 Cap EV {float(_prow.get('captain_ev', 0.0)):.1f}" if has_cap_ev else "")
                            )
                            _pflags = []
                            if _pdgw: _pflags.append("DGW")
                            if tc_this_week and _pi == 0: _pflags.append("TC 3x")
                            _psubline = _pev_txt + ("  " + "  ".join(_pflags) if _pflags else "")
                            _pname  = _safe_text(_prow.get("player_name", "Unknown"))
                            _pteam  = _safe_text(_prow.get("team_name", ""))
                            _prun   = _safe_text(_prow.get("fixture_run_label", "?"))
                            _pborder = "#FFB98A" if _pi == 0 else "#2B3D66"
                            _ppchg = _price_tag(float(_prow.get("predicted_price_change", 0) or 0))
                            _phtml = (
                                f"<div class='fpl-card' style='border-color:{_pborder};text-align:center;'>"
                                f"<div style='font-size:22px;margin-bottom:0.35rem;'>{_medals_list[_pi]}</div>"
                                f"<div style='display:flex;justify-content:center;margin-bottom:0.3rem;'>"
                                f"{picture_of(_prow['player_id'], 44)}</div>"
                                f"<div style='display:flex;justify-content:center;align-items:center;gap:0.3rem;'>"
                                f"<div style='font-weight:800;font-size:16px;'>{_pname}</div></div>"
                                f"<div style='color:#A9B6CF;font-size:13px;margin-top:0.22rem;'>{_pteam} | {_prun}{_ppchg}</div>"
                                f"<div style='font-family:var(--fl-font);font-size:22px;color:#FFD45C;margin-top:0.45rem;'>{_xpts(_prow):.2f} xPts</div>"
                                f"<div style='font-size:13px;color:#A9B6CF;margin-top:0.15rem;'>{_safe_text(_psubline)}</div>"
                                f"<div style='display:flex;justify-content:center;gap:0.28rem;flex-wrap:wrap;margin-top:0.25rem;'>"
                                f"{start_badge_html(_prow)}"
                                f"</div></div>"
                            )
                            st.markdown(_phtml, unsafe_allow_html=True)

                    # VC rec box
                    if _vc_row is not None:
                        _vc_row2 = _vc_row
                        st.markdown(
                            f"<div class='rec-box' style='margin-top:0.75rem;'>"
                            f"<div class='kpi-label'>Vice-captain</div>"
                            f"<div style='font-weight:800;font-size:16px;margin-top:0.18rem;'>"
                            f"{_safe_text(_vc_row2['player_name'])}</div>"
                            f"<div style='font-size:13px;color:#A9B6CF;margin-top:0.18rem;'>"
                            f"{_xpts(_vc_row2):.2f} xPts"
                            f" · {_safe_text(_vc_row2.get('fixture_run_label','?'))}"
                            f" · if the captain misses: {CAP_MULT} \u00d7 {_xpts(_vc_row2):.2f} = {_xpts(_vc_row2) * CAP_MULT:.1f} pts"
                            f"</div><div style='margin-top:0.3rem;'>{start_badge_html(_vc_row2)}</div></div>",
                            unsafe_allow_html=True,
                        )

                # xPts bar chart
                st.divider()
                render_section_header("Full Squad xPts Ranking")
                _cap_sort_col = "_cap_sort"
                _cap_sorted = cap_df.sort_values(_cap_sort_col, ascending=True)
                _fig_cap = go.Figure()
                _fig_cap.add_trace(go.Bar(
                    x=_cap_sorted[_cap_sort_col],
                    y=_cap_sorted["player_name"],
                    orientation="h",
                    marker=dict(color=_cap_sorted[_cap_sort_col], colorscale=PLOTLY_XPTS_SCALE),
                    hovertemplate="<b>%{y}</b><br>%{x:.3f}<extra></extra>",
                ))
                _fig_cap.update_layout(
                    **PLOTLY_THEME, height=420,
                    xaxis_title="Captain EV" if has_cap_ev else "xPts Captain Score",
                    margin=dict(l=10, r=10, t=20, b=30),
                )
                st.plotly_chart(_fig_cap, width="stretch", theme=None, config={"displayModeBar": "hover", "responsive": True, "scrollZoom": True})

                render_section_header("Captain options: projected points vs start chance")
                _fig_matrix = px.scatter(
                    cap_df.copy(),
                    x="start_next",
                    y="xpts_val",
                    color="position",
                    hover_name="player_name",
                    labels={"start_next": "Start chance next GW", "xpts_val": "Projected points next GW"},
                    color_discrete_map=POSITION_COLOR_MAP,
                )
                _fig_matrix.update_layout(**PLOTLY_THEME, height=360, margin=dict(l=10, r=10, t=20, b=30))
                _fig_matrix.update_xaxes(tickformat=".0%")
                st.plotly_chart(_fig_matrix, width="stretch", theme=None, config={"displayModeBar": "hover", "responsive": True, "scrollZoom": True})
        st.divider()

        if xi_result and not xi_result["bench"].empty:
            with st.expander("Bench details", expanded=True):
                bench_cols = st.columns(4)
                for i, (_, row) in enumerate(xi_result["bench"].iterrows()):
                    with bench_cols[i % len(bench_cols)]:
                        pchg = float(row.get("predicted_price_change", 0) or 0)
                        # availability: the start badge below (start chance + FPL's flag), nothing else
                        subtitle = f"{row['position']} · £{row['price']:.1f}M · {_xpts(row):.2f} xPts{_price_tag(pchg)}"
                        st.markdown(html_one_line(f"""
                        <div class='fpl-card'>
                            <div style='font-size:13px; color:var(--accent);
                                        font-family: var(--fl-font); margin-bottom:0.3rem;'>
                                #{i+1} {'Emergency GK' if row['position']=='Goalkeeper'
                                       else 'First Sub' if i==0 else ''}
                            </div>
                            {ui_html.identity_html(picture_of(row['player_id']), row['player_name'], row.get('team_name', ''), subtitle, LOGO_BY_CLUB.get(row.get('team_name', ''), ''))}
                            <div style='margin-top:0.3rem;'>{start_badge_html(row)}</div>
                        </div>
                        """), unsafe_allow_html=True)

        st.divider()
        injury_players = [
            (row["player_name"], chance_map.get(int(row["player_id"])),
             news_map.get(int(row["player_id"]), ""))
            for _, row in my_team.iterrows()
            if chance_map.get(int(row["player_id"])) is not None
            and chance_map.get(int(row["player_id"])) < 100
        ]


        # ── Injury & availability — visible outside expander ───────────────────
        if injury_players:
            st.divider()
            render_section_header("Injury & Availability Urgency")
            inj_df = pd.DataFrame(
                [
                    {
                        "Player": n,
                        "Chance %": int(c or 0),
                        "Urgency": "High" if (c or 0) < 60 else "Medium" if (c or 0) < 85 else "Low",
                        "Notes": news or "No news available",
                    }
                    for n, c, news in injury_players
                ]
            ).sort_values(["Chance %", "Player"], ascending=[True, True])
            render_insight_table(inj_df, default_sort=("Chance %", True), row_density="compact")


        with st.expander("Full squad stats", expanded=False):
            render_section_header("Full Squad Stats")

            disp_cols = [
                "player_name", "position", "team_name", "price",
            ]
            if "expected_pts" in my_team.columns:
                disp_cols.append("expected_pts")
            if "pts_low" in my_team.columns and "pts_high" in my_team.columns:
                disp_cols += ["pts_low", "pts_high"]
            disp_cols += ["pts_horizon", "avg_difficulty", "fixture_run_label", "blank_gws", "double_gws"]
            if "predicted_price_change" in my_team.columns:
                disp_cols.append("predicted_price_change")
            disp = my_team[disp_cols].copy()
            disp.insert(0, PHOTO_COL, picture_column(my_team["player_id"], my_team["team_id"]))
            disp.insert(disp.columns.get_loc("team_name"), LOGO_COL, logo_column(my_team["team_id"]))
            disp["ownership"] = disp.index.map(
                lambda i: f"{_pct(ownership_map.get(int(my_team.loc[i,'player_id']), 0))}"
                if i in my_team.index else "?"
            )
            disp = disp.rename(columns={
                "player_name": "Player", "position": "Pos",
                "team_name": "Team", "price": "£",
                "expected_pts": "xPts", "pts_low": "Q10", "pts_high": "Q90",
                "predicted_price_change": "Price Δ", "pts_horizon": HORIZON_PTS,
                "avg_difficulty": "Avg Diff", "fixture_run_label": "Run",
                "blank_gws": "Blanks", "double_gws": "DGWs",
                "ownership": "Owned%"
            }).sort_values("xPts" if "expected_pts" in my_team.columns else HORIZON_PTS, ascending=False)

            show_table(disp, width="stretch", hide_index=True,
                         column_config={
                             **PICTURE_CONFIG,
                             "xPts": st.column_config.NumberColumn(format="%.2f"),
                             "Q10": st.column_config.NumberColumn(format="%.2f"),
                             "Q90": st.column_config.NumberColumn(format="%.2f"),
                             HORIZON_PTS: st.column_config.NumberColumn(format="%.1f"),
                             "Avg Diff": st.column_config.NumberColumn(format="%.1f"),
                             "£": st.column_config.NumberColumn(format="£%.1f"),
                         })
            caption((FIXTURE_WINDOW_NOTE))


        render_ask_ai_bar(page)


elif page == "Fixture Planner":
    render_section_header("Fixture Difficulty Heatmap")

    teams_df2 = pd.DataFrame(bootstrap["teams"])
    all_team_names = teams_df2["name"].tolist()
    future_gws = sorted(
        int(gw) for gw in fixtures_df["event"].dropna().unique().tolist()
        if int(gw) >= int(current_gw + 1)
    )
    if not future_gws:
        st.warning("No upcoming gameweeks found in fixture data.")
        _stop()
    default_start = future_gws[0]
    default_end = future_gws[min(len(future_gws) - 1, 4)]

    _presets = team_presets(bootstrap["teams"])
    _id_to_name = teams_df2.set_index("id")["name"].to_dict()
    preset_map = {
        "My team's clubs": sorted(my_team["team_name"].dropna().unique().tolist()),
        "Top 6": [_id_to_name[i] for i in _presets["Top 6"]],
        "Promoted": [_id_to_name[i] for i in _presets["Promoted"]],
        "Custom": [],
    }
    render_section_header("Filters")
    # one row of choices, the team list under them, then the range and what to rate: no column is left short
    _f1, _f2, _f3 = st.columns(3, vertical_alignment="bottom")
    preset = _f1.selectbox("Team preset", list(preset_map.keys()), key="fp_preset")
    sort_mode = _f2.selectbox("Sort mode", ["Easiest overall", "Easiest next 2", "Blank risk"], key="fp_sort")
    show_all_teams = _f3.toggle("Show all 20 teams", value=False, key="fp_all")
    # on a phone the list's full height for the teams it holds, before it draws (floodlit.team_chips_css)
    st.html(floodlit.team_chips_css(len(st.session_state.get(f"fp_teams_{preset}", preset_map.get(preset, [])))))
    custom_team_selection = st.multiselect(
        "Custom teams",
        all_team_names,
        default=preset_map.get(preset, []),
        disabled=show_all_teams,
        key=f"fp_teams_{preset}",     # a new preset fills the list afresh
    )
    _f4, _f5 = st.columns(2, vertical_alignment="bottom")
    with _f4:
        # its chosen GWs in its label, as Players' sliders (its floating values are hidden: CSS .st-key-fp_gws, A9-02);
        # a widget with a key keeps its value when its label changes
        _gw_lo, _gw_hi = st.session_state.get("fp_gws") or (default_start, default_end)
        if _gw_lo not in future_gws or _gw_hi not in future_gws:
            _gw_lo, _gw_hi = default_start, default_end
        gw_start, gw_end = st.select_slider(
            f"GW range GW{int(_gw_lo)}" + (f"\u2013GW{int(_gw_hi)}" if _gw_hi != _gw_lo else ""),
            options=future_gws,
            value=(default_start, default_end),
            key="fp_gws",
        )
    # Attackers face the opponent's defence, goalkeepers and defenders its attack (phase 2's
    # fixture_difficulty).
    rate_for = _f5.radio("Rate fixtures for", ["Attackers (opponent's defence)", "Goalkeepers & defenders (opponent's attack)"],
                         horizontal=True, key="fp_rate_for")
    rate_def = rate_for.startswith("Goalkeepers")
    _team_diff = load_team_difficulty()

    gws = [gw for gw in future_gws if gw_start <= gw <= gw_end]
    if not gws:
        st.info("Selected GW range contains no fixtures. Pick a wider range.")
        _stop()

    if show_all_teams:
        display_teams = teams_df2["name"].tolist()
        team_ids = teams_df2["id"].tolist()
    else:
        chosen_names = custom_team_selection or preset_map.get(preset, [])
        if chosen_names:
            filtered_teams = teams_df2[teams_df2["name"].isin(chosen_names)]
            team_ids = filtered_teams["id"].tolist()
            display_teams = filtered_teams["name"].tolist()
        else:
            team_ids = my_team["team_id"].unique().tolist()
            display_teams = [team_name_map.get(tid, str(tid)) for tid in team_ids]

    # Pre-index fixtures by (team_id, gw): (opponent's short name, H or A, difficulty)
    _fix_index: dict = {}
    for _fr in fixtures_df.to_dict("records"):
        _fgw = _fr.get("event")
        _fth = _fr.get("team_h")
        _fta = _fr.get("team_a")
        if _fgw is None or _fth is None or _fta is None:
            continue
        try:
            _fgw, _fth, _fta = int(_fgw), int(_fth), int(_fta)
        except (ValueError, TypeError):
            continue
        _fix_index.setdefault((_fth, _fgw), []).append((
            team_short_map.get(_fta, team_name_map.get(_fta, "?")[:3].upper()), "H",
            round(fixture_difficulty(_team_diff, _fta, True, float(_fr.get("team_h_difficulty", 3)), rate_def), 2),
        ))
        _fix_index.setdefault((_fta, _fgw), []).append((
            team_short_map.get(_fth, team_name_map.get(_fth, "?")[:3].upper()), "A",
            round(fixture_difficulty(_team_diff, _fth, False, float(_fr.get("team_a_difficulty", 3)), rate_def), 2),
        ))

    # Per team: each GW's average difficulty (0 for a blank), its blanks and its average over the window
    matrix = []
    grid_rows = []
    blank_counts = []
    avg_diffs = []
    for tid in team_ids:
        cells = {gw: _fix_index.get((int(tid), gw), []) for gw in gws}
        row_diffs = [float(np.mean([x[2] for x in cells[gw]])) if cells[gw] else 0 for gw in gws]
        non_blank = [d for d in row_diffs if d > 0]
        matrix.append(row_diffs)
        grid_rows.append({"team": team_name_map.get(int(tid), str(tid)), "short": team_short_map.get(int(tid), ""),
                          "cells": cells, "avg": dict(zip(gws, row_diffs))})
        blank_counts.append(sum(1 for d in row_diffs if d == 0))
        avg_diffs.append(float(np.mean(non_blank)) if non_blank else 6.0)

    if matrix:
        next2 = []
        for row in matrix:
            non_blank2 = [d for d in row[:2] if d > 0]
            next2.append(float(np.mean(non_blank2)) if non_blank2 else 6.0)
        if sort_mode == "Easiest next 2":
            order = sorted(range(len(display_teams)), key=lambda i: (next2[i], blank_counts[i], avg_diffs[i]))
        elif sort_mode == "Blank risk":
            order = sorted(range(len(display_teams)), key=lambda i: (blank_counts[i], avg_diffs[i]))
        else:
            order = sorted(range(len(display_teams)), key=lambda i: (avg_diffs[i], blank_counts[i]))
        display_teams = [display_teams[i] for i in order]
        matrix = [matrix[i] for i in order]
        grid_rows = [grid_rows[i] for i in order]
        avg_diffs = [avg_diffs[i] for i in order]
        blank_counts = [blank_counts[i] for i in order]
        next2 = [next2[i] for i in order]

        render_stat_cards([
            {"label": "Best run", "value": display_teams[0], "delta": f"{avg_diffs[0]:.2f} average difficulty", "tone": "positive"},
            {"label": "Worst run", "value": display_teams[-1], "delta": f"{avg_diffs[-1]:.2f} average difficulty", "tone": "neutral"},
            {"label": "Blanks", "value": str(sum(blank_counts)), "delta": f"in GW{gws[0]}\u2013{gws[-1]}", "tone": "neutral"},
        ])

        ranked = pd.DataFrame(
            {
                "Team": display_teams,
                "Avg Diff": avg_diffs,
                "Next2 Diff": next2,
                "Blanks": blank_counts,
            }
        )
        # a blank GW counts as the hardest (6.0), as in Next2 Diff
        ranked["Swing"] = [fixture_swing([d if d > 0 else 6.0 for d in row]) for row in matrix]
        target_now, avoid_now = target_avoid(ranked, ["Next2 Diff", "Avg Diff"])
        swing_row = ranked.sort_values("Swing", kind="stable").iloc[0]
        render_decision_banner(
            title="Fixture Decision",
            primary_action=f"Target now: {', '.join(target_now) or 'too few teams to compare'}",
            reasons=[
                f"Avoid now: {', '.join(avoid_now) or 'too few teams to compare'}",
                (f"Fixtures getting easiest over GW{gw_start}\u2013{gw_end}: {swing_row['Team']}"
                 if swing_row["Swing"] < 0 else f"No team's fixtures get easier over GW{gw_start}\u2013{gw_end}; "
                 f"least harder: {swing_row['Team']}")
                + (f" (swing {ui_html.signed(swing_row['Swing'], 2)}: the last 2 GWs' average difficulty minus "
                   "the first 2; below 0 = easier later)"),
                f"Sort mode: {sort_mode}",
            ],
        )

        # the grid in FPL's difficulty colours (ui_html.fixture_grid_html): readable on a 360 px phone
        st.markdown(ui_html.fixture_grid_html(grid_rows, gws, floodlit.FDR_COLOURS), unsafe_allow_html=True)
        caption("Each cell shows the opponent and H (home) or A (away), coloured by the app's difficulty rating "
                   "in FPL's colours; hover or press a cell for its figure.")

        render_section_header("Two-Team Compare")
        compare_teams = st.multiselect(
            "Pick two teams",
            display_teams,
            default=display_teams[:2] if len(display_teams) >= 2 else display_teams,
            max_selections=2,
            key="fixture_compare_teams",
        )
        if len(compare_teams) == 2:
            a_idx = display_teams.index(compare_teams[0])
            b_idx = display_teams.index(compare_teams[1])
            cmp_rows = []
            for j, gw in enumerate(gws):
                a_d = matrix[a_idx][j] if j < len(matrix[a_idx]) else 0
                b_d = matrix[b_idx][j] if j < len(matrix[b_idx]) else 0
                cmp_rows.append(
                    {
                        "GW": f"GW{gw}",
                        f"{compare_teams[0]} Diff": a_d if a_d > 0 else "BLK",
                        f"{compare_teams[1]} Diff": b_d if b_d > 0 else "BLK",
                        "Delta (A-B)": (a_d - b_d) if (a_d > 0 and b_d > 0) else np.nan,
                    }
                )
            cmp_df = pd.DataFrame(cmp_rows)
            render_insight_table(
                cmp_df,
                row_density="compact",
                column_config={
                    "Delta (A-B)": st.column_config.NumberColumn(format="%+.1f"),
                },
            )
    else:
        st.info("No teams available for the selected filters. Adjust preset/team selection.")

    st.divider()

    render_section_header("Top Transfer Targets by Fixture Run")
    caption((f"Most projected points over the next {PLAN_GWS} GWs, players likely to start. "
                                    + VALUE_HELP + " " + FIXTURE_WINDOW_NOTE))

    pos_tab = st.tabs([tm.POS_SHORT[p] for p in tm.POS])     # FPL's short names: one line on a phone
    for pos, tab in zip(["Goalkeeper", "Defender", "Midfielder", "Forward"], pos_tab):
        with tab:
            top = (
                others[(others["position"] == pos) & others["likely_starter"]]
                .nlargest(10, "pts_horizon")
                [[      # what fits a 768 px tablet without a sideways scroll (Run, blanks and doubles: the grid above)
                    "team_id", "player_name", "team_name", "price",
                    "expected_pts", "avg_difficulty", "pts_horizon", "value_horizon"
                ]]
                .copy()
            )
            top["ownership"] = top.index.map(
                lambda i: f"{_pct(ownership_map.get(int(others.loc[i,'player_id']),0))}"
                if i in others.index else "?"
            )
            top.insert(0, PHOTO_COL, picture_column(others.loc[top.index, "player_id"], top["team_id"]))
            top.insert(top.columns.get_loc("team_name"), LOGO_COL, logo_column(top["team_id"]))
            show_table(top.drop(columns=["team_id"]).rename(columns={
                "player_name":"Player","team_name":"Team","price":"£",
                "expected_pts":"xPts","avg_difficulty":"Avg Diff",
                "fixture_run_label":"Run","blank_gws":"Blanks",
                "double_gws":"DGWs","pts_horizon":HORIZON_PTS,
                "value_horizon":"pts/£M","ownership":"Owned%"
            }), width="stretch", hide_index=True,
            column_config={**PICTURE_CONFIG, **ONE_DECIMAL_POINTS})


elif page == "Transfer Planner":
    # Transfers (step D, 20 Dec 2026): the call once, at the top, as on Home; the plans the planner solved as cards,
    # each with its total over the plan's 6 GWs and its gap to the chosen one; close calls; why this transfer; the
    # plan week by week; the other moves the maths scored. Every figure comes from the one stored plan (week_plan)
    # and transfer_maths' moves over the same 6 GWs (transfer_view builds the parts, the page renders them).
    topts = cached_transfer_options(my_team, others, float(bank_balance), int(free_transfers))
    _singles = topts.get("singles")
    _singles = _singles if isinstance(_singles, pd.DataFrame) else pd.DataFrame()
    if st.session_state.pop("_scroll_top", False):
        # opened from Home's Plan a transfer: the page keeps Home's scroll, so go back to the top, where the
        # focus panel is (a one-off script in a 0 px frame; the app's own scroll box is stMain)
        import streamlit.components.v1 as components
        components.html("<script>const m = window.parent.document.querySelector('[data-testid=\"stMain\"]');"
                        "if (m) { m.scrollTo(0, 0); }</script>", height=0)

    # ── Plan a transfer: opened from a player's details on Home ──────────────────────────────────────────
    _focus = st.session_state.get("transfer_focus_player")
    _focus_pair = None
    if _focus:
        def _clear_focus() -> None:
            for _k in ("transfer_focus_player", "confirmed_transfer_out", "confirmed_transfer_in"):
                st.session_state.pop(_k, None)

        def _pick_rep(out_name: str, in_name: str) -> None:
            st.session_state["confirmed_transfer_out"] = out_name
            st.session_state["confirmed_transfer_in"] = in_name

        _fr = my_team[my_team["player_name"] == _focus]
        with st.container(key="fl_tp_focus"):
            if _fr.empty:
                st.markdown(f"<div class='kpi-label'>Plan a transfer, from Home</div><div class='fl-line'>"
                            f"{_safe_text(_focus)} isn't in your squad any more.</div>", unsafe_allow_html=True)
            else:
                _fr = _fr.iloc[0]
                _fp_id = int(_fr["player_id"])
                _fp_sell = float(_fr.get("sell_price", _fr.get("price", 0)) or 0)
                st.markdown(
                    "<div class='kpi-label'>Plan a transfer, from Home</div>"
                    + ui_html.identity_html(picture_of(_fp_id, 44), str(_focus), str(_fr.get("team_name", "")),
                                            f"Sells for \u00a3{_fp_sell:.1f}M \u00b7 up to \u00a3{_fp_sell + float(bank_balance):.1f}M "
                                            f"with your bank \u00b7 {float(_fr.get('pts_horizon', 0) or 0):.1f} pts over "
                                            f"{PLAN_GWS} GWs", LOGO_BY_CLUB.get(str(_fr.get("team_name", "")), ""))
                    + f"<div class='fl-card-title'>The best replacements: your best XI's points, next GW and over "
                      f"{PLAN_GWS} GWs</div>", unsafe_allow_html=True)
                _reps = tm.replacements_for(_singles, _fp_id, n=FOCUS_REPLACEMENTS)
                if _reps.empty:
                    caption("No replacement fits your bank and the 3-a-club rule.")
                _chosen_in = (st.session_state.get("confirmed_transfer_in")
                              if st.session_state.get("confirmed_transfer_out") == _focus else None)
                for _k, _rep in enumerate(_reps.itertuples(index=False)):
                    _row_in = player_row(_rep.in_id)
                    _fx = team_view.next_fixtures(_fixtures_records(), int(_row_in.get("team_id") or 0) if _row_in is not None else 0,
                                                  list(range(NEXT_GW, NEXT_GW + team_view.FIXTURES_SHOWN)), team_short_map)
                    _sel = _chosen_in == _rep.in_name
                    with st.container(horizontal=True, key=f"fl_tp_rep_{_k}"):
                        st.markdown(ui_html.identity_html(
                            picture_of(_rep.in_id), str(_rep.in_name), str(_rep.in_team),
                            f"\u00a3{float(_rep.in_price):.1f}M ({ui_html.money_delta(float(_rep.cost))}) \u00b7 "
                            f"{ui_html.signed(float(_rep.gain_next), 1)} pts next GW \u00b7 {ui_html.signed(float(_rep.gain_horizon), 1)} "
                            f"over {PLAN_GWS} GWs \u00b7 {start_text_of(_rep.in_id)} \u00b7 "
                            + ", ".join(team_view.fixture_text(_fx[g]) for g in _fx),
                            LOGO_BY_CLUB.get(str(_rep.in_team), "")), unsafe_allow_html=True)
                        st.button("Selected" if _sel else "Select", key=f"focus_sel_{_k}_{_rep.in_name}",
                                  type="secondary" if _sel else "primary", on_click=_pick_rep,
                                  args=(str(_focus), str(_rep.in_name)))
                    if _sel:
                        _focus_pair = (_fp_id, int(_rep.in_id))
            st.button("Clear focus", key="clear_transfer_focus", icon=":material/close:", on_click=_clear_focus)

    # ── The call, once, as on Home ──────────────────────────────────────────────────────────────────────
    tp_call, tp_reasons = transfer_decision(free_transfers, chip_plan, week_plan, PLAYER_NAMES)
    _move_line, _margin_line, _moves_html = transfer_card(tp_call, tp_reasons)
    with st.container(key="fl_tp_call"):
        st.markdown(ui_html.call_card_html(
            "Transfer", tp_call, transfer_view.call_card_lines(_move_line, _margin_line, tp_reasons, PLAN_TOTALS_HELP),
            _moves_html), unsafe_allow_html=True)
        if week_plan and planner.best_plan(week_plan).first.chip == "Free Hit":
            st.page_link(NAV_PAGES["chips"], label="Free Hit list", icon=":material/list:", query_params=team_link_params())

    # ── The plans the planner solved ────────────────────────────────────────────────────────────────────
    def _show_weeks(key: str) -> None:
        st.session_state["tp_plan_view"] = key

    _cards = transfer_view.plan_cards(week_plan, PLAYER_NAMES)
    _view_key, _view_plan = transfer_view.shown_plan(week_plan, st.session_state.get("tp_plan_view"))
    if _cards:
        st.markdown(f"<div class='fl-card-title'>The plans over the next {PLAN_GWS} GWs</div>",
                    unsafe_allow_html=True)
        with st.container(horizontal=True, key="fl_tp_plans"):
            for _c in _cards:
                with st.container(key=f"fl_tp_plan_{_c.key}"):
                    st.markdown(ui_html.plan_card_html(_c.title, _c.first_line, _c.total, _c.gap, _c.chosen, _c.note,
                                                       PLAN_GWS), unsafe_allow_html=True)
                    if len(_cards) > 1 and _c.key != _view_key:
                        st.button("See its weeks", key=f"tp_view_{_c.key}", on_click=_show_weeks, args=(_c.key,))
    else:
        caption("The week-by-week plan isn't available right now: the call above uses the best single move "
                   "next GW instead.")

    # ── Close calls and why this transfer: the chosen plan's moves next GW (or the player you picked above) ──
    _moves = [_focus_pair] if _focus_pair else transfer_view.week_moves(planner.best_plan(week_plan))
    if _moves:
        _left, _freed = transfer_view.money_for_moves(_moves, my_team, others, float(bank_balance))
        _calls = transfer_view.close_calls(cached_singles(my_team, others, float(bank_balance), _freed), _moves, _left)
        if _calls:
            st.markdown("<div class='fpl-card fl-card'><div class='fl-card-title'>Close calls</div><ul class='fl-list'>"
                        + "".join(f"<li>{_safe_text(ui_html.close_call_text(PLAYER_NAMES.get(c['in'], str(c['in'])), PLAYER_NAMES.get(c['alt'], str(c['alt'])), c['pts_gap'], c['price_gap'], PLAN_GWS))}</li>"
                                  for c in _calls)
                        + f"</ul><div class='fl-small'>Within {planner.NEAR_TIE_PTS:g} pts over {PLAN_GWS} GWs: "
                          "closer than the projections can tell apart. The plan keeps its pick.</div></div>",
                        unsafe_allow_html=True)
        _gw_cols = planner.week_columns(pd.concat([my_team, others]), NEXT_GW)
        st.markdown("<div class='fl-card-title'>Why this transfer</div>", unsafe_allow_html=True)
        for _o, _i in _moves:
            _ro, _ri = player_row(_o), player_row(_i)
            if _ro is None or _ri is None:
                continue
            st.markdown(ui_html.why_html(
                (picture_of(_o), PLAYER_NAMES.get(_o, str(_o)), f"{start_text_of(_o)} next GW"),
                (picture_of(_i), PLAYER_NAMES.get(_i, str(_i)), f"{start_text_of(_i)} next GW"),
                transfer_view.why_rows(_ro, _gw_cols, _fixtures_records(), team_short_map),
                transfer_view.why_rows(_ri, _gw_cols, _fixtures_records(), team_short_map)), unsafe_allow_html=True)

    # ── The plan week by week: a card per GW on phones, a table on laptops ─────────────────────────────
    if _view_plan is not None:
        _view_title = next((c.title for c in _cards if c.key == _view_key), "The plan")
        st.markdown(f"<div class='fl-card-title'>Week by week: {_safe_text(_view_title)}</div>", unsafe_allow_html=True)
        st.markdown(ui_html.week_plan_html(planner.week_rows(_view_plan, PLAYER_NAMES)), unsafe_allow_html=True)
        caption("Free transfers are before that GW's moves; you get one more each GW (up to 5), none in a "
                   "Wildcard or Free Hit week. Points are your best XI with the captain."
                   + (f" {chip_expiry_line(chip_plan)}." if (chip_plan or {}).get("plan") else ""))

    # ── The other moves the maths scored (single moves, two moves, moves worth a hit) ─────────────────
    with st.expander("Other moves the maths scored", expanded=False):
        _ok = _singles[_singles["fits_alone"]] if not _singles.empty and "fits_alone" in _singles.columns else _singles
        if _ok.empty:
            caption("No single move fits your bank and the 3-a-club rule.")
        else:
            st.markdown("<div class='fl-card-title'>Single moves</div><div class='fl-line'>"
                        f"{_safe_text(ui_html.nowrap_units(transfer_view.single_moves_note(PLAN_GWS)))}</div>",
                        unsafe_allow_html=True)
            show_table(_ok.sort_values(["gain_horizon", "gain_next"], ascending=False, kind="stable").head(OTHER_MOVES)
                       .assign(Move=lambda d: d["out_name"] + " \u2192 " + d["in_name"])[
                           ["Move", "cost", "gain_next", "gain_horizon"]].rename(columns={
                               "cost": "Cost \u00a3M", "gain_next": "Next GW", "gain_horizon": f"{PLAN_GWS} GWs"}),
                       hide_index=True, width="stretch",
                       column_config={"Move": st.column_config.TextColumn(width="large")})
        _pairs = topts.get("pairs")
        if isinstance(_pairs, pd.DataFrame) and not _pairs.empty:
            st.markdown("<div class='fl-card-title'>Two moves</div>", unsafe_allow_html=True)
            show_table(_pairs.head(OTHER_PAIRS).assign(hit=lambda d: -d["hit"])[
                           ["moves", "cost", "gain_next", "hit", "net_next", "net_horizon"]].rename(columns={
                               "moves": "Moves", "cost": "Cost \u00a3M", "gain_next": "Next GW", "hit": "Hit",
                               "net_next": "Next GW after hit", "net_horizon": f"{PLAN_GWS} GWs after hit"}),
                       hide_index=True, width="stretch",
                       column_config={"Moves": st.column_config.TextColumn(width="large")})
        if int(free_transfers) < 2 and not ON_BACKUP_MODEL:     # no hit on the backup model's rougher figures (audit F03)
            _hits = topts.get("hits") or {}
            _ho = _hits.get("options")
            _ho = _ho if isinstance(_ho, pd.DataFrame) else pd.DataFrame()
            _free_desc = ui_html.free_option_text(_hits, int(free_transfers), PLAN_GWS)
            if _ho.empty:
                caption(f"No move worth a hit: none beats {_free_desc}, next GW or over {PLAN_GWS} GWs, "
                           "after the hit.")
            else:
                st.markdown(f"<div class='fl-card-title'>Moves worth a hit</div><div class='fl-line'>They beat "
                            f"{_safe_text(_free_desc)}, after the hit (\u22124 per move beyond your free transfers).</div>",
                            unsafe_allow_html=True)
                show_table(_ho.assign(hit=lambda d: -d["hit"])[
                               ["moves", "hit", "net_next", "net_horizon", "cost"]].rename(columns={
                                   "moves": "Moves", "hit": "Hit", "net_next": "Next GW after hit",
                                   "net_horizon": f"{PLAN_GWS} GWs after hit", "cost": "Cost \u00a3M"}),
                           hide_index=True, width="stretch",
                           column_config={"Moves": st.column_config.TextColumn(width="large")})

    render_ask_ai_bar(page)


elif page == "Use Chips":
    _have = planner.team_chips(chip_info)
    if not _have:
        st.info("You have no chips left in this half of the season.")
    elif week_plan is None:
        st.info("The week-by-week plan isn't available right now, so there are no chip calls. "
                "Home's More about my team still shows the chip schedule.")
    else:
        _plan = planner.best_plan(week_plan)
        _cols = planner.week_columns(my_team, int(current_gw) + 1)
        _gws = sorted(_cols)
        render_section_header("Play or hold")
        if chip_expiry_head(chip_plan):
            st.markdown(f"{chip_expiry_head(chip_plan)}.")
        if ON_BACKUP_MODEL:
            st.warning("These numbers use the backup model (model v2 failed on the last update), which "
                       "overstates chip gains: no chip calls until the next update brings v2 back.")
        else:
            show_table(pd.DataFrame(planner.chip_calls(week_plan, chip_plan, _have))
                         .rename(columns={"chip": "Chip", "call": "Call", "reason": "Why"}),
                         hide_index=True, width="stretch")
        _basis = planner.chip_basis_text(chip_plan)
        caption(f"Points each chip adds, {_basis} (the same figures as Home). " + (
                   "Chips that expire within the plan's GWs go in the weeks where the plan scores most, one a GW, "
                   "or are let expire when that scores more; they can't be kept."
                   if planner.expiring_chips(_have, _gws) else
                   "Each chip is planned for one week (the chip plan under Home's More about my team) or kept. A chip "
                   "kept for later is worth what it typically gains later in the half, so the plan only plays it when "
                   "a week beats that."))
        _values = (chip_plan or {}).get("values") or {}
        _chip_gw = {r["chip"]: r["gw"] for r in (chip_plan or {}).get("plan", []) if r.get("gw")}

        if "Free Hit" in _have:
            render_section_header("Free Hit squad")
            _fh_default = _gws.index(_chip_gw["Free Hit"]) if _chip_gw.get("Free Hit") in _gws else 0
            _fh_gw = st.selectbox("Free Hit week", _gws, index=_fh_default, format_func=lambda g: f"GW{g}", key="uc_fh_gw")
            _fh, _fh_sum, _fh_rows = free_hit_squad(int(_fh_gw), _plan)
            if _fh_sum is None:
                st.info(f"No Free Hit squad of 15 fits your money in GW{_fh_gw}.")
            else:
                _whose = ("your squad going into that GW as the plan has it, before that week's transfers (a Free "
                          "Hit replaces them); next GW, your squad as it stands" if _plan is not None else "today's squad")
                st.markdown(
                    f"GW{_fh_gw}: Free Hit XI **{_fh_sum['total']:.1f} pts** vs **{_fh_sum['own_total']:.1f}** for your XI "
                    f"(**{ui_html.signed(_fh_sum['gain'], 1)}**) "
                    f"<span title='{_safe_text(FREE_HIT_TOTAL_HELP.format(whose=_whose))}' style='cursor:help;'>&#9432;</span>",
                    unsafe_allow_html=True)
                st.markdown(f"Costs **£{_fh_sum['cost']:.1f}M** of £{_fh_sum['budget']:.1f}M · "
                            f"**£{_fh_sum['left']:.1f}M\u00a0left** · {_fh_sum['changes']} change"
                            f"{'s' if _fh_sum['changes'] != 1 else ''} from your squad")
                _fh_price_note = "Prices as of the last FPL update"
                if runtime_freshness and runtime_freshness.get("created_at") is not None:
                    _fh_age = (datetime.now(timezone.utc) - runtime_freshness["created_at"]).total_seconds() / 60.0
                    _fh_price_note += f" ({ui_age_text(_fh_age)} ago)"
                caption(_fh_price_note + "." + (
                    f" Less than £{chip_planner.FH_PRICE_MARGIN:.1f}M left: an overnight price rise could push "
                    "this squad over budget." if _fh_sum["tight"] else ""))
                if _fh.extra_reserve > 0:
                    caption(f"No legal bench fits what the best XI leaves, so this XI leaves "
                               f"£{_fh.extra_reserve:.1f}M more for the bench; the figure above is the best XI's.")
                st.markdown(free_hit_list_html(_fh_rows, START_HELP.format(gw=_fh_gw)), unsafe_allow_html=True)
                caption(f"The best XI by projected points within your money less £{chip_planner.FH_BENCH_RESERVE:.1f}M, "
                           "then the best bench the rest buys, at most 3 per club. Captain and vice-captain as on Home; "
                           f"the bench in autosub order. {ui_rotation_text.capitalize()}: a start chance under "
                           f"{tm.VALUE_MIN_START:.0%}. Your squad comes back the GW after.")
            # Why this week: each chip's gain per GW until they expire, the same figures as My Squad and Home
            _wk_chips = tuple(c for c in ("Free Hit", "Bench Boost") if c in _have)
            _wk_rows = chip_planner.chip_week_rows(chip_plan, _wk_chips)
            if _wk_rows and not ON_BACKUP_MODEL:
                st.markdown("**Why this week**")
                st.markdown(chip_weeks_html(_wk_rows, _wk_chips), unsafe_allow_html=True)
                # planner.plan_team places expiring chips by the plan's total, so ▶ can sit on a smaller gain
                _expiring = planner.expiring_chips(_have, [w.gw for w in _plan.weeks]) if _plan is not None else {}
                _off_best = any(round(max(x[c] for x in _wk_rows), 1) > round(r[c], 1)
                                for r in _wk_rows for c in r["planned"] if c in _expiring)
                caption(f"Points each chip adds, {_basis} (the same figures as Home); "
                           "\u25b6 = the week it's planned for." + (
                               f" Chips that expire go in the weeks where the plan's {len(_plan.weeks)}-GW total is "
                               "highest, transfers included (one chip a GW), so \u25b6 can sit on a week with a "
                               "smaller gain." if _off_best else ""))

        if "Triple Captain" in _have and _values.get("Triple Captain"):
            render_section_header("Triple Captain")
            _tc = [{"GW": g, "Captain": v["detail"], "TC adds": v["gain"],
                    "Planned": "\u25b6" if _chip_gw.get("Triple Captain") == g else ""}
                   for g, v in sorted(_values["Triple Captain"].items())]
            show_table(pd.DataFrame(_tc), hide_index=True, width="stretch",
                         column_config={"TC adds": st.column_config.NumberColumn(format="+%.1f")})
            caption(f"The captain each GW, {_basis} (next GW the same pick as Home): a Triple Captain "
                       "adds his points once more.")

        if "Wildcard" in _have:
            render_section_header("Wildcard squad")
            # the called plan's Wildcard, else the best one tried (next GW or the later week)
            _tried = [p for p in (_plan, week_plan.get("wildcard"), week_plan.get("wc_later"))
                      if p is not None and planner.wildcard_week(p) is not None]
            _wc = max(_tried, key=lambda p: (p is _plan, p.objective)) if _tried else None
            _wc_call, _wc_why = planner.wildcard_call(week_plan, _have["Wildcard"])
            if _wc is None and _wc_call == "Let it expire":
                st.info(f"The plan lets the Wildcard expire after GW{_have['Wildcard']}: {_wc_why}.")
            elif _wc is None:
                st.info("No Wildcard squad: every GW the plan could use for it has another chip.")
            else:
                _wc_gw = planner.wildcard_week(_wc)
                _new = set(next(w.squad for w in _wc.weeks if w.gw == _wc_gw))
                _old = set(my_team["player_id"])
                _wc_help = (WILDCARD_EXPIRING_HELP.format(gw=_have["Wildcard"])
                            if (week_plan.get("chip_gain") or {}).get("Wildcard") else WILDCARD_HELP)
                st.markdown(f"**{_wc_call}** · Wildcard GW{_wc_gw}: {len(_new - _old)} change"
                            f"{'s' if len(_new - _old) != 1 else ''}. {_safe_text(_wc_why)}. "
                            f"<span title='{_safe_text(_wc_help)}'>&#9432;</span>", unsafe_allow_html=True)
                _pool_all = pd.concat([my_team, others], ignore_index=True).drop_duplicates("player_id").set_index("player_id")
                _sq = _pool_all.loc[sorted(_new, key=lambda i: (tm.POS.index(_pool_all.at[i, "position"]), i))]
                show_table(pd.DataFrame({"Player": _sq["player_name"], "Pos": _sq["position"], "Club": _sq["team_name"],
                                           "£M": _sq["price"], "New": ["✓" if i not in _old else "" for i in _sq.index]}),
                             hide_index=True, width="stretch")
                if _old - _new:
                    caption("Out: " + ", ".join(PLAYER_NAMES.get(i, str(i)) for i in sorted(_old - _new)))

        if "Bench Boost" in _have and _values.get("Bench Boost"):
            render_section_header("Bench Boost")
            show_table(pd.DataFrame([{"GW": g, "Bench pts": v["gain"], "Bench": v["detail"],
                                        "Planned": "\u25b6" if _chip_gw.get("Bench Boost") == g else ""}
                                       for g, v in sorted(_values["Bench Boost"].items())]),
                         hide_index=True, width="stretch",
                         column_config={"Bench pts": st.column_config.NumberColumn(format="%.1f")})
            _bb_gw = _chip_gw.get("Bench Boost")
            _bb_col = _bb_gw and (_cols.get(int(_bb_gw)) or (f"proj_gw{int(_bb_gw)}" if f"proj_gw{int(_bb_gw)}" in my_team.columns else None))
            if _bb_col:
                # on the squad the plan has in that GW (after its transfers), with the money it has left
                _bb_sq, _bb_bank = planner.plan_squad_at(_plan, int(_bb_gw), my_team, others, float(bank_balance))
                _ups = planner.bench_upgrades(_bb_sq, others, _bb_bank, _bb_col)
                if _ups:
                    st.markdown(ui_html.nowrap_units(f"Bench upgrades for GW{_bb_gw}, on top of the plan's transfers: " + " · ".join(
                        f"{PLAYER_NAMES.get(u['out_id'])} \u2192 {PLAYER_NAMES.get(u['in_id'])} "
                        f"({ui_html.signed(u['gain'], 1)} pts, {ui_html.money_delta(u['cost'])})" for u in _ups)))   # (layout check A5)
            caption(f"Bench points each GW, {_basis}: what a Bench Boost adds that week.")

elif page == "Scout":
    # (its "Scout" title, the page's old name, went in batch 4: audit A14-10; the view switch above says Players)

    # Price slider spans the pool's real prices (a stored range outside them is reset)
    _price_lo = round(float(enriched_df["price"].min()), 1)
    _price_hi = round(float(enriched_df["price"].max()), 1)
    for _k in ("px_price_range", "px_price_range_widget"):
        _v = st.session_state.get(_k)
        if _v is not None and (float(_v[0]) < _price_lo or float(_v[1]) > _price_hi or float(_v[0]) > float(_v[1])):
            st.session_state.pop(_k)
    if "px_pos_filter" not in st.session_state:
        st.session_state["px_pos_filter"] = []
    if "px_price_range" not in st.session_state:
        st.session_state["px_price_range"] = (_price_lo, _price_hi)
    if "px_min_pred" not in st.session_state:
        st.session_state["px_min_pred"] = 0.0
    if "px_search" not in st.session_state:
        st.session_state["px_search"] = ""
    if "px_mode" not in st.session_state:
        st.session_state["px_mode"] = "Value"
    if "px_pos_filter_widget" not in st.session_state:
        st.session_state["px_pos_filter_widget"] = st.session_state["px_pos_filter"]
    if "px_price_range_widget" not in st.session_state:
        st.session_state["px_price_range_widget"] = st.session_state["px_price_range"]
    if "px_min_pred_widget" not in st.session_state:
        st.session_state["px_min_pred_widget"] = st.session_state["px_min_pred"]
    if "px_search_widget" not in st.session_state:
        st.session_state["px_search_widget"] = st.session_state["px_search"]

    render_section_header("Explorer Controls")
    r_mode, r_reset = st.columns([1, 1])
    with r_mode:
        mode = st.radio("Objective mode", ["Value", "Ceiling", "Safety"], horizontal=True, key="px_mode")
    with r_reset:
        if st.button("Reset filters", width="stretch"):
            st.session_state["px_pos_filter"] = []
            st.session_state["px_price_range"] = (_price_lo, _price_hi)
            st.session_state["px_min_pred"] = 0.0
            st.session_state["px_search"] = ""
            st.session_state["px_pos_filter_widget"] = []
            st.session_state["px_price_range_widget"] = (_price_lo, _price_hi)
            st.session_state["px_min_pred_widget"] = 0.0
            st.session_state["px_search_widget"] = ""
            st.rerun()

    # The sliders' chosen values are in their labels and their floating values are hidden (CSS: st-key-px_filters):
    # at the ends of a narrow column those ran into each other and past the column's edge. A widget with a key keeps
    # its value when its label changes.
    _pr_lo, _pr_hi = st.session_state["px_price_range_widget"]
    with st.container(key="px_filters"):
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            pos_filter = st.multiselect("Position",
                ["Goalkeeper","Defender","Midfielder","Forward"], placeholder="All positions",
                key="px_pos_filter_widget")
        with f2:
            price_range = st.slider(f"Price \u00a3{float(_pr_lo):.1f}M\u2013\u00a3{float(_pr_hi):.1f}M",
                                    _price_lo, _price_hi, step=0.1, format="\u00a3%.1fM", key="px_price_range_widget")
        with f3:
            min_pred = st.slider(f"Min xPts {float(st.session_state['px_min_pred_widget']):.1f}", 0.0, 10.0, step=0.5,
                                 format="%.1f", key="px_min_pred_widget")
        with f4:
            search = st.text_input("Search player name", key="px_search_widget")

    # Persist latest filter values across mode/layout switches.
    st.session_state["px_pos_filter"] = pos_filter
    st.session_state["px_price_range"] = price_range
    st.session_state["px_min_pred"] = min_pred
    st.session_state["px_search"] = search

    # Filter data
    pool = enriched_df.copy()
    pool["ownership"] = pool["player_id"].map(ownership_map).fillna(0)
    pool["news"] = pool["player_id"].map(news_map).fillna("")

    if pos_filter:
        pool = pool[pool["position"].isin(pos_filter)]
    pool = pool[
        (pool["price"].round(1) >= price_range[0]) &
        (pool["price"].round(1) <= price_range[1]) &
        (pool.apply(_xpts, axis=1) >= min_pred)
    ]
    if search.strip():
        # case, accents and typos forgiven (player_search): "Odegaard" finds Ødegaard; with nobody's name holding the
        # typed words, the closest names are shown and named ("Halland": Did you mean Haaland?)
        _found, _close = player_search.search(search, {
            int(e["id"]): [str(e.get("web_name") or ""), f"{e.get('first_name', '')} {e.get('second_name', '')}"]
            for e in players_raw})
        pool = pool[pool["player_id"].isin(_found)]
        if _close or not _found:
            _short = {int(e["id"]): str(e.get("web_name") or "") for e in players_raw}
            caption(player_search.no_match_text(search, [_short[p] for p in _found]))

    caption(f"{len(pool)} player{'' if len(pool) == 1 else 's'} shown")
    if not pool.empty:
        points_col_pool = pick_points_col(pool)
        # one decimal and "£4.9M" as elsewhere (audit A10-02); each figure says the set it's over (A4-05: the Value
        # chart's median price is over the active players only)
        pool_stats = [
            {"label": "Shown", "value": str(len(pool)), "delta": "Filtered players", "tone": "neutral"},
            {"label": "Avg xPts" if points_col_pool == "expected_pts" else "Avg Pred", "value": f"{float(pd.to_numeric(pool[points_col_pool], errors='coerce').fillna(0).mean()):.1f}", "delta": f"All {len(pool)} shown", "tone": "positive"},
            {"label": "Median Price", "value": f"£{float(pool['price'].median()):.1f}M", "delta": f"All {len(pool)} shown", "tone": "neutral"},
            {"label": "Top xPts" if points_col_pool == "expected_pts" else "Top Pred", "value": f"{float(pd.to_numeric(pool[points_col_pool], errors='coerce').fillna(0).max()):.1f}", "delta": "Highest in filter", "tone": "positive"},
        ]
        render_stat_cards(pool_stats)

    tab_scatter, tab_bar, tab_compare, tab_table = st.tabs([     # short names: one line on a 360 px phone
        "Value", "Differentials", "Compare", "Table"
    ])

    with tab_scatter:
        plot_df = pool.copy()
        if plot_df.empty:
            st.info("No players match the current filters.")
        else:
            plot_df["xpts_val"] = plot_df.apply(lambda r: _xpts(r), axis=1)
            plot_df["value_index"] = plot_df["value_horizon"]
            # Safety: xPts x the start chance next GW (the one minutes figure); a missing one isn't ranked
            plot_df["start_next"] = pd.to_numeric(plot_df.apply(start_chance, axis=1), errors="coerce")
            plot_df["objective_score"] = (
                plot_df["value_index"] if mode == "Value"
                else plot_df["xpts_val"] if mode == "Ceiling"
                else plot_df["xpts_val"] * plot_df["start_next"]
            )
            if mode == "Safety" and (_left_out := safety_left_out_text(int(plot_df["start_next"].isna().sum()))):
                caption(_left_out)

            # Compute medians only on players with meaningful xPts (>0.5)
            # to avoid the reference lines being dragged to zero by
            # injured/unused players.
            active = plot_df[plot_df["xpts_val"] > 0.5]
            x_med = float(active["price"].median()) if not active.empty else float(plot_df["price"].median())
            y_med = float(active["xpts_val"].median()) if not active.empty else float(plot_df["xpts_val"].median())
            _med_of = "active players" if not active.empty else "all shown"    # the lines' set (audit A4-05)

            # Top picks (5 labels): players to buy, so not your own, and likely to start
            pick_pool = plot_df[~plot_df["player_id"].isin(data["my_player_ids"]) & plot_df["likely_starter"]]
            top_value = pick_pool.nlargest(5, "objective_score")

            fig = px.scatter(
                plot_df,
                x="price", y="xpts_val",
                color="position",
                # Uniform size — bubble area carries no extra info that
                # isn't already shown by color. value_index as size made
                # cheap players with any xPts look enormous, cluttering the chart.
                size_max=14,
                opacity=0.72,
                hover_name="player_name",
                hover_data={
                    "team_name": True,
                    "price": ":.1f",
                    "xpts_val": ":.1f",
                    "fixture_run_label": True,
                    "ownership": ":.1f",
                    "pts_horizon": ":.1f",
                    "value_index": ":.1f",
                },
                labels={"price": "Price (£M)", "xpts_val": "xPts", "pts_horizon": HORIZON_PTS,
                        "value_index": f"pts/£M ({PLAN_GWS} GWs)"},
                color_discrete_map=POSITION_COLOR_MAP,
            )

            # Reference lines — only meaningful because median is now
            # computed on active players only
            fig.add_hline(
                y=y_med, line_dash="dot", line_color=PLOTLY_ACCENT, line_width=1,
                annotation_text=f"Median xPts of {_med_of} ({y_med:.1f})", annotation_position="top left",
                annotation_font=dict(size=13, color=PLOTLY_ACCENT),
            )
            fig.add_vline(
                x=x_med, line_dash="dot", line_color=PLOTLY_ACCENT, line_width=1,
                annotation_text=f"Median price of {_med_of} (£{x_med:.1f}M)", annotation_position="top right",
                annotation_font=dict(size=13, color=PLOTLY_ACCENT),
            )

            # Top picks: diamonds, named on hover and in the cards under the chart (their names overlapped where
            # the picks cluster: layout check P2)
            fig.add_trace(go.Scatter(
                x=top_value["price"],
                y=top_value["xpts_val"],
                mode="markers",
                hovertext=top_value["player_name"],
                marker=dict(
                    size=14,
                    symbol="diamond",
                    color=_hex_to_rgba(PLOTLY_PRIMARY, 0.18),
                    line=dict(color=PLOTLY_PRIMARY, width=2),
                ),
                name="Top picks",
                hoverinfo="text",
            ))

            # Your squad: stars, named on hover (15 names on the chart overlapped on a phone: layout check P2)
            squad_pool = plot_df[plot_df["player_id"].isin(data["my_player_ids"])]
            if not squad_pool.empty:
                fig.add_trace(go.Scatter(
                    x=squad_pool["price"],
                    y=squad_pool["xpts_val"],
                    mode="markers",
                    marker=dict(
                        size=14,
                        color=PLOTLY_WARNING,
                        symbol="star",
                        line=dict(color="#ffffff", width=1),
                    ),
                    name="Your squad",
                    hovertext=squad_pool["player_name"],
                    hoverinfo="text",
                ))

            fig.update_layout(
                **PLOTLY_THEME,
                height=490,
                margin=dict(l=8, r=8, t=8, b=8),
                legend_title_text="",
                # above the chart, across it: at the side it took 40% of a phone's width (layout check P2)
                legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", font=dict(size=13)),
            )
            fig.update_xaxes(automargin=True)
            fig.update_yaxes(automargin=True)
            st.plotly_chart(
                fig, width="stretch", theme=None,
                config={"displayModeBar": "hover", "responsive": True, "scrollZoom": True},
            )

            # Quadrant explanation so the chart is self-explanatory
            caption(
                f"**Top-right** = expensive & high xPts · "
                f"**Top-left** = great value · "
                f"**Bottom-right** = expensive underperformers · "
                f"Reference lines use active-player medians only (xPts > 0.5). "
                f"⬦ = top 5 by {mode.lower()} · ★ = your squad · "
                f"Objective: **{mode}**. " + VALUE_HELP
            )

            render_section_header(f"Top Picks by {mode}")
            top_strip = top_value.sort_values("objective_score", ascending=False).head(6).copy()
            strip_cols = st.columns(3)
            for i, (_, row) in enumerate(top_strip.iterrows(), 1):
                with strip_cols[(i - 1) % len(strip_cols)]:
                    objective_label = (
                        f"{float(row.get('value_index', 0.0)):.1f} pts/£M"
                        if mode == "Value"
                        else f"{float(row.get('xpts_val', _xpts(row))):.1f} xPts"
                        if mode == "Ceiling"
                        else start_text(row.get("start_next"))
                    )
                    rank_tag = f"#{i}"
                    subtitle = f"{row['position']} | £{float(row['price']):.1f}M | {float(row.get('pts_horizon', 0.0)):.1f} pts in {PLAN_GWS} GWs{_price_tag(float(row.get('predicted_price_change', 0) or 0))}"
                    st.markdown(html_one_line(
                        f"""
                        <div class='fpl-card'>
                            <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:0.25rem;'>
                                <span class='xi-role'>{rank_tag}</span>
                                <span class='xi-role'>{_safe_text(objective_label)}</span>
                            </div>
                            {ui_html.identity_html(picture_of(row['player_id']), row['player_name'], row.get('team_name', ''), subtitle, LOGO_BY_CLUB.get(row.get('team_name', ''), ''))}
                            <div style='font-size:13px; color:var(--muted); margin-top:0.35rem;'>
                                Run: {_safe_text(row.get('fixture_run_label', '?'))}
                            </div>
                        </div>
                        """),
                        unsafe_allow_html=True,
                    )

            shortlist_cols = [
                "team_id", "player_name", "team_name", "position",
                "price", "xpts_val", "pts_horizon", "value_index", "fixture_run_label"
            ]
            shortlist = (
                top_value.sort_values("objective_score", ascending=False)[shortlist_cols]
                .pipe(lambda d: with_pictures(d, top_value.loc[d.index, "player_id"]))
                .rename(columns={
                    "player_name": "Player",
                    "team_name": "Team", "position": "Pos", "price": "£",
                    "xpts_val": "xPts", "pts_horizon": HORIZON_PTS, "value_index": "pts/£M", "fixture_run_label": "Run",
                })
            )
            with st.expander("View shortlist table"):
                show_table(
                    shortlist, width="stretch", hide_index=True,
                    column_config={
                        **PICTURE_CONFIG,
                        "£": st.column_config.NumberColumn(format="£%.1f"),
                        **ONE_DECIMAL_POINTS,
                    },
                )

    with tab_bar:
        # Differentials - low ownership, high predicted pts
        diffs = cached_differential_picks(others, bootstrap, top_n=15)
        if not diffs.empty:
            _dx = "pts_horizon" if "pts_horizon" in diffs.columns else "combined_score"
            fig = px.bar(
                diffs,
                x=_dx, y="player_name",
                orientation="h",
                color="position",
                hover_data=["team_name", "price",
                            "ownership_pct", "fixture_run_label"],
                color_discrete_map=POSITION_COLOR_MAP,
                labels={_dx: f"Projected points, next {len(tm.point_columns(enriched_df))} GWs", "player_name": ""},
            )
            fig.update_layout(**PLOTLY_THEME, height=450,
                      margin=dict(l=10, r=10, t=30, b=30))
            fig.update_yaxes(categoryorder="total ascending")
            st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": "hover", "responsive": True, "scrollZoom": True})
            caption(f"Projected points over the next {len(tm.point_columns(enriched_df))} GWs, for players owned by under "
                    f"{tm.DIFFERENTIAL_OWNERSHIP:.0f}% and likely to start (the app's one differential: the captain "
                    "card's too).")

    with tab_compare:
        st.markdown("Select two players to compare head-to-head:")
        all_names = sorted(enriched_df["player_name"].tolist())
        col1, col2 = st.columns(2)
        with col1:
            p1_name = st.selectbox("Player A", all_names, index=None, placeholder="Pick a player", key="p1")
        with col2:
            p2_name = st.selectbox("Player B", all_names, index=None, placeholder="Pick a player", key="p2")

        p1 = enriched_df[enriched_df["player_name"] == p1_name]
        p2 = enriched_df[enriched_df["player_name"] == p2_name]

        if p1_name and p2_name and p1_name == p2_name:
            st.info("Pick two different players.")
        elif not p1.empty and not p2.empty:
            p1 = p1.iloc[0]
            p2 = p2.iloc[0]

            id_col1, id_col2 = st.columns(2)
            with id_col1:
                p1_subtitle = f"£{p1['price']:.1f}M | {_xpts(p1):.1f} xPts"
                st.markdown(
                    f"<div class='fpl-card'>{ui_html.identity_html(picture_of(p1['player_id']), p1['player_name'], p1['team_name'], p1_subtitle, LOGO_BY_CLUB.get(p1['team_name'], ''))}</div>",
                    unsafe_allow_html=True,
                )
            with id_col2:
                p2_subtitle = f"£{p2['price']:.1f}M | {_xpts(p2):.1f} xPts"
                st.markdown(
                    f"<div class='fpl-card'>{ui_html.identity_html(picture_of(p2['player_id']), p2['player_name'], p2['team_name'], p2_subtitle, LOGO_BY_CLUB.get(p2['team_name'], ''))}</div>",
                    unsafe_allow_html=True,
                )

            # Side by side, each figure in its own units; ✓ marks the better one (tm.compare_players)
            _cmp_rows, _cmp_facts = tm.compare_players(p1, p2, PLAN_GWS)
            _mark = lambda r, side: r[side] + (" \u2713" if r["better"] == side else "")
            show_table(pd.DataFrame([{"": r["label"], p1_name: _mark(r, "a"), p2_name: _mark(r, "b")}
                                       for r in _cmp_rows]), hide_index=True, width="stretch")
            caption("\u2713 = better on that row: more points, a lower price, easier fixtures, fewer blanks. "
                       f"Avg fixture difficulty is over the next {FIXTURE_LOOKAHEAD} GWs' fixtures, blanks left out "
                       "(Blank GWs counts them).")

            # GW breakdown table
            gws = list(range(current_gw+1, current_gw+1+FIXTURE_LOOKAHEAD))
            gw_data = []
            for gw in gws:
                gw_data.append({
                    "GW": f"GW{gw}",
                    f"{p1_name} Opp":
                        p1.get(f"gw{gw}_opponent", "?"),
                    f"{p1_name} Diff":
                        p1.get(f"gw{gw}_difficulty", "?"),
                    f"{p2_name} Opp":
                        p2.get(f"gw{gw}_opponent", "?"),
                    f"{p2_name} Diff":
                        p2.get(f"gw{gw}_difficulty", "?"),
                })
            show_table(pd.DataFrame(gw_data), width="stretch",
                         hide_index=True)

            if _cmp_facts:
                render_decision_banner(title="Comparison", primary_action=_cmp_facts[0], reasons=_cmp_facts[1:])
            else:
                caption(f"{p1_name} and {p2_name} are level on points and points per £m over {PLAN_GWS} GWs.")

    with tab_table:
        disp_cols = ["team_id","player_name","team_name","position","price"]
        if "expected_pts" in pool.columns:
            disp_cols.append("expected_pts")
        disp_cols += ["pts_horizon","value_horizon","start_horizon",
                     "fixture_run_label","blank_gws","double_gws"]
        if "predicted_price_change" in pool.columns:
            disp_cols.append("predicted_price_change")
        _top1k_col = f"Top 1k GW{int(TOP1K['gw'])}" if TOP1K else None    # % of the top 1,000 who own him
        disp_pool = with_pictures(pool[disp_cols].assign(**(     # unrounded, one decimal: 99.8%, never cut to 99 (A4-04)
            {"top1k": pool["player_id"].map(lambda p: top1k.owned_pct(TOP1K, p))} if _top1k_col else {})),
            pool["player_id"]).rename(columns={
            "player_name":"Player","team_name":"Team","position":"Pos",
            "price":"£","expected_pts":"xPts","pts_horizon":HORIZON_PTS,
            "value_horizon":"pts/£M","start_horizon":"Starts","fixture_run_label":"Run",
            "blank_gws":"Blanks","double_gws":"DGWs","predicted_price_change":"Price Δ",
            **({"top1k": _top1k_col} if _top1k_col else {}),
        }).sort_values("xPts" if "expected_pts" in pool.columns else HORIZON_PTS, ascending=False)
        show_table(
            disp_pool, width="stretch", hide_index=True,
            column_config={
                **PICTURE_CONFIG,
                **ONE_DECIMAL_POINTS,
                "Starts": st.column_config.NumberColumn(format="percent", help=START_HELP.format(gw=f"each of the next {PLAN_GWS} GWs")),
                **({_top1k_col: st.column_config.NumberColumn(     # a number, so the column sorts by it
                    format="%.1f%%", help=f"The share of the top 1,000 managers who own him in GW{int(TOP1K['gw'])}")}
                   if _top1k_col else {}),
            },
            row_ids=pool.loc[disp_pool.index, "player_id"].astype(int).tolist(), on_row=open_player_page,   # his page
        )
        caption((FIXTURE_WINDOW_NOTE))



elif page == "Season Tracker" and not season_record.season_by_gw(
        transfer_info.get("gw_rows", []), season_record.counted_gws(bootstrap.get("events", []), fixtures_df)["last"]):
    st.info(season_record.NO_FINISHED_GW_LINE)     # no GW played yet: one plain line, no empty records

elif page == "Season Tracker":
    # The season so far, from FPL's own data (season_record: the rules; this page only renders): points and overall
    # rank by GW, the transfer record, the captain record, how accurate the projections have been and the Free Hit
    # record, then the team now. Display only: no projection or call changes here. A GW counts once all its matches
    # are played (the data job's rule), marked provisional until FPL finishes it (season_record.counted_gws).
    _counted = season_record.counted_gws(bootstrap.get("events", []), fixtures_df)
    _last_done, _provisional = _counted["last"], _counted["provisional"]
    # one rank everywhere: the latest GW's is the header's (FPL's entry, the same cached answer), past GWs their own
    _gw_rows = season_record.with_entry_rank(transfer_info.get("gw_rows", []), _entry_or_empty(int(team_id_input)),
                                             _last_done)
    _season = season_record.season_by_gw(_gw_rows, _last_done)
    _names = {e["id"]: e.get("web_name", str(e["id"])) for e in bootstrap.get("elements", [])}
    # Every played GW's points and the team's picks that GW, fetched in parallel: a finished GW's kept a day (it never
    # changes), a provisional one's 5 minutes
    _played = [r["gw"] for r in _season]
    _tr_record, _cap_weeks, _records_down = [], [], False
    try:
        _gw_pts = dict(zip(_played, _fetch_many(_gw_points, [(g, g not in _provisional) for g in _played])))
        _picks = dict(zip(_played, _fetch_many(_pick_answer, [(int(team_id_input), g, g not in _provisional,
                                                               team_refresh_n()) for g in _played])))
        _tr_record = season_record.transfer_record(transfer_info.get("transfers", []),
                                                   transfer_info.get("chips_played", []), _gw_pts,
                                                   transfer_info.get("hit_costs", {}), _last_done)
        _cap_weeks = [season_record.captain_week(g, _picks[g], _gw_pts[g]) for g in _played]
    except (requests.RequestException, KeyError, ValueError) as _e:
        logging.getLogger(__name__).warning(f"Season records unavailable: {_e}")
        _records_down = True

    # Team value (squad + bank) per GW, straight from entry/{id}/history/ (the team now, at the tab's foot).
    value_data = track_squad_value(transfer_info.get("value_history", [])) or {}
    history    = value_data.get("history", {})
    bank_history = value_data.get("bank_history", {})
    try:
        baseline_gw_num = int(value_data.get("baseline_gw", current_gw))
    except (TypeError, ValueError):
        baseline_gw_num = int(current_gw)
    try:
        current_value_num = float(value_data.get("current_value", 0.0))
    except (TypeError, ValueError):
        current_value_num = 0.0
    try:
        baseline_value_num = float(value_data.get("baseline_value", current_value_num))
    except (TypeError, ValueError):
        baseline_value_num = current_value_num
    try:
        total_change_num = float(value_data.get("total_change", current_value_num - baseline_value_num))
    except (TypeError, ValueError):
        total_change_num = current_value_num - baseline_value_num
    value_eff = float((current_value_num - baseline_value_num) / max(1.0, float(current_gw) - float(baseline_gw_num) + 1.0))

    tab_season, tab_market = st.tabs(["Season", "Market"])

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 1 — SEASON
    # ══════════════════════════════════════════════════════════════════════════
    with tab_season:
        # ── Points and overall rank, GW by GW (entry/{id}/history/) ──────────
        render_section_header("Your season")
        if _provisional:
            caption(season_record.provisional_text(_provisional))
        _now = _season[-1]
        _move = _now["rank_move"] or 0
        render_stat_cards([
            {"label": "Season points", "value": f"{_now['total']:,}", "delta": f"after GW{_now['gw']}, hits taken off",
             "tone": "neutral"},
            {"label": f"Overall rank after GW{_now['gw']}", "value": f"{_now['rank']:,}" if _now["rank"] else "\u2013",
             "delta": season_record.rank_move_text(_now["rank_move"]),
             "tone": "positive" if _move > 0 else "warning" if _move < 0 else "neutral"},
        ])
        # compact (a fixed height, scrolling): a table sized by Streamlit as it loads grew and pushed the page down
        render_insight_table(pd.DataFrame(season_record.season_rows(_season)), row_density="compact")
        caption(season_record.SEASON_NOTE)
        # Last 5 vs prior 5, from your finished GWs (entry/{id}/history/)
        _periods = last_vs_prior(_gw_rows, _last_done)
        if _periods:
            render_section_header(f"Last {PERIOD_GWS} GWs vs the {PERIOD_GWS} before")
            render_insight_table(pd.DataFrame([
                {"Period": f"GW{p['gws'][0]}\u2013{p['gws'][1]}", "Avg points": f"{p['avg_points']:.1f}",
                 "Hits": f"\u2212{p['hits']}" if p["hits"] else "0", "Avg on bench": f"{p['avg_bench']:.1f}",
                 "Overall rank": f"{p['rank_end']:,}" if p["rank_end"] else "\u2013",
                 "Rank change": season_record.rank_move_text(p["rank_change"])}
                for p in (_periods["last"], _periods["prior"])]))     # sized to its 2 rows
            caption("GWs whose matches have all been played, from FPL's own history. Avg points are FPL's GW points "
                    "before hits; Hits are the points paid for extra transfers in those GWs; Rank change is from the "
                    "GW before the period to its last GW.")

        # ── The transfer record: each transfer over the GWs the player in was yours ──
        render_section_header("Your transfers")
        if _records_down:
            caption(season_record.RECORDS_DOWN_LINE)
        elif not _tr_record:
            caption("No transfers yet this season (Free Hit transfers aside).")
        else:
            _tt = season_record.transfer_totals(_tr_record)
            render_stat_cards([
                {"label": "Transfers", "value": str(_tt["transfers"]),
                 "delta": f"net {ui_html.signed(_tt['net'], 0)} pts over their windows",
                 "tone": "positive" if _tt["net"] > 0 else "warning" if _tt["net"] < 0 else "neutral",
                 "help": season_record.TRANSFER_RECORD_HELP},
                {"label": "Hits", "value": f"\u2212{_tt['hit_pts']} pts" if _tt["hits"] else "No hits",
                 "delta": f"{_tt['hits_paid']} of {_tt['hits']} paid off" if _tt["hits"] else "this season",
                 "tone": "warning" if _tt["hits"] else "neutral", "help": season_record.HIT_HELP},
            ])
            render_insight_table(pd.DataFrame(season_record.transfer_rows(_tr_record, _names)), row_density="compact")
            caption("Out pts and In pts: each player's points over the window. Net: in minus out. Free Hit weeks "
                    "are left out.")

        # ── The captain record: the armband against the best pick in the XI, in hindsight ──
        render_section_header("Your captains")
        if _records_down:
            caption(season_record.RECORDS_DOWN_LINE)
        else:
            _ct = season_record.captain_totals(_cap_weeks)
            render_stat_cards([
                {"label": "Armband points", "value": str(_ct["armband_pts"]),
                 "delta": f"what your captains added over {_ct['weeks']} GWs", "tone": "neutral",
                 "help": season_record.CAPTAIN_RECORD_HELP},
                {"label": "Best pick", "value": f"{_ct['best_weeks']} of {_ct['weeks']} GWs",
                 "delta": f"{_ct['missed']} pts missed in hindsight", "tone": "neutral",
                 "help": season_record.CAPTAIN_RECORD_HELP},
            ])
            render_insight_table(pd.DataFrame(season_record.captain_rows(_cap_weeks, _names)), row_density="compact")
            caption("Points are each player's own, before the armband. Missed: what the armband would have added on "
                    "your best pick.")

        # ── How accurate the projections have been (tracking.py), in plain words ──
        render_section_header("How accurate the projections have been")
        _track_path = PRECOMPUTE_DIR / "model_tracking.csv"
        _track = pd.read_csv(_track_path) if _track_path.exists() else pd.DataFrame()
        if not _track.empty and "season" in _track.columns:   # this season only (GW numbers restart)
            _track = _track[_track["season"].astype(str) == str(_track["season"].astype(str).max())]
        _track_p4 = pd.DataFrame()
        if not _track.empty and "horizon" in _track.columns:   # GW+4 projections are tracked apart
            _track_p4 = _track[_track["horizon"] == 4]
            _track = _track[_track["horizon"] == 1]
        if _track.empty:
            st.info(
                "Nothing scored yet. The app saves its projections at each deadline and checks them against the "
                "real points once that GW has finished and FPL has confirmed the bonus. The first checked GW shows here."
            )
        else:
            _pos_order = ["Goalkeeper", "Defender", "Midfielder", "Forward"]
            _last_gw = int(_track.gw.max())
            _lt = _track[_track.gw == _last_gw].set_index("position").reindex(_pos_order).reset_index()
            st.markdown(_safe_text(ui_html.nowrap_units(season_record.accuracy_text(_last_gw, _lt.to_dict("records")))))
            # the chart's title as text above it: a chart's own title can't wrap, and a phone cut it (360-390 px)
            caption("How well the app ordered players, by GW (dashed: its usual)")
            _fig_tr = go.Figure()
            for _i, _pos in enumerate(_pos_order):
                _tp = _track[_track.position == _pos].sort_values("gw")
                if _tp.empty:
                    continue
                _col = px.colors.qualitative.Set2[_i % 8]
                _fig_tr.add_trace(go.Scatter(
                    x=[f"GW{int(g)}" for g in _tp.gw], y=_tp.rank_final, mode="lines+markers", name=_pos,
                    line=dict(color=_col, width=2.2),
                    hovertemplate=f"<b>{_pos}</b> %{{x}}<br>Order match %{{y:.2f}}<extra></extra>",
                ))
                _fig_tr.add_trace(go.Scatter(
                    x=[f"GW{int(g)}" for g in _tp.gw], y=_tp.two_season_avg, mode="lines", name=f"{_pos} usual",
                    line=dict(color=_col, width=1, dash="dash"), showlegend=False, hoverinfo="skip",
                ))
            _fig_tr.update_layout(
                **PLOTLY_THEME, height=320,
                yaxis_title="Order match (1 = perfect)", margin=dict(l=10, r=10, t=20, b=30),
                legend=dict(orientation="h", y=-0.2),
            )
            st.plotly_chart(_fig_tr, width="stretch", theme=None, config={"displayModeBar": False})
            show_table(pd.DataFrame({
                "Position": _lt.position,
                "Order match": _lt.rank_final.round(2),
                "Usual": _lt.two_season_avg,
                "Off by (pts)": _lt.mae_active.round(1),
                "Projected vs scored": _lt.pred_vs_actual.map(lambda v: "\u2013" if v != v else f"{v * 100:.0f}%"),
            }), hide_index=True, width="stretch")
            _flag_col = _track["flag_below_avg"].astype(bool) if "flag_below_avg" in _track.columns else False
            _flagged = sorted(_track[(_track.gw == _last_gw) & _flag_col].position)
            if _flagged:
                st.warning(
                    f"Below its usual order match for 3 GWs running: {', '.join(_flagged)}. One GW is noisy, so "
                    "treat this as a prompt to look, not proof something broke."
                )
            caption(f"GW{_last_gw} checked. Order match: how closely the app's order of players in each position "
                    "matched the order of their real points, for players with recent minutes (1 is a perfect order, "
                    "0 no better than chance). Usual: its average over the last two seasons. Off by: the average gap "
                    "between projected and real points. Projected vs scored: 100% is the right total.")
            if not _track_p4.empty:
                _p4 = _track_p4.groupby("position")["rank_final"].mean().reindex(_pos_order)
                _p4_avg = _track_p4.groupby("position")["two_season_avg"].first().reindex(_pos_order)
                caption(
                    f"Projections made 4 GWs ahead ({_track_p4['gw'].nunique()} GW checked), order match: "
                    + ", ".join(f"{p} {v:.2f} (usually {a:.2f})" for p, v, a in zip(_pos_order, _p4, _p4_avg) if v == v)
                    + f". These feed the {PLAN_GWS}-GW transfer gains."
                )

        # ── Free Hit record: each Free Hit you played, looked back on ─────────
        render_section_header("Free Hit record")
        _fh_played = sorted({int(c.get("event") or 0) for c in (transfer_info.get("chips_played") or [])
                             if c.get("name") == "freehit"})
        _fh_checked = {int(e["id"]) for e in bootstrap.get("events", []) if e.get("finished") and e.get("data_checked")}
        _fh_done = [g for g in _fh_played if g in _fh_checked]
        if not _fh_done:
            st.info("Your first Free Hit score appears here after you play one and that GW has finished.")
        else:
            _fh_season = fpl_season.season_of(bootstrap["events"])
            _fh_hist = {int(r["event"]): r for r in (cached_entry_history(team_id_input, team_refresh_n()).get("current") or [])}
            _fh_record, _fh_failed, _fh_unsaved = [], [], []
            for _g in _fh_done:
                _h = _fh_hist.get(_g) or {}
                _row = {"gw": _g, "yours": _h.get("points"), "review": None}
                _snap_path = PRECOMPUTE_DIR / "projections" / _fh_season / f"gw{_g}.csv"
                if not _snap_path.exists() or not _h:
                    _fh_unsaved.append(_g)
                else:
                    try:
                        _snap = pd.read_csv(_snap_path)
                        _row["review"] = chip_planner.free_hit_review(
                            _snap, chip_planner.prices_at(_cached_price_history(), _snap["generated_at"].iloc[0]),
                            (float(_h["value"]) + float(_h["bank"])) / 10.0, _g,
                            set(_cached_past_picks(team_id_input, _g - 1)), _cached_gw_live(_g))
                    except (requests.RequestException, KeyError, ValueError) as _e:
                        logging.getLogger(__name__).warning(f"Free Hit record GW{_g}: {_e}")
                        _fh_failed.append(_g)
                    if _row["review"] is None and _g not in _fh_failed:
                        _fh_unsaved.append(_g)
                _fh_record.append(_row)
            st.markdown(free_hit_record_html(_fh_record, chip_planner.FH_BACKTEST_PTS_PER_GW), unsafe_allow_html=True)
            caption("You: your points that GW. Suggested: the squad the app would have suggested, rebuilt from the "
                       "projections saved at the deadline with the prices then and your money. Your squad: the best XI "
                       "of the squad the Free Hit stood in for. Both scored with FPL's actual points, autosubs and the "
                       "vice-captain when the captain didn't play. Gain predicted: suggested minus your squad, as projected "
                       "at the deadline. Backtest: the app's Free Hit squad averaged "
                       f"{chip_planner.FH_BACKTEST_PTS_PER_GW:.1f} pts a GW over 47 past GWs.")
            if _fh_unsaved:
                caption("No saved projections or prices for " + ", ".join(f"GW{g}" for g in _fh_unsaved)
                           + " (they're saved from 2026/27 GW16 on), so only your score shows.")
            if _fh_failed:
                caption("FPL didn't answer for " + ", ".join(f"GW{g}" for g in _fh_failed) + ": try again later.")

        # ── The team now: its value, next GW's XI and the value trend ────────
        render_section_header("Your team now")
        # Value: one grid of stat cards (layout check S1, S3: Streamlit's metric cards stood beside these)
        render_stat_cards([
            {"label": "Team value", "value": f"\u00a3{current_value_num:.1f}M",
             "delta": f"incl. \u00a3{float(value_data.get('current_bank', 0.0)):.1f}M bank", "tone": "neutral"},
            {"label": "Starting value", "value": f"\u00a3{baseline_value_num:.1f}M", "delta": f"GW{baseline_gw_num}",
             "tone": "neutral"},
            {"label": "Total change", "value": ui_html.money_delta(total_change_num), "delta": f"since GW{baseline_gw_num}",
             "tone": "positive" if total_change_num >= 0 else "warning"},
            {"label": "Value growth a GW",     "value": f"{ui_html.money_delta(value_eff, 2)}",                    "delta": "Trend per gameweek",      "tone": "positive" if value_eff >= 0 else "danger"},
            {"label": "Money available",     "value": f"\u00a3{money_available:.1f}M",
             "delta": f"squad sells for \u00a3{squad_selling_value:.1f}M + bank \u00a3{float(bank_balance):.1f}M",
             "tone": "neutral",
             "help": "What you could spend on a Wildcard or Free Hit: the FPL selling prices of your 15 players "
                     "(purchase price plus half of any rise, rounded down to \u00a30.1M) plus the bank. "
                     "Team Value counts every player at today's price, so it is higher."
                     + ("" if transfer_info.get("selling_exact") else " Selling prices are approximate.")},
        ])
        if "expected_pts" in my_team.columns:
            # Best XI next GW (captain counted twice, autosubs) and an 80% range of its total, simulated from each
            # player's own low / expected / high projections (transfer_maths.xi_total_range).
            _xi_total, _r_lo, _r_hi = cached_xi_total(my_team)
            _xdelta = "Best XI, captain counted twice"
            if _r_lo is not None:
                _xdelta = f"likely {_r_lo:.0f}\u2013{_r_hi:.0f} \u00b7 best XI, captain x2"
            render_stat_cards([
                {"label": f"Starting XI xPts {AUTOSUB_LABEL}", "value": f"{_xi_total:.1f}", "delta": _xdelta,
                 "tone": "neutral",
                 "help": "Expected points next GW, captain counted twice: "
                         + autosub_help(xi_result, _xi_total) + " The range covers "
                         "about 8 GWs in 10, from each player's own low and high projections."},
            ])

        # Squad value trend chart
        if len(history) > 1:
            _gws_hist  = sorted(history.keys(), key=int)
            _vals_hist = [float(history[g]) for g in _gws_hist]
            _bank_hist = [float(bank_history.get(g, 0.0)) for g in _gws_hist]
            _fig_val   = go.Figure()
            _x_gws = [int(g) for g in _gws_hist]      # numbers, labelled "GW 5" by the axis (layout check S4)
            _fig_val.add_trace(go.Scatter(
                x=_x_gws,
                y=_vals_hist,
                mode="lines+markers",
                line=dict(color=PLOTLY_PRIMARY, width=2.5),
                marker=dict(size=8, color=PLOTLY_PRIMARY, line=dict(color=PLOTLY_SURFACE, width=1.5)),
                hovertemplate="<b>GW%{x}</b><br>Team value: \u00a3%{y:.1f}M<extra></extra>",
                name="Team value (squad + bank)",
            ))
            _fig_val.add_trace(go.Bar(
                x=_x_gws,
                y=_bank_hist,
                yaxis="y2",
                marker_color=_hex_to_rgba(PLOTLY_ACCENT, 0.35),
                hovertemplate="<b>GW%{x}</b><br>Bank: \u00a3%{y:.1f}M<extra></extra>",
                name="Bank",
            ))
            _fig_val.add_hline(
                y=baseline_value_num, line_dash="dash", line_color=PLOTLY_ACCENT,
                annotation_text=f"Baseline \u00a3{baseline_value_num:.1f}M",
                annotation_font=dict(color=PLOTLY_ACCENT),
            )
            render_section_header("Team value and bank by GW")
            _fig_val.update_layout(
                **PLOTLY_THEME, height=CHART_PX,
                yaxis_title="Team value (\u00a3M)",
                yaxis_range=[min(_vals_hist) - 0.5, max(_vals_hist) + 0.5],
                # axis titles get the room they need (S5: cut at 1440 px), the legend sits above the chart (S6: the
                # card's foot was cut on a phone)
                # the bank's axis says its unit on its numbers (its title was cut at a phone's edge); the legend names it
                yaxis2=dict(overlaying="y", side="right", showgrid=False, automargin=True, tickprefix="\u00a3",
                            ticksuffix="M", range=[0, max(max(_bank_hist), 1.0) * 3]),
                legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
                margin=dict(l=8, r=8, t=36, b=8),
            )
            _fig_val.update_xaxes(tickprefix="GW", tickmode="auto", nticks=CHART_TICKS, automargin=True,
                                  range=[min(_x_gws) - CHART_X_PAD, max(_x_gws) + CHART_X_PAD])
            _fig_val.update_yaxes(automargin=True)
            st.plotly_chart(_fig_val, width="stretch", theme=None, config={"displayModeBar": "hover", "responsive": True, "scrollZoom": True})
        else:
            st.info("The value trend appears once your team has played two gameweeks.")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 2 — MARKET
    # ══════════════════════════════════════════════════════════════════════════
    with tab_market:
        # Price risers / fallers
        if "predicted_price_change" in enriched_df.columns:
            _movers_df = enriched_df.copy()
            _movers_df["predicted_price_change"] = pd.to_numeric(
                _movers_df["predicted_price_change"], errors="coerce"
            ).fillna(0.0)
            _top_risers  = _movers_df[_movers_df["predicted_price_change"] > 0].nlargest(8, "predicted_price_change").copy()
            _top_fallers = _movers_df[_movers_df["predicted_price_change"] < 0].nsmallest(8, "predicted_price_change").copy()

            if not _top_risers.empty or not _top_fallers.empty:
                _fig_mov = make_subplots(rows=1, cols=2,
                    subplot_titles=("Top Predicted Risers", "Top Predicted Fallers"),
                    horizontal_spacing=0.12)
                if not _top_risers.empty:
                    _fig_mov.add_trace(go.Bar(
                        x=_top_risers["predicted_price_change"], y=_top_risers["player_name"],
                        orientation="h", marker_color=PLOTLY_PRIMARY,
                        hovertemplate="<b>%{y}</b><br>%{x:+.2f}M<extra></extra>", name="Risers",
                    ), row=1, col=1)
                if not _top_fallers.empty:
                    _fig_mov.add_trace(go.Bar(
                        x=_top_fallers["predicted_price_change"], y=_top_fallers["player_name"],
                        orientation="h", marker_color=PLOTLY_DANGER,
                        hovertemplate="<b>%{y}</b><br>%{x:+.2f}M<extra></extra>", name="Fallers",
                    ), row=1, col=2)
                _fig_mov.update_layout(**PLOTLY_THEME, height=360, showlegend=False, margin=dict(l=10,r=10,t=46,b=24))
                _fig_mov.update_xaxes(title_text="Price change (\u00a3M)", row=1, col=1)
                _fig_mov.update_xaxes(title_text="Price change (\u00a3M)", row=1, col=2)
                _fig_mov.update_yaxes(autorange="reversed", row=1, col=1)
                _fig_mov.update_yaxes(autorange="reversed", row=1, col=2)
                st.plotly_chart(_fig_mov, width="stretch", theme=None, config={"displayModeBar": "hover", "responsive": True, "scrollZoom": True})
                render_stat_cards([
                    {"label": "Strongest Rise",
                     "value": f"{_top_risers.iloc[0]['player_name']} {ui_html.money_delta(float(_top_risers.iloc[0]['predicted_price_change']), 2)}" if not _top_risers.empty else "None",
                     "delta": "Highest upside in market price trend", "tone": "positive"},
                    {"label": "Strongest Fall",
                     "value": f"{_top_fallers.iloc[0]['player_name']} {ui_html.money_delta(float(_top_fallers.iloc[0]['predicted_price_change']), 2)}" if not _top_fallers.empty else "None",
                     "delta": "Highest downside in market price trend", "tone": "danger" if not _top_fallers.empty else "neutral"},
                ])
            else:
                caption("No meaningful price movement signals detected this GW.")
            st.divider()

        # Ownership scatter
        if "player_id" in enriched_df.columns:
            _own_df = enriched_df.copy()
            _own_df["ownership_pct"] = _own_df["player_id"].astype("Int64").map(ownership_map).fillna(0.0).astype(float)
            _own_df["xpts_val"]      = _own_df.apply(lambda r: _xpts(r), axis=1).astype(float)
            _own_df["in_squad"]      = _own_df["player_id"].astype("Int64").isin(set(data["my_player_ids"]))

            _pool_own_avg  = float(_own_df["ownership_pct"].mean()) if not _own_df.empty else 0.0
            _squad_slice   = _own_df[_own_df["in_squad"]]
            _squad_own_avg = float(_squad_slice["ownership_pct"].mean()) if not _squad_slice.empty else 0.0
            _squad_xpts_avg = float(_squad_slice["xpts_val"].mean()) if not _squad_slice.empty else 0.0
            _diff_count    = int(
                ((_squad_slice["ownership_pct"] < tm.DIFFERENTIAL_OWNERSHIP)
                 & (_squad_slice["xpts_val"] >= _squad_slice["xpts_val"].median())).sum()
            ) if not _squad_slice.empty else 0

            render_stat_cards([
                {"label": "Avg Ownership (Squad)",  "value": f"{_pct(_squad_own_avg)}",  "delta": f"Pool avg {_pct(_pool_own_avg)}",        "tone": "positive" if _squad_own_avg < _pool_own_avg else "neutral"},
                {"label": "Squad Differentials",    "value": str(_diff_count),           "delta": f"Owned by under {tm.DIFFERENTIAL_OWNERSHIP:.0f}% with above-median xPts",   "tone": "positive" if _diff_count >= 3 else "warning"},
                {"label": "Squad Avg xPts",         "value": f"{_squad_xpts_avg:.2f}",   "delta": "Ownership-adjusted squad profile",    "tone": "neutral"},
            ])

            _own_plot = _own_df.nlargest(min(220, len(_own_df)), "xpts_val").copy()
            _fig_own  = px.scatter(
                _own_plot, x="ownership_pct", y="xpts_val", color="in_squad",
                hover_name="player_name",
                hover_data={"team_name": True, "position": True, "ownership_pct": ":.1f", "xpts_val": ":.2f"},
                labels={"ownership_pct": "Ownership %", "xpts_val": "xPts", "in_squad": "In your squad"},
                color_discrete_map={True: PLOTLY_PRIMARY, False: PLOTLY_ACCENT},
                opacity=0.78,
            )
            _fig_own.add_vline(x=_squad_own_avg, line_dash="dot", line_color=PLOTLY_PRIMARY,
                               annotation_text="Squad avg", annotation_position="top right")
            _fig_own.add_vline(x=_pool_own_avg,  line_dash="dot", line_color=PLOTLY_ACCENT,
                               annotation_text="Pool avg",  annotation_position="top left")
            _fig_own.update_layout(**PLOTLY_THEME, height=390, margin=dict(l=10,r=10,t=26,b=30))
            st.plotly_chart(_fig_own, width="stretch", theme=None, config={"displayModeBar": "hover", "responsive": True, "scrollZoom": True})
        else:
            caption("Ownership positioning unavailable (`player_id` missing).")

        st.divider()

        # Market Watchlist
        render_section_header("Market Watchlist")
        if {"player_id", "player_name"}.issubset(enriched_df.columns):
            _wl = enriched_df.copy()
            _wl["ownership_pct"]          = _wl["player_id"].astype("Int64").map(ownership_map).fillna(0.0).astype(float)
            _wl["xpts_val"]               = _wl.apply(lambda r: _xpts(r), axis=1).astype(float)
            _wl["predicted_price_change"] = (pd.to_numeric(_wl["predicted_price_change"], errors="coerce").fillna(0.0)
                                             if "predicted_price_change" in _wl.columns else 0.0)
            _wl["in_squad"]               = _wl["player_id"].astype("Int64").isin(set(data["my_player_ids"]))
            _sq_med   = float(_wl[_wl["in_squad"]]["xpts_val"].median()) if _wl["in_squad"].any() else 0.0
            _pool_q75 = float(_wl["xpts_val"].quantile(0.75)) if not _wl.empty else 0.0

            if not SHOW_PRICE_PREDICTIONS:   # no price-based watch lists until Price watch (B3)
                _wl = _wl.assign(predicted_price_change=0.0)
            _sell_w  = _wl[(_wl["in_squad"]) & (_wl["predicted_price_change"] <= -0.10) & (_wl["xpts_val"] <= _sq_med)].sort_values(["predicted_price_change","xpts_val"], ascending=[True,True]).head(6)
            _buy_w   = _wl[(~_wl["in_squad"]) & (_wl["predicted_price_change"] >= 0.10)  & (_wl["xpts_val"] >= _pool_q75)].sort_values(["xpts_val","predicted_price_change"], ascending=[False,False]).head(6)
            _shield  = _wl[(~_wl["in_squad"]) & (_wl["ownership_pct"] >= 35.0)           & (_wl["xpts_val"] >= _pool_q75)].sort_values(["ownership_pct","xpts_val"], ascending=[False,False]).head(6)

            render_stat_cards(([
                {"label": "Sell Watch",    "value": str(len(_sell_w)), "delta": "Owned · fall risk + low xPts",           "tone": "warning" if len(_sell_w) > 0 else "neutral"},
                {"label": "Buy Watch",     "value": str(len(_buy_w)),  "delta": "Not-owned · rise momentum + strong xPts","tone": "positive" if len(_buy_w) > 0 else "neutral"},
            ] if SHOW_PRICE_PREDICTIONS else []) + [
                {"label": "Shield Picks",  "value": str(len(_shield)), "delta": "High-owned EO threats outside squad",     "tone": "warning" if len(_shield) >= 2 else "neutral"},
            ])

            _wl_rename = {"player_name":"Player","position":"Pos","team_name":"Team","xpts_val":"xPts","predicted_price_change":"Price \u0394","ownership_pct":"Owned%"}
            _wl_cfg    = {"xPts": st.column_config.NumberColumn(format="%.2f"), "Price \u0394": st.column_config.NumberColumn(format="%+.2f"), "Owned%": st.column_config.NumberColumn(format="%.1f")}
            _wl_cols   = ["player_name","position","team_name","xpts_val","predicted_price_change","ownership_pct"]

            if SHOW_PRICE_PREDICTIONS:
                _ww1, _ww2 = st.columns(2)
                with _ww1:
                    st.markdown("**Sell Watch (Owned)**")
                    if _sell_w.empty:
                        caption("No immediate sell-pressure flags.")
                    else:
                        show_table(_sell_w[_wl_cols].rename(columns=_wl_rename), width="stretch", hide_index=True, column_config=_wl_cfg)
                with _ww2:
                    st.markdown("**Buy Watch (Not Owned)**")
                    if _buy_w.empty:
                        caption("No high-conviction buy candidates.")
                    else:
                        show_table(_buy_w[_wl_cols].rename(columns=_wl_rename), width="stretch", hide_index=True, column_config=_wl_cfg)

            if not _shield.empty:
                with st.expander("Effective Ownership Shield (High-owned threats outside your squad)", expanded=False):
                    _sh_cols = ["player_name","position","team_name","xpts_val","ownership_pct"]
                    _sh_rename = {"player_name":"Player","position":"Pos","team_name":"Team","xpts_val":"xPts","ownership_pct":"Owned%"}
                    _sh_cfg  = {"xPts": st.column_config.NumberColumn(format="%.2f"), "Owned%": st.column_config.NumberColumn(format="%.1f")}
                    show_table(_shield[_sh_cols].rename(columns=_sh_rename), width="stretch", hide_index=True, column_config=_sh_cfg)


elif page == "Settings":
    with st.container(key="fl_settings"):
        render_settings_page(MONEY_AVAILABLE_MD)

elif page == "More":
    render_more_page()

elif page == "News":
    render_news_view()

elif page == "Player":
    PLAYER_PICTURE_PX = 64       # the player page's photo: larger than the details panel's 44, as it heads the page
    # The player page (overnight 21 Dec, step 6): his season so far, his next PLAYER_WEEKS GWs with start chances and
    # the model's parts of next GW's number. Opened from a player's details on Home (?view=player&player=ID); any
    # player can be picked here (the captain when none is asked for). Display only.
    _pool = pd.concat([my_team, others], ignore_index=True).drop_duplicates("player_id")
    _ids = _pool.sort_values("player_name", key=lambda c: c.astype(str).str.lower())["player_id"].astype(int).tolist()
    _asked = str(st.query_params.get("player") or "").strip()
    _pid = int(_asked) if _asked.isdigit() else None
    _club = dict(zip(_pool["player_id"].astype(int), pd.to_numeric(_pool["team_id"], errors="coerce")))
    _unknown = bool(_asked) and _pid not in set(_ids) and bool(_ids)
    if not _unknown and _pid not in set(_ids):
        _cap_row = xi_result.get("captain") if xi_result else None
        _pid = int(_cap_row["player_id"]) if _cap_row is not None and int(_cap_row["player_id"]) in set(_ids) \
            else (_ids[0] if _ids else None)
    if _unknown:
        # a link with a player who isn't in today's data (A6-03): say so; nobody else is shown in his place
        st.info(f"No player \u201c{ui_html.link_word(_asked)}\u201d in today's data. "
                "Pick one below.")
        with st.container(key="fl_player_pick"):     # its full height held while it loads (floodlit.CSS)
            _choice = st.selectbox("Player", _ids, index=None, placeholder="Pick a player", key="fl_pick_player_none",
                                   format_func=lambda p: f"{PLAYER_NAMES.get(p, p)} ({team_short_map.get(_club.get(p), '')})")
        if _choice is not None:
            st.query_params["player"] = str(_choice)
            st.rerun()
    elif _pid is None:
        st.info("No players in today's data.")
    else:
        with st.container(key="fl_player_pick"):     # its full height held while it loads (floodlit.CSS)
            _choice = st.selectbox("Player", _ids, index=_ids.index(_pid), key=f"fl_pick_player_{_pid}",
                                   format_func=lambda p: f"{PLAYER_NAMES.get(p, p)} ({team_short_map.get(_club.get(p), '')})")
        if _choice != _pid:
            st.query_params["player"] = str(_choice)
            st.rerun()
        _row = player_row(_pid)
        _elem = next((e for e in bootstrap.get("elements", []) if int(e["id"]) == _pid), {})
        _club_name = str(_row.get("team_name", ""))
        _sub = (f"{_row.get('position', '')} \u00b7 \u00a3{float(_row.get('price', 0) or 0):.1f}M \u00b7 "
                f"{ui_html.start_text(start_chance(_row))}")
        _flag = ui_html.fpl_flag_text(chance_map.get(_pid))
        st.markdown(f"<div class='fpl-card fl-card'>{ui_html.identity_html(picture_of(_pid, PLAYER_PICTURE_PX), PLAYER_NAMES.get(_pid, str(_row['player_name'])), _club_name, _sub, LOGO_BY_CLUB.get(_club_name, ''))}"
                    + (f"<div class='fl-small'><span class='fl-warn'>{_safe_text(_flag)}</span> {_safe_text(news_map.get(_pid) or '')}</div>" if _flag else "")
                    + (f"<div class='fl-small'>{_safe_text(top1k.page_line(TOP1K, _pid))}</div>" if TOP1K else "")
                    + "</div>", unsafe_allow_html=True)
        st.markdown(ui_html.season_stats_html(player_view.season_stats(_elem)), unsafe_allow_html=True)
        _gws = list(range(NEXT_GW, NEXT_GW + player_view.PLAYER_WEEKS))
        _fx = team_view.next_fixtures(_fixtures_records(), int(_row.get("team_id") or 0), _gws, team_short_map)
        _weeks = [{"GW": g, "Opponent": team_view.fixture_text(_fx[g]), "xPts": f"{week_points(_row, g):.1f}",
                   "Starts": ui_html.start_text(start_chance(_row, g)).removeprefix("Starts ")} for g in _gws]
        st.markdown(f"<div class='fl-card-title'>Next {player_view.PLAYER_WEEKS} GWs</div>"
                    + ui_html.week_plan_html(_weeks, ui_html.PLAYER_WEEK_FIELDS), unsafe_allow_html=True)
        _details = _fixture_details(str(FIXTURE_DETAILS_PATH),
                                    FIXTURE_DETAILS_PATH.stat().st_mtime if FIXTURE_DETAILS_PATH.exists() else 0.0)
        st.markdown(ui_html.why_number_html(player_view.why_number(_details, _pid, NEXT_GW, week_points(_row, NEXT_GW)),
                                            team_short_map, NEXT_GW,
                                            ui_html.NO_GAME if not _fx[NEXT_GW] else ui_html.DETAILS_MISSING),
                    unsafe_allow_html=True)

elif page == "AI Analyst":
    # The analyst answers from the app's figures, FPL's news and the collected news facts (fpl_phase7_analyst),
    # naming a source and time for each fact. Shown under More only with a key (app_nav.more_items).
    if not ANALYST_AVAILABLE:
        logging.getLogger(__name__).warning(f"AI Analyst unavailable: {ANALYST_ERROR}")
        st.info("The AI Analyst isn't available right now.")
        _stop()
    st.session_state.setdefault("analyst_messages", [])
    st.session_state.setdefault("analyst_asked", 0)

    # Alerts first, before any question
    _alerts = generate_proactive_alerts(my_team, xi_result, news_map, chance_map, chip_info,
                                        get_deadline_status(bootstrap, current_gw), current_gw)
    if _alerts:
        st.markdown(ui_html.alerts_html(_alerts[:5]), unsafe_allow_html=True)
    if not analyst_status().get("llm_ready", False):
        st.info("The AI Analyst is off: it needs an AI key (GROQ_API_KEY) in the app's secrets.")
        _stop()

    # The conversation: each answer with the sources it used and their times
    for _msg in st.session_state["analyst_messages"]:
        with st.chat_message(_msg["role"]):
            st.markdown(_msg["content"])
            if _msg.get("sources"):
                st.markdown(ui_html.sources_html(_msg["sources"]), unsafe_allow_html=True)

    _left = session_questions_left(st.session_state["analyst_asked"])
    _quick_q = None
    with st.container(key="fl_quick_questions"):
        _qq_cols = st.columns(3)
        for _qi, _q in enumerate(QUICK_QUESTIONS):
            if _qq_cols[_qi % 3].button(_q, width="stretch", key=f"qq_{_qi}", disabled=_left <= 0):
                _quick_q = _q
    st.markdown(ui_html.questions_left_html(_left, SESSION_QUESTIONS), unsafe_allow_html=True)
    if st.session_state["analyst_messages"] and st.button("Clear the conversation", key="clear_chat"):
        st.session_state["analyst_messages"] = []
        st.rerun()
    st.markdown("<style>.main .block-container{padding-bottom:8rem!important;}</style>",   # room for the input
                unsafe_allow_html=True)

    _user_input = st.chat_input("Ask about your squad, transfers, captain, injuries...", disabled=_left <= 0)
    _question = _quick_q or _user_input or st.session_state.pop("_pending_ai_question", None)
    if _question and _left > 0:
        st.session_state["analyst_messages"].append({"role": "user", "content": _question})
        st.session_state["analyst_messages"] = st.session_state["analyst_messages"][-30:]
        _history = [{"role": m["role"], "content": m["content"]} for m in st.session_state["analyst_messages"][:-1]]
        # the same plan, calls and figures as Home and the Transfer Planner (made here if no page made it yet)
        week_plan, chip_plan = week_plan_and_chips(chip_plan, compute=True)
        # the Transfers page's plan cards (transfer_view.plan_cards): the AI quotes the page's own figures
        _calls, _plan_cards = {}, transfer_view.plan_cards(week_plan, PLAYER_NAMES)
        # the planned Free Hit's squad in whichever week the plan plays it (audit A7-04): the same list as Chips
        _free_hit, _fh_pick = None, None
        try:
            _free_hit, _fh_pick = analyst_free_hit(week_plan, chip_plan)
        except Exception:
            logging.getLogger(__name__).exception("The Free Hit squad for the analyst failed")
        _fh_week = (_free_hit or {}).get("gw")
        # the plan week by week (the Transfers page's table) and the squad that plays each GW, for its blanks and
        # doubles: the plan's squad, the Free Hit list in its week
        _plan = planner.best_plan(week_plan) if week_plan else None
        _pool = pd.concat([my_team, others], ignore_index=True).drop_duplicates("player_id").set_index("player_id")
        _plan_weeks = planner.week_rows(_plan, PLAYER_NAMES) if _plan is not None else None
        _playing = ([(w.gw, _fh_pick.squad if w.chip == "Free Hit" and _fh_pick is not None and w.gw == _fh_week
                      else _pool.loc[[p for p in w.squad if p in _pool.index]].reset_index()) for w in _plan.weeks]
                    if _plan is not None else [(NEXT_GW, my_team)])
        try:
            _trec, _treasons = transfer_decision(free_transfers, chip_plan, week_plan, PLAYER_NAMES)
            _first = planner.best_plan(week_plan).first if week_plan else None
            # Home's captain: in a Free Hit or Wildcard week the squad that plays picks him (playing_xi)
            _cap_xi, _cap_squad = playing_xi(week_plan)
            _cap_xi = _cap_xi or xi_result
            _cap, _vc = _cap_xi.get("captain"), _cap_xi.get("vice_captain")
            _calls = {"transfer": _trec,
                      "move": planner.first_week_line(week_plan, PLAYER_NAMES) if week_plan else "",
                      "why": _treasons[0] if _treasons else "", "note": planner.BACKUP_NOTE if ON_BACKUP_MODEL else "",
                      "move_ids": [x for move in (_first.moves if _first else []) for x in move],
                      # Home's captain line (captain_gap): the armband's expected gain, not the captain score
                      "captain": (f"{_cap['player_name']} ({_xpts(_cap):.2f} xPts in GW{NEXT_GW})"
                                  + (f": {captain_gap(_cap_xi)[0]}" if captain_gap(_cap_xi)[0] else ""))
                                 if _cap is not None else "",
                      "vice": str(_vc["player_name"]) if _vc is not None else "",
                      "captain_squad": _cap_squad}
        except Exception:
            logging.getLogger(__name__).exception("Transfer numbers for the analyst failed")
        with st.spinner("Asking the analyst..."):
            try:
                _result = run_analyst(
                    question=_question, my_team=my_team, enriched_df=enriched_df, xi_result=xi_result,
                    bank_balance=bank_balance, free_transfers=free_transfers, available_chips=available_chips,
                    current_gw=current_gw, chance_map=chance_map, bootstrap=bootstrap, chat_history=_history,
                    plan_cards=_plan_cards, free_hit=_free_hit, calls=_calls,
                    chip_plan=build_chips_context(chip_plan, len(_plan.weeks) if _plan is not None else planner.HORIZON,
                                                  dict(zip(_pool["player_name"].astype(str),
                                                           pd.to_numeric(_pool["team_id"], errors="coerce")
                                                           .map(team_short_map)))),
                    plan_weeks=_plan_weeks, playing=_playing,
                    news_data=NEWS, team_id=int(team_id_input or 0), odds_data=load_odds(),
                    data_version=(f"{(snapshot_meta or {}).get('created_at', '')}|{NEWS.get('updated')}"
                                  f"|{load_odds().get('fetched_at')}"),
                    data_time=(runtime_freshness["created_at"].strftime("%d %b %H:%M UTC") if runtime_freshness else ""))
            except (KeyError, ValueError, TypeError, AttributeError, IndexError):
                logging.getLogger(__name__).exception("Analyst failed")
                _result = {"answer": "The AI couldn't answer just now \u2013 try again in a minute", "sources": [],
                           "busy": True}
        if not _result.get("busy"):
            st.session_state["analyst_asked"] += 1     # a busy or failed answer doesn't count
        st.session_state["analyst_messages"].append(
            {"role": "assistant", "content": _result["answer"], "sources": _result.get("sources") or []})
        st.rerun()

    caption("Answers come from the app's figures and the news collected in the last 7 days, each fact with "
            "its source and time. Check before the deadline.")


# every page's foot: the app's name, and the data status (Home gives it under the deadline)
st.markdown(ui_html.foot_html(app_nav.APP_NAME, None if section == "home" else data_as_of), unsafe_allow_html=True)
draw_bottom_bar()         # on a session's first run, once the page is drawn

