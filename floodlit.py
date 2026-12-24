"""Concept A, "Floodlit": the app's one look, defined once (step B, 20 Dec 2026).

The colours are CSS variables (--fl-*); every page style uses them. The same look on phone and
laptop; only the layout changes below PHONE_MAX_PX (the bottom tab bar, the compact header).
"""
from __future__ import annotations

import re

# Colours (the design brief's values)
PAGE = "#0F1B33"            # page background
CARD = "#17284D"            # cards
BORDER = "#2B3D66"          # borders
BORDER_DASHED = "#3A4E7C"   # dashed borders
TEXT = "#F3F6FB"            # text
TEXT_2 = "#A9B6CF"          # secondary text
ACCENT = "#FFD45C"          # accent (buttons, the active tab)
ACCENT_HOVER = "#FFE48F"    # accent on hover
ON_ACCENT = "#0F1B33"       # text on the accent
WARN_DOT = "#FF9F5A"        # a warning's dot
WARN_TEXT = "#FFB98A"       # a warning's words
GLOW = ("radial-gradient(55% 38% at 6% -6%, rgba(255,236,170,0.20), transparent 72%), "
        "radial-gradient(55% 38% at 94% -6%, rgba(255,236,170,0.14), transparent 72%)")
FONT = "Archivo, 'Helvetica Neue', Arial, sans-serif"   # Archivo comes from .streamlit/config.toml
# FPL's fixture difficulty colours (fantasy.premierleague.com's fixture ticker), 1 easiest to 5 hardest:
# (cell, text on it). Band 4 is a little darker than FPL's #FF1751, whose white text measured 3.82:1; #E8003A, the
# same red, gives 4.68:1 (the rule is 4.5:1: audit A11-03, batch 4). Every pair is at least 4.5:1 (tests/test_batch4.py).
FDR_COLOURS = {1: ("#375523", "#FFFFFF"), 2: ("#01FC7A", "#0F1B33"), 3: ("#E7E7E7", "#0F1B33"),
               4: ("#E8003A", "#FFFFFF"), 5: ("#80072D", "#FFFFFF")}

PHONE_MAX_PX = 639          # the phone layout: under 640 px wide
TOPBAR_LABELS_PX = 1180     # the top bar shows its tabs' names from this width (narrower: icons; one line either way)
# the brand in full wherever it fits beside the tabs and the header (measured 21 Dec in Chromium with a 20-character
# team name and the longest figures line, "GW38 123 pts · GW38 projected 123.4 · Rank 12.3M"):
TOPBAR_BRAND_PX = 770       # without the AI Analyst's tab: "FPL" from TOPBAR_META_PX (the figures show) to here
TOPBAR_FPL_AI_PX = 680      # with it: "FPL" below this, where the team's name needs the room
TOPBAR_NO_BRAND_AI_PX = 740  # no brand from TOPBAR_META_PX to here, where even "FPL" leaves the figures too little
TOPBAR_BRAND_AI_PX = 820    # and "FPL" from there to here
# the top bar's tabs with their names (measured in Chromium at 16 px; WebKit's are a little narrower)
TAB_WIDTHS_PX = {"home": 87, "transfers": 112, "chips": 86, "players": 98, "season": 99,
                 "analyst": 117}   # each tab with its name (measured), the AI Analyst's when its key is set
TAB_WIDTH_CSS = "".join(f"  .st-key-fl_nav_{k} {{ min-width: {v}px; }}\n" for k, v in TAB_WIDTHS_PX.items())
TOPBAR_META_PX = 700        # and the team's points and rank under its name from this width
TAB_PAD_PX = 6              # a named tab's padding each side (10 before: the full name and header need the room)
GEAR_KEY = "settings"       # Settings' gear after the team's name (app_nav.LAPTOP_GEAR)
GEAR_ICON_PX = 20           # the gear's size, as the tabs' icons
GEAR_SVG = ("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><path d='M19.14 12.94c.04"
            "-.3.06-.61.06-.94 0-.32-.02-.64-.07-.94l2.03-1.58c.18-.14.23-.41.12-.61l-1.92-3.32c-.12-.22-.37-.29-.59-.22l-2"
            ".39.96c-.5-.38-1.03-.7-1.62-.94l-.36-2.54c-.04-.24-.24-.41-.48-.41h-3.84c-.24 0-.43.17-.47.41l-.36 2.54c-.59.24"
            "-1.13.57-1.62.94l-2.39-.96c-.22-.08-.47 0-.59.22L2.74 8.87c-.12.21-.08.47.12.61l2.03 1.58c-.05.3-.09.63-.09.94s"
            ".02.64.07.94l-2.03 1.58c-.18.14-.23.41-.12.61l1.92 3.32c.12.22.37.29.59.22l2.39-.96c.5.38 1.03.7 1.62.94l.36 "
            "2.54c.05.24.24.41.48.41h3.84c.24 0 .44-.17.47-.41l.36-2.54c.59-.24 1.13-.56 1.62-.94l2.39.96c.22.08.47 0 .59-"
            ".22l1.92-3.32c.12-.22.07-.47-.12-.61l-2.01-1.58zM12 15.6c-1.98 0-3.6-1.62-3.6-3.6s1.62-3.6 3.6-3.6 3.6 1.62 3.6"
            " 3.6-1.62 3.6-3.6 3.6z'/></svg>")   # Material Icons' "settings" (Apache 2.0), as Streamlit's icon draws it
HDR_FULL_RANK_PX = 329      # the header's room (left of the gear) for its figures with the rank in full: the longest
                            # line, "GW38 123 pts · GW38 projected 123.4 · Rank 12,345,678", measured 329 px; less: '1.94M'
TAP_PX = 44                 # every control at least 44 px tall
SLIDER_KNOB_PX = 12         # Streamlit's own slider knob (its value label is placed for this size)
BAR_PX = 60                 # the top bar's height (laptop: the 44 px tabs; phone: the team's name over its points)
BAR_GAP_PX = 12             # space under the top bar
BOTTOM_BAR_PX = 56          # the phone's tab bar: its 56 px tabs (plus 4 px above and the safe area below)
SAFE_MIN_PX = 8             # space under the phone's tab bar when the browser reports no safe area
PHONE_FOOT_PX = 112         # space at a phone page's foot: its last lines stay above the tab bar
CLOUD_BADGE_PX = 46         # Streamlit Community Cloud's badge and the owner's avatar: 46 px high, fixed at the foot of
                            # the page, over the app (measured on the live app, 22 Dec: 360-430 px wide)
PITCH_TILE_PX = 108         # a pitch tile: the 32 px shirt and three lines of label (name, fixture and points, start)
PITCH_TILE_PHONE_PX = 116   # on a phone a name can take two lines
SELECT_PX = 72              # a select box with its label (measured)
INPUT_PX = 68               # a text or number box, or a slider, with its label (measured)
INPUT_TWO_LINE_PX = 88      # a number box whose label takes two lines on a phone (measured)
RADIO_PHONE_PX = 116        # Fixtures' two-option radio on a phone, its options 44 px tall (measured 23 Dec, Chromium
                            # 390: 96 before batch 4's 44 px radios)
CHIP_GAP_PX = 6             # Fixtures' team list on a phone: between its 44 px chips (team_chips_css)
CHIPS_LABEL_PX = 28         # and its label above the box,
CHIPS_BUTTONS_PX = 26       # its clear and open buttons' row under the chips, with the box's border (measured 23 Dec,
                            # 360-430 px)
KPI_MIN_PX = 150            # a stat card's narrowest width: four fit 720 px (a tablet), two a phone
SETTINGS_MAX_PX = 560       # Settings' column on a laptop: its boxes at a readable width
LINK_PX = 48                # a page link's slot in a card: the 44 px link and its 4 px margin (measured)
TOP_TABLE_PX = 397          # a top-projections table: its header and 10 rows, Streamlit's own height for them (measured)
PLAN_CARD_PX = 240          # a Transfers plan card's narrowest width: four fit a laptop's row, one a phone's
CONTENT_MAX_PX = 1200       # laptop content at most 1200 px wide, centred (the design brief)
SIDE_PX = 24                # space beside the content on a laptop or tablet
PHONE_SIDE_PX = 20          # and on a phone (the design brief's 20 px phone padding)
STREAMLIT_TOP_PX = 96       # Streamlit's own space above the page's first element (6rem), kept (layout check A1)
STREAMLIT_BOX_PX = 736      # Streamlit's centred main box (46rem), which the page's block sits in
STREAMLIT_SIDE_PX = 16      # and its padding each side (1rem)
STREAMLIT_GAP_PX = 16       # Streamlit's space between a block's elements (1rem)
MARKDOWN_PULL_PX = 16       # Streamlit's markdown block has margin-bottom: -16px (it trims a paragraph's margin)
PLAYER_PICK_PX = 72         # the player page's picker, its label and box (measured 72 px from 360 to 1366 px)
ROW_GAP_PX = 8              # between a phone table's row cards (.fl-row's margin)
STAT_MIN_PX = 132           # a Money card figure's width: '£103.3M' at 22 px (about 110 px) plus room
RISE_MS = 600               # cards rise in over 600 ms (none under reduce-motion)
FPL_SLOW_S = 6              # Home's placeholder says FPL is slow when the team's data is still loading after this long


def theme_tokens() -> dict:
    """The app's dark token names (fpl_dashboard.get_theme_tokens) on the Floodlit colours."""
    return {"name": "dark", "bg": PAGE, "bg_alt": PAGE, "surface": CARD, "surface_soft": CARD, "panel": BORDER,
            "sidebar": PAGE, "sidebar_2": PAGE, "primary": ACCENT, "accent": TEXT_2, "warning": WARN_TEXT,
            "danger": WARN_TEXT, "text": TEXT, "muted": TEXT_2, "line": BORDER, "line_strong": BORDER_DASHED,
            "shadow": "none", "input_bg": PAGE, "input_text": TEXT, "chip_bg": "rgba(255,212,92,0.10)",
            "topbar_bg": "rgba(15,27,51,0.92)"}


def plotly_layout() -> dict:
    """Plotly layout defaults in the Floodlit colours and font."""
    axis = dict(gridcolor=BORDER, linecolor=BORDER, tickcolor=TEXT_2, zerolinecolor=BORDER,
                tickfont=dict(color=TEXT_2, size=13), title=dict(font=dict(color=TEXT_2, size=13)))
    return dict(paper_bgcolor=CARD, plot_bgcolor=CARD, font=dict(family=FONT, color=TEXT, size=13),
                xaxis=axis, yaxis=axis, colorway=[ACCENT, TEXT_2, WARN_DOT, TEXT, BORDER_DASHED, ACCENT_HOVER],
                transition=dict(duration=0))     # the keys the pages' charts don't set themselves


CSS = f"""<style>
:root {{
  --fl-page: {PAGE}; --fl-card: {CARD}; --fl-border: {BORDER}; --fl-dashed: {BORDER_DASHED};
  --fl-text: {TEXT}; --fl-text-2: {TEXT_2}; --fl-accent: {ACCENT}; --fl-accent-hover: {ACCENT_HOVER};
  --fl-on-accent: {ON_ACCENT}; --fl-warn-dot: {WARN_DOT}; --fl-warn: {WARN_TEXT}; --fl-font: {FONT};
  /* the names the pages already use, on the Floodlit colours */
  --bg: var(--fl-page); --surface: var(--fl-card); --surface-soft: var(--fl-card); --primary: var(--fl-accent);
  --accent: var(--fl-text-2); --warning: var(--fl-warn); --danger: var(--fl-warn); --text: var(--fl-text);
  --muted: var(--fl-text-2); --line: var(--fl-border); --shadow: none;
}}
html, body, .stApp, [data-testid="stAppViewContainer"] {{
  background: {GLOW}, var(--fl-page) !important; background-attachment: fixed !important;
  color: var(--fl-text) !important; font-family: var(--fl-font) !important;
}}
.stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button, .stApp span:not([data-testid="stIconMaterial"]),
.stApp div, .stApp td, .stApp th, .stApp a {{ font-family: var(--fl-font); }}
[data-testid="stIconMaterial"] {{ font-family: "Material Symbols Rounded" !important; }}
/* blocks that only carry CSS take no room */
[data-testid="stElementContainer"]:has([data-testid="stMarkdownContainer"] > style:only-child) {{ display: none !important; }}
header[data-testid="stHeader"], [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
[data-testid="stExpandSidebarButton"] {{ display: none !important; }}
/* the content at most CONTENT_MAX_PX wide, centred. Streamlit draws its main box and the block in it in the centred
   layout (736 px, 96 px down) before this CSS arrives, and on a first visit the CSS waits for Streamlit's raw-HTML
   chunk; the box and the block stay exactly there and each element in the block is widened, so the block never
   moves (layout check A1: Chrome counts a block that moves, even with nothing visible in it yet; the wide layout
   moved the box 315 px on a laptop). 50% - half the content's width centres it in the block, centred in the window.
   The page starts in Streamlit's own place, STREAMLIT_TOP_PX down; the bars lie over the space above it. */
[data-testid="stMainBlockContainer"] {{ padding-bottom: 48px !important; }}
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {{ position: relative; }}
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > *, .fl-wide {{ max-width: none !important;
  width: min({CONTENT_MAX_PX - 2 * SIDE_PX}px, calc(100vw - {2 * SIDE_PX}px)) !important;
  margin-left: calc(50% - min({CONTENT_MAX_PX // 2 - SIDE_PX}px, calc(50vw - {SIDE_PX}px))) !important; }}
/* the page's top slot (this CSS, and Home's title and placeholder) and the bars' slot: Streamlit holds both at 1 px
   (st.container(height=1)) until this CSS applies, so nothing shows unstyled on a first visit, while this CSS waits
   for Streamlit's raw-HTML chunk. The top slot then grows where Streamlit put it (it never moves; on the other pages
   it holds only this CSS and goes); the bars' slot goes over the space above the page, out of its flow */
[data-testid="stLayoutWrapper"]:has(> .st-key-fl_top) {{ flex: 0 0 auto !important; height: auto !important; }}
/* the top slot keeps Streamlit's own place and width; what's in it is widened from inside its HTML (.fl-wide),
   which is drawn new once this CSS applies, so nothing there moves either */
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:has(> .st-key-fl_top) {{
  width: 100% !important; margin-left: 0 !important; }}
[data-testid="stLayoutWrapper"]:has(> .st-key-fl_top):not(:has(.fl-title, .fl-wait-wrap, .st-key-entry_gate_card, .fl-notice)) {{
  display: none !important; }}
.st-key-fl_top {{ overflow: visible !important; }}
[data-testid="stLayoutWrapper"]:has(> .st-key-fl_bars) {{ position: absolute !important; top: -{STREAMLIT_TOP_PX}px; left: 0;
  height: auto !important; z-index: 999980; }}
/* type: page title 32/38 800, card titles 15/22 600, big numbers 22/28 800, body 16/22, labels 13/18 */
.stApp h1, .fl-title {{ font-size: 32px !important; line-height: 38px !important; font-weight: 800 !important;
  font-stretch: 118%; letter-spacing: 0 !important; color: var(--fl-text) !important; margin: 0 0 4px !important; padding: 0 !important; }}
.stApp h2, .stApp h3 {{ font-weight: 700 !important; font-stretch: 112%; color: var(--fl-text) !important; letter-spacing: 0 !important; }}
.stApp h2 {{ font-size: 22px !important; line-height: 28px !important; }}
.stApp h3 {{ font-size: 16px !important; line-height: 22px !important; }}
.stApp p, .stApp li {{ font-size: 16px; line-height: 22px; color: var(--fl-text); }}
.kpi-label, .section-header, .fl-card-title {{ font-size: 15px !important; line-height: 22px !important; font-weight: 600 !important;
  letter-spacing: 0 !important; text-transform: none !important; color: var(--fl-text-2) !important; font-family: var(--fl-font) !important; }}
.kpi-value, .fl-big {{ font-size: 22px !important; line-height: 28px !important; font-weight: 800 !important; font-stretch: 112%;
  color: var(--fl-text) !important; font-family: var(--fl-font) !important; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p, .fl-small {{ font-size: 13px !important; line-height: 18px !important; color: var(--fl-text-2) !important; }}
.stApp a {{ color: var(--fl-accent); }}
.stApp a:hover {{ color: var(--fl-accent-hover); }}
/* shapes: main cards 28 px, smaller 20 and 14 px, pills fully rounded */
.fpl-card, .rec-box, .transfer-card, [data-testid="stMetric"], .fl-card {{
  background: var(--fl-card) !important; border: 1px solid var(--fl-border) !important; border-radius: 20px !important;
  box-shadow: none !important; animation: fl-rise {RISE_MS}ms cubic-bezier(.2,.7,.2,1) both; }}
.rec-box, .fl-card-main {{ border-radius: 28px !important; padding: 20px 22px !important; }}
.kpi-block, .home-risk-line, .xi-tile {{ border-radius: 14px !important; }}
.fl-pill, .xi-role, .badge-ok, .badge-med, .badge-low {{ border-radius: 999px !important; }}
.xi-role {{ white-space: nowrap; }}
[data-testid="stExpander"] details {{ background: var(--fl-card) !important; border: 1px solid var(--fl-border) !important; border-radius: 20px !important; }}
[data-testid="stExpander"] summary {{ min-height: {TAP_PX}px; }}
[data-testid="stExpander"] summary p {{ font-size: 16px !important; font-weight: 600; }}
/* no text cut off: the old one-line and two-line clamps are gone */
.home-decision-value, .home-decision-sub {{ white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
  -webkit-line-clamp: unset !important; display: block !important; }}
.home-decision-card {{ min-height: 0 !important; }}
/* controls: at least 44 px; the accent with dark text on it */
.stButton button, .stDownloadButton button, .stFormSubmitButton button, .stLinkButton a,
[data-baseweb="select"] > div, .stTextInput input, .stNumberInput input, [role="tab"], [data-testid="stPageLink"] a,
[data-testid="stSegmentedControl"] button, [data-baseweb="button-group"] button {{ min-height: {TAP_PX}px !important; }}
.stButton button, .stLinkButton a, .stDownloadButton button {{ border-radius: 999px !important; font-weight: 700 !important; }}
.stButton button[kind="primary"], .stButton button[data-testid="stBaseButton-primary"], .stLinkButton a[data-testid="stBaseLinkButton-primary"],
.stFormSubmitButton button {{ background: var(--fl-accent) !important; color: var(--fl-on-accent) !important; border: 1px solid var(--fl-accent) !important; }}
.stButton button[kind="primary"] *, .stButton button[data-testid="stBaseButton-primary"] *, .stLinkButton a[data-testid="stBaseLinkButton-primary"] *,
.stFormSubmitButton button * {{ color: var(--fl-on-accent) !important; }}
.stButton button[kind="primary"]:hover, .stButton button[data-testid="stBaseButton-primary"]:hover {{ background: var(--fl-accent-hover) !important; }}
.stButton button[kind="secondary"], .stButton button[data-testid="stBaseButton-secondary"], .stLinkButton a[data-testid="stBaseLinkButton-secondary"] {{
  background: var(--fl-card) !important; color: var(--fl-text) !important; border: 1px solid var(--fl-border) !important; }}
[role="tab"] p {{ font-size: 16px !important; font-weight: 600; }}
[role="tab"][aria-selected="true"] p {{ color: var(--fl-accent) !important; }}
[data-baseweb="tab-highlight"] {{ background: var(--fl-accent) !important; }}
[data-testid="stSegmentedControl"] button[aria-checked="true"], [data-baseweb="button-group"] button[kind="segmented_controlActive"],
button[data-testid="stBaseButton-segmented_controlActive"] {{ background: var(--fl-accent) !important; color: var(--fl-on-accent) !important; border-color: var(--fl-accent) !important; }}
button[data-testid="stBaseButton-segmented_controlActive"] * {{ color: var(--fl-on-accent) !important; }}
button[data-testid="stBaseButton-segmented_control"] {{ background: var(--fl-card) !important; color: var(--fl-text) !important; border-color: var(--fl-border) !important; }}
[data-testid="stSegmentedControl"] button, button[data-testid^="stBaseButton-segmented_control"] {{ padding: 0 18px !important; }}
[data-testid="stSegmentedControl"] button p, button[data-testid^="stBaseButton-segmented_control"] p {{ font-size: 16px !important; font-weight: 600; }}
/* Home (step C): the deadline, the call cards, the pitch, Worth a look and Money */
.fl-deadline {{ font-size: 16px; line-height: 22px; color: var(--fl-text); font-weight: 600; margin: 0 0 2px; }}
.home-decision-card {{ border-radius: 28px !important; padding: 18px 20px !important; }}
.home-decision-card .kpi-label {{ margin-bottom: 2px; }}
.home-decision-card .home-decision-value {{ font-size: 22px !important; line-height: 28px !important; font-weight: 800 !important;
  font-stretch: 112%; color: var(--fl-text) !important; }}
.home-decision-card .home-decision-sub {{ font-size: 16px !important; line-height: 22px !important; color: var(--fl-text-2) !important; margin-top: 6px; }}
.fl-moves {{ display: flex; flex-direction: column; gap: 8px; margin-top: 12px; }}
.fl-move {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
.fl-side {{ display: inline-flex; align-items: center; gap: 8px; min-width: 0; }}
.fl-side-text {{ display: inline-flex; flex-direction: column; }}
.fl-tag {{ font-size: 13px; line-height: 18px; color: var(--fl-text-2); font-weight: 700; }}
.fl-pname {{ font-size: 16px; line-height: 22px; font-weight: 700; color: var(--fl-text); }}
.fl-arrow {{ font-size: 16px; color: var(--fl-accent); padding: 0 4px; }}
.fl-hit {{ align-self: flex-start; padding: 2px 12px; border: 1px solid var(--fl-warn-dot); color: var(--fl-warn); font-size: 13px; font-weight: 700; }}
[class*="st-key-fl_home_"] [data-testid="stPageLink"] a, .st-key-fl_tp_call [data-testid="stPageLink"] a {{
  padding: 0 12px !important; border-radius: 999px !important; }}
[class*="st-key-fl_home_"] [data-testid="stPageLink"] a p, .st-key-fl_tp_call [data-testid="stPageLink"] a p {{
  color: var(--fl-accent) !important; font-weight: 700 !important; }}
.fl-card-title {{ margin: 8px 0 6px; }}
/* Home's three calls: the card is the keyed container, so its link sits inside it (layout check H5) */
.st-key-fl_home_transfer, .st-key-fl_home_captain, .st-key-fl_home_chip, .st-key-fl_tp_call, .st-key-fl_tp_focus {{
  background: var(--fl-card); border: 1px solid var(--fl-border); border-radius: 28px; padding: 18px 20px 10px !important;
  gap: 4px !important; animation: fl-rise {RISE_MS}ms cubic-bezier(.2,.7,.2,1) both; }}
.st-key-fl_home_transfer .home-decision-card, .st-key-fl_home_captain .home-decision-card,
.st-key-fl_home_chip .home-decision-card, .st-key-fl_tp_call .home-decision-card {{ background: none !important; border: 0 !important; border-radius: 0 !important;
  padding: 0 !important; animation: none !important; }}
.st-key-fl_home_transfer [data-testid="stPageLink"], .st-key-fl_home_chip [data-testid="stPageLink"],
.st-key-fl_tp_call [data-testid="stPageLink"] {{ margin-left: -12px; }}
/* Home: two columns (laptop: transfer card and pitch | captain, chip, Worth a look, Money). On the page the pitch comes
   last (Tab reaches the three calls first: audit A11-05), so a grid places the blocks: the right column spans the
   transfer card's row, the pitch's and a flexible third row, which alone takes any height it has over the other two
   (a spanning block otherwise grows every row it spans: a gap under the transfer card at 768 px) */
@media (min-width: {PHONE_MAX_PX + 1}px) {{
  .st-key-fl_home_grid {{ display: grid !important;      /* Streamlit's own 2:1 columns' widths, a 16 px gap */
    grid-template-columns: minmax(0, calc(200% / 3 - 8px)) minmax(0, calc(100% / 3 - 8px));
    grid-template-rows: auto auto 1fr; column-gap: 16px !important; row-gap: 0 !important; align-items: start; }}
  .st-key-fl_home_grid > div:has(> .st-key-fl_home_lead) {{ grid-column: 1; grid-row: 1; margin-bottom: 16px; }}
  .st-key-fl_home_grid > div:has(> .st-key-fl_home_right) {{ grid-column: 2; grid-row: 1 / 4; }}
  .st-key-fl_home_grid > div:has(> .st-key-fl_home_left) {{ grid-column: 1; grid-row: 2; }}
}}
.st-key-fl_home_right, .st-key-fl_home_left {{ gap: 16px !important; }}
/* Why this captain: its button at the captain card's top right, adding no height to the closed card */
.st-key-fl_home_captain {{ position: relative; }}
.st-key-fl_home_captain .st-key-fl_why_cap_btn {{ position: absolute !important; top: 10px; right: 12px; z-index: 2;
  width: auto !important; }}
.st-key-fl_home_captain .kpi-label {{ padding-right: 96px; }}
.fl-why-caps {{ display: grid; gap: 10px; margin: 6px 0 {4 + MARKDOWN_PULL_PX}px; }}   /* the card's last block: room for the pull */
.fl-why-cap {{ border-top: 1px solid var(--fl-border); padding-top: 8px; }}
/* the player page: its picker keeps its full height while it loads, so the cards below don't move (layout shift) */
.st-key-fl_player_pick {{ min-height: {PLAYER_PICK_PX}px; }}
/* a player's details on the pitch: Close at the panel's top right (layout check H3) */
.st-key-fl_details {{ position: relative; gap: 8px !important; margin: 4px 0 8px; }}
.st-key-fl_details [class*="st-key-fl_close_"] {{ position: absolute !important; top: 14px; right: 14px; z-index: 2; width: auto !important; }}
.st-key-fl_details .fl-details {{ margin: 0 0 {MARKDOWN_PULL_PX}px !important; }}   /* room for the pull: Plan a transfer sat on the card's edge */
.st-key-fl_details .fl-details-head {{ padding-right: 112px; }}
@media (max-width: {PHONE_MAX_PX}px) {{
  .st-key-fl_home_transfer, .st-key-fl_home_captain, .st-key-fl_home_chip, .st-key-fl_tp_call, .st-key-fl_tp_focus {{
    padding: 14px 16px 6px !important; }}
  .fl-move-text {{ display: none !important; }}       /* the Out -> In rows say the same */
  .fl-wide-only {{ display: none !important; }}       /* a call card's extra (ui_html.CardLine): the three calls fit */
  .fl-moves {{ margin-top: 8px; gap: 6px; }}
  /* the three calls first, in order, then the pitch and the rest: the columns' boxes step aside */
  .st-key-fl_home_grid > div:has(> .st-key-fl_home_lead), .st-key-fl_home_lead,
  .st-key-fl_home_grid > div:has(> .st-key-fl_home_right), .st-key-fl_home_right,
  .st-key-fl_home_grid > div:has(> .st-key-fl_home_left), .st-key-fl_home_left {{ display: contents !important; }}
  .st-key-fl_home_grid div:has(> .st-key-fl_home_transfer) {{ order: 1; }}
  .st-key-fl_home_grid div:has(> .st-key-fl_home_captain) {{ order: 2; }}
  .st-key-fl_home_grid div:has(> .st-key-fl_home_chip) {{ order: 3; }}
  .st-key-fl_home_grid div:has(> .st-key-fl_home_team) {{ order: 4; }}
  .st-key-fl_home_grid div:has(> .st-key-fl_home_side) {{ order: 5; }}
}}
/* the Money card: two figures a row when they fit, else one (layout check H2: it overflowed at 768 px) */
.fl-stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax({STAT_MIN_PX}px, 1fr)); gap: 12px; margin-top: 8px; }}
.fl-stat {{ min-width: 0; }}
.fl-list {{ list-style: none; margin: 6px 0 0; padding: 0; }}
.fl-list li {{ font-size: 16px; line-height: 22px; color: var(--fl-text); margin: 0 0 8px; }}
.fl-dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 999px; background: var(--fl-warn-dot); margin-right: 8px; }}
.fl-warn {{ color: var(--fl-warn); font-weight: 700; }}
.fl-details {{ border: 1px solid var(--fl-accent) !important; margin: 4px 0 8px; }}
.fl-details-head {{ display: flex; align-items: center; gap: 12px; }}
.fl-pname-big {{ font-size: 22px; line-height: 28px; font-weight: 700; color: var(--fl-text); }}
.fl-line {{ font-size: 16px; line-height: 22px; margin-top: 8px; color: var(--fl-text); }}
.fl-cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 8px; }}
.fl-fdr {{ color: var(--fl-text-2); font-size: 13px; }}
/* the pitch: one row per line, never wrapping; each player a real button with his shirt */
[class*="st-key-fl_pitch_"] {{ flex-wrap: nowrap !important; justify-content: center !important; gap: 8px !important;
  align-items: stretch !important;
  background: var(--fl-card); border: 1px dashed var(--fl-dashed); border-radius: 20px; padding: 6px 4px !important; margin-bottom: 6px; }}
[class*="st-key-fl_pitch_"] > div {{ flex: 1 1 0 !important; min-width: 0 !important; max-width: 132px !important; width: auto !important; }}
/* every tile in a row as tall as the tallest, and that height from the first paint (before its label is drawn):
   layout check H7, A1 */
[class*="st-key-fl_pl_"] {{ min-height: {PITCH_TILE_PX}px; }}
[class*="st-key-fl_pl_"] .stButton, [class*="st-key-fl_pl_"] .stButton > div {{ height: 100%; }}
[class*="st-key-fl_pl_"] button {{ width: 100% !important; height: 100% !important; min-height: {PITCH_TILE_PX}px !important;
  padding: 40px 2px 6px !important; border-radius: 14px !important; white-space: pre-line !important; align-items: flex-start !important; justify-content: center !important; }}
@media (max-width: {PHONE_MAX_PX}px) {{
  [class*="st-key-fl_pl_"], [class*="st-key-fl_pl_"] button {{ min-height: {PITCH_TILE_PHONE_PX}px !important; }}
}}
[class*="st-key-fl_pl_"] button[kind="primary"], [class*="st-key-fl_pl_"] button[data-testid="stBaseButton-primary"] {{
  outline: 3px solid var(--fl-accent) !important; outline-offset: -3px; }}
[class*="st-key-fl_pitch_"] [class*="st-key-fl_pl_"] button[data-testid="stBaseButton-primary"] *,
[class*="st-key-fl_pitch_"] [class*="st-key-fl_pl_"] button[kind="primary"] * {{ color: var(--fl-text) !important; }}
[class*="st-key-fl_pl_"] button p {{ font-size: 13px !important; line-height: 16px !important; font-weight: 600 !important;
  white-space: pre-line !important; overflow-wrap: anywhere; font-stretch: 85%; text-align: center; }}
[class*="st-key-fl_pl_"] button strong {{ font-size: 15px; line-height: 18px; font-weight: 700; }}
/* the placeholder while the plan is made: the three cards, empty, shimmering (still under reduce-motion) */
.fl-wait-wrap {{ display: grid; gap: 12px; margin: 8px 0 12px; }}
.fl-skel {{ height: 22px; border-radius: 999px; margin-top: 10px; background: linear-gradient(90deg, var(--fl-border) 25%, var(--fl-dashed) 50%, var(--fl-border) 75%);
  background-size: 200% 100%; animation: fl-shimmer 1.4s linear infinite; }}
.fl-skel-short {{ width: 60%; }}
/* "FPL is slow to answer" in Home's placeholder: its room kept from the start, shown FPL_SLOW_S on (ui_html.plan_wait_html) */
.fl-slow {{ visibility: hidden; animation: fl-appear 0s linear {FPL_SLOW_S}s forwards; }}
.fl-slow.fl-slow-done {{ animation: none !important; }}      /* FPL has answered: the room stays, the words don't show */
@keyframes fl-appear {{ to {{ visibility: visible; }} }}
@keyframes fl-shimmer {{ from {{ background-position: 200% 0; }} to {{ background-position: -200% 0; }} }}
/* tables: Streamlit's grid on laptops; the same rows as stacked cards on phones (show_table) */
.fl-rows {{ display: none; }}
.fl-row {{ background: var(--fl-card); border: 1px solid var(--fl-border); border-radius: 14px; padding: 10px 14px; margin: 0 0 {ROW_GAP_PX}px; }}
/* rows that open a player's page (show_table's on_row): on a phone, a button the card's size lies over each card */
[class*="st-key-fl_rowlink_"] {{ display: none !important; margin-bottom: {ROW_GAP_PX - STREAMLIT_GAP_PX}px; }}   /* as close as other rows */
[class*="st-key-fl_rowlink_"] .fl-row {{ margin: 0 0 {MARKDOWN_PULL_PX}px; }}   /* the card fills its box: the pull */
[class*="st-key-fl_rowlink_"] [class*="st-key-fl_rowbtn_"] {{ position: absolute !important; inset: 0; z-index: 2;
  width: auto !important; margin: 0 !important; }}
[class*="st-key-fl_rowlink_"] [class*="st-key-fl_rowbtn_"] button {{ position: absolute !important; inset: 0;
  width: 100% !important; height: 100% !important; opacity: 0; cursor: pointer; }}   /* past Streamlit's wrappers */
.fl-row .fl-row-title {{ font-weight: 700; font-size: 16px; line-height: 22px; color: var(--fl-text); }}
.fl-row .fl-kv {{ display: inline-block; max-width: 100%; margin: 4px 16px 0 0; font-size: 13px; line-height: 18px;
  color: var(--fl-text); overflow-wrap: anywhere; }}
/* tab rows on one line, the underline under the selected tab (layout check A4): the names are short enough for a
   360 px phone; a longer row scrolls sideways inside itself rather than wrapping, which misplaces the underline */
[data-baseweb="tab-list"] {{ flex-wrap: nowrap !important; overflow-x: auto !important; scrollbar-width: none; gap: 20px !important; }}
[data-baseweb="tab-list"]::-webkit-scrollbar {{ display: none; }}
[data-baseweb="tab-list"] [role="tab"] {{ flex: 0 0 auto; padding: 0 !important; min-width: {TAP_PX}px; justify-content: center; }}
@media (max-width: {PHONE_MAX_PX}px) {{ [data-baseweb="tab-list"] {{ gap: 16px !important; }} }}
/* labelled inputs keep their height while Streamlit loads them (its placeholder is 44 px), so nothing under them
   moves on a first visit (layout check A1). Heights measured: a select or slider with its label 68-72 px, a radio
   of two long options on a phone 96 px, a number box whose label takes two lines on a phone 88 px. */
.st-key-fp_preset, .st-key-fp_sort, [class*="st-key-fp_teams_"], .st-key-fixture_compare_teams, .st-key-uc_fh_gw {{
  min-height: {SELECT_PX}px; }}
.st-key-fp_gws, .st-key-cfg_team_id_text, .st-key-cfg_bank_override, .st-key-cfg_free_transfers {{ min-height: {INPUT_PX}px; }}
@media (max-width: {PHONE_MAX_PX}px) {{
  .st-key-cfg_bank_override, .st-key-cfg_free_transfers {{ min-height: {INPUT_TWO_LINE_PX}px; }}
  .st-key-fp_rate_for {{ min-height: {RADIO_PHONE_PX}px; }}
  /* a radio's options and a switch at least 44 px tall on a phone (audit A11-02: 22-24 px) */
  .stRadio [role="radiogroup"] label, .stCheckbox label {{ min-height: {TAP_PX}px; align-items: center !important; }}
  /* Fixtures' team list (audit A11-02): its chips 44 px tall, two a row across the whole box (its clear and open
     buttons on a row of their own under them), the space for typing a 44 px cell after them. Every row's height is
     known, so team_chips_css holds the list's full height before it draws: 44 px chips that wrap as their names
     allow grew the list after it drew (layout shift 0.118 at 360, batch 4) */
  [class*="st-key-fp_teams_"] [data-baseweb="select"] > div {{ flex-wrap: wrap !important; }}
  [class*="st-key-fp_teams_"] [data-baseweb="select"] > div > div:first-child {{ flex: 1 1 100% !important;
    display: grid !important; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: {CHIP_GAP_PX}px; align-items: stretch; }}
  [class*="st-key-fp_teams_"] [data-baseweb="select"] > div > div:first-child > * {{ min-height: {TAP_PX}px; }}
  [class*="st-key-fp_teams_"] [data-baseweb="select"] > div > div:last-child {{ margin-left: auto; }}
  [class*="st-key-fp_teams_"] [data-baseweb="tag"] {{ margin: 0 !important; max-width: none !important; }}
}}
/* stat cards (ui_html.stat_cards_html): one grid, as many a row as fit, none alone when all fit (P3) */
.fl-kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax({KPI_MIN_PX}px, 1fr)); gap: 12px; margin: 4px 0 12px; }}
.fl-kpis .kpi-block {{ background: var(--fl-card); border: 1px solid var(--fl-border); border-radius: 14px; padding: 12px 16px;
  min-width: 0; text-align: left; }}
.fl-kpis .kpi-value {{ overflow-wrap: anywhere; }}
.fl-kpis .kpi-delta {{ font-size: 13px; line-height: 18px; color: var(--fl-text-2); }}
/* Transfers (step D): Plan a transfer's replacements, the plan cards, close calls and why this transfer */
/* the not-started and FPL-down tables at their final height while Streamlit loads them (layout check A1) */
.st-key-fl_top_proj [class*="st-key-fl_wide_"] {{ min-height: {TOP_TABLE_PX}px; }}
/* a card's link at its final height while Streamlit loads it (its placeholder is taller: layout check A1) */
.st-key-fl_tp_call > [data-testid="stElementContainer"]:last-child:not(:first-child),
.st-key-fl_home_chip > [data-testid="stElementContainer"]:last-child:not(:first-child) {{ height: {LINK_PX}px;
  margin: 0 !important; }}   /* Streamlit adds -6 px margins only once the link has drawn: none, from the start */
.st-key-fl_tp_focus {{ padding-bottom: 14px !important; gap: 12px !important; }}
.st-key-fl_tp_focus .kpi-label {{ margin-bottom: 6px; }}
[class*="st-key-fl_tp_rep_"] {{ align-items: center !important; gap: 12px !important; border-top: 1px solid var(--fl-border);
  padding-top: 12px !important; flex-wrap: nowrap !important; }}
[class*="st-key-fl_tp_rep_"] > div:first-child {{ flex: 1 1 auto !important; min-width: 0 !important; width: auto !important; }}
[class*="st-key-fl_tp_rep_"] > div:last-child {{ flex: 0 0 auto !important; width: auto !important; }}
.st-key-fl_tp_plans {{ flex-wrap: wrap !important; gap: 16px !important; align-items: stretch !important; }}
.st-key-fl_tp_plans > div {{ flex: 1 1 {PLAN_CARD_PX}px !important; min-width: 0 !important; width: auto !important; }}
[class*="st-key-fl_tp_plan_"] {{ gap: 8px !important; height: 100%; }}
[class*="st-key-fl_tp_plan_"] .fl-plan {{ flex: 1 1 auto; }}
.fl-plan {{ border-radius: 20px !important; padding: 16px 18px !important; height: 100%; box-sizing: border-box; }}
.fl-plan-chosen {{ border-color: var(--fl-accent) !important; }}
.fl-plan-head {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }}
.fl-plan-head .fl-card-title {{ margin: 0; color: var(--fl-text) !important; }}
.fl-chosen {{ padding: 2px 12px; background: var(--fl-accent); color: var(--fl-on-accent); font-size: 13px; line-height: 18px;
  font-weight: 700; white-space: nowrap; }}
.fl-gap {{ font-size: 13px; line-height: 18px; color: var(--fl-text-2); font-weight: 600; white-space: nowrap; }}
.fl-plan .fl-big {{ margin-top: 8px; }}
.fl-why {{ margin: 0 0 4px; }}
/* the plan week by week (ui_html.week_plan_html): a table whose moves wrap; on a phone one card per GW */
.fl-weeks table {{ width: 100%; border-collapse: separate; border-spacing: 0; background: var(--fl-card);
  border: 1px solid var(--fl-border); border-radius: 20px; overflow: hidden; }}
.fl-weeks th, .fl-weeks td {{ border: 0 !important; border-bottom: 1px solid var(--fl-border) !important; padding: 10px 12px !important;
  font-size: 16px; line-height: 22px; text-align: left; vertical-align: top; color: var(--fl-text); background: none !important; }}
.fl-weeks thead th {{ font-size: 13px; line-height: 18px; color: var(--fl-text-2); font-weight: 600; }}
.fl-weeks tbody th {{ font-weight: 700; white-space: nowrap; }}
.fl-weeks tbody tr:last-child th, .fl-weeks tbody tr:last-child td {{ border-bottom: 0 !important; }}
.fl-weeks td[data-k="Moves"] {{ width: 45%; }}
.fl-weeks td[data-k="Free transfers"], .fl-weeks td[data-k="Points"], .fl-weeks td[data-k="Hit"],
.fl-weeks td[data-k="xPts"], .fl-weeks td[data-k="Starts"] {{ text-align: right; white-space: nowrap; }}
.fl-why-heads {{ display: grid; grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr); align-items: center; gap: 12px;
  margin-bottom: 8px; }}
.fl-why-who {{ display: inline-flex; align-items: center; gap: 8px; min-width: 0; }}
.fl-why table {{ width: 100%; border-collapse: collapse; table-layout: fixed; }}
.fl-why th, .fl-why td {{ border: 0 !important; border-bottom: 1px solid var(--fl-border) !important; padding: 8px 6px !important;
  font-size: 13px; line-height: 18px; text-align: left; color: var(--fl-text); background: none !important; }}
.fl-why thead th {{ color: var(--fl-text-2); font-weight: 600; }}
.fl-why th[scope="row"] {{ width: 56px; color: var(--fl-text-2); font-weight: 600; }}
.fl-why tfoot th, .fl-why tfoot td {{ border-bottom: 0 !important; }}
.fl-why td b {{ font-size: 15px; margin-left: 4px; }}
@media (max-width: {PHONE_MAX_PX}px) {{
  [class*="st-key-fl_tp_rep_"] {{ flex-wrap: wrap !important; }}
  [class*="st-key-fl_tp_rep_"] > div:first-child, [class*="st-key-fl_tp_rep_"] > div:last-child {{ flex: 1 1 100% !important; }}
  .st-key-fl_tp_plans > div {{ flex: 1 1 100% !important; }}
  .fl-weeks table {{ background: none; border: 0; border-radius: 0; }}
  .fl-weeks thead {{ display: none; }}
  .fl-weeks tbody tr {{ display: block; background: var(--fl-card); border: 1px solid var(--fl-border); border-radius: 14px;
    padding: 10px 14px; margin: 0 0 8px; }}
  .fl-weeks tbody th, .fl-weeks tbody td {{ display: inline-block; border: 0 !important; padding: 2px 16px 0 0 !important; width: auto !important;
    text-align: left !important; white-space: normal !important; font-size: 13px; line-height: 18px; }}
  .fl-weeks tbody th {{ display: block; font-size: 16px; line-height: 22px; }}
  .fl-weeks tbody td::before {{ content: attr(data-k) " "; color: var(--fl-text-2); }}
  .fl-weeks tbody td[data-k="Moves"] {{ display: block; }}
  .fl-weeks tbody td.fl-empty {{ display: none; }}
}}
/* Streamlit's own parts in the Floodlit colours (layout check A6): expander headers, loading placeholders */
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary:hover, [data-testid="stExpander"] details[open] > summary {{
  background: var(--fl-card) !important; }}
[data-testid="stSkeleton"] {{ background: var(--fl-border) !important; }}
[data-testid="stSkeleton"] * {{ background: inherit !important; }}   /* its bar too, not Streamlit's grey */
/* a multiselect shows every chip it holds, never cutting one off (layout check F4) */
.stMultiSelect [data-baseweb="select"] > div, .stMultiSelect [data-baseweb="select"] > div > div:first-child {{
  max-height: none !important; overflow: visible !important; }}
/* FPL's difficulty word stays with its number ("2 easy": layout check H4) */
.fl-fdr {{ white-space: nowrap; }}
/* number boxes with the same border as text boxes (layout check G2) */
.stNumberInput [data-baseweb="input"], .stTextInput [data-baseweb="input"] {{ border: 1px solid var(--fl-border) !important; }}
/* the slider's knob: a 44 px target with the visible 20 px knob drawn inside it (layout check A10) */
[data-baseweb="slider"] [role="slider"] {{ width: {TAP_PX}px !important; height: {TAP_PX}px !important; background: transparent !important;
  box-shadow: none !important; border: 0 !important; display: flex; align-items: center; justify-content: center; }}
[data-baseweb="slider"] [role="slider"]::after {{ content: ""; width: 20px; height: 20px; border-radius: 999px; background: var(--fl-accent);
  box-shadow: 0 0 0 3px var(--fl-page); }}
/* its value label stays where it was over the 12 px knob: half the knob's growth lower */
[data-baseweb="slider"] [role="slider"] [data-testid="stSliderThumbValue"] {{ margin-top: {(TAP_PX - SLIDER_KNOB_PX) // 2}px; }}
/* the dialog's close button at least 44 px (layout check G4) */
[data-testid="stDialog"] button[aria-label="Close"] {{ min-width: {TAP_PX}px !important; min-height: {TAP_PX}px !important; }}
/* Settings: one readable column on a laptop (layout check G3: very wide boxes) */
.st-key-fl_settings {{ max-width: {SETTINGS_MAX_PX}px; }}
/* help icons beside labels: a 44 px target around the 16 px icon (layout check G5) */
[data-testid="stTooltipIcon"], [data-testid="stTooltipIcon"] > div {{ min-width: {TAP_PX}px; min-height: {TAP_PX}px;
  display: inline-flex !important; align-items: center; justify-content: center; }}
/* Streamlit's divider: a quiet rule, not a 100 px gap (layout check: gaps) */
[data-testid="stMarkdownContainer"] hr, .stApp hr {{ margin: 8px 0 !important; border-color: var(--fl-border) !important; }}
/* a one-off script's 0 px frame (scrolling a panel into view) takes no room and no gap */
[data-testid="stElementContainer"]:has(iframe[height="0"]) {{ position: absolute !important; width: 0; height: 0; overflow: hidden; }}
/* a player's name with his club's shirt (ui_html.identity_html) */
.entity-line {{ display: flex; align-items: center; gap: 10px; min-width: 0; }}
.entity-line .fl-shirt, .entity-line .fl-photo {{ flex: 0 0 auto; }}
/* FPL's player photos (only those the data job found load: photos.py) in a rounded frame, clubs' logos at the small
   text's height beside the club's name */
.fl-photo {{ border-radius: 10px; object-fit: cover; object-position: top; background: var(--fl-border); }}
.fl-logo {{ vertical-align: -3px; margin-right: 4px; }}
.fl-pname-sm {{ font-size: 16px; line-height: 22px; font-weight: 700; color: var(--fl-text); overflow-wrap: anywhere; }}
/* the fixture difficulty grid (ui_html.fixture_grid_html): FPL's colours, every GW on a 360 px phone */
.fl-fx table {{ width: 100%; table-layout: fixed; border-collapse: separate; border-spacing: 3px; margin: 0 0 8px; }}
.fl-fx th, .fl-fx td {{ border: 0 !important; background-clip: padding-box; }}
.fl-fx th[scope="row"] {{ vertical-align: middle; }}
.fl-fx th {{ font-size: 13px; line-height: 18px; font-weight: 600; color: var(--fl-text-2); text-align: center; padding: 0 0 4px; }}
.fl-fx th[scope="row"] {{ width: 160px; text-align: left; font-size: 16px; line-height: 22px; font-weight: 700; color: var(--fl-text); }}
.fl-fx thead th:first-child {{ width: 160px; text-align: left; }}
.fl-fx td {{ height: 44px; text-align: center; vertical-align: middle; font-size: 13px; line-height: 16px; font-weight: 700;
  border-radius: 14px; padding: 2px; overflow-wrap: anywhere; }}
.fl-fx td.fl-fx-blank {{ background: var(--fl-card); border: 1px dashed var(--fl-dashed); color: var(--fl-text-2); }}
.fl-fx-short {{ display: none; }}
.fl-fx-key {{ display: inline-block; min-width: 22px; padding: 0 4px; margin: 0 2px; border-radius: 999px; text-align: center; font-weight: 700; }}
@media (max-width: {PHONE_MAX_PX}px) {{
  .fl-fx th[scope="row"], .fl-fx thead th:first-child {{ width: 44px; font-size: 13px; line-height: 18px; }}
  .fl-fx-long {{ display: none; }}
  .fl-fx-short {{ display: inline; }}
  .fl-fx table {{ border-spacing: 2px; }}
}}
/* the sticky top bar and the phone's tab bar never cover what the browser scrolls to */
[data-testid="stMain"], section.main {{ scroll-padding-top: 88px; scroll-padding-bottom: 96px; }}
.fl-row .fl-kv .k {{ color: var(--fl-text-2); margin-right: 4px; }}
[data-testid="stElementToolbar"] button {{ min-width: {TAP_PX}px !important; min-height: {TAP_PX}px !important; }}
/* small print that Streamlit draws: inline code, slider ends, heading links */
.stApp code {{ font-size: 13px !important; color: var(--fl-text) !important; background: var(--fl-page) !important; }}
[data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"], [data-testid="stSliderThumbValue"] {{
  color: var(--fl-text-2) !important; font-size: 13px !important; }}
[data-testid="stHeaderActionElements"], .stApp h1 a[href^="#"], .stApp h2 a[href^="#"], .stApp h3 a[href^="#"] {{ display: none !important; }}
[data-testid="stTooltipHoverTarget"] {{ min-width: {TAP_PX}px; min-height: {TAP_PX}px; display: inline-flex !important; align-items: center; justify-content: center; }}
/* number boxes are typed into (their +/- buttons have no names for screen readers) */
.stNumberInput button {{ display: none !important; }}
/* alerts: cards in the same colours; warnings and errors get the warning dot's edge */
[data-testid="stAlert"] {{ border: 0 !important; background: none !important; }}
.fl-notice {{ background: var(--fl-card); border: 1px solid var(--fl-border); border-radius: 20px; padding: 16px;
  font-size: 16px; line-height: 22px; color: var(--fl-text); }}   /* an alert's look, drawn in the page's top slot */
[data-testid="stAlertContainer"] {{ background: var(--fl-card) !important; border: 1px solid var(--fl-border) !important;
  border-radius: 20px !important; color: var(--fl-text) !important; }}
[data-testid="stAlertContainer"] p, [data-testid="stAlertContainer"] li {{ color: var(--fl-text) !important; }}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]),
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {{ border-left: 6px solid var(--fl-warn-dot) !important; }}
[data-testid="stAlertContainer"] [data-testid="stIconMaterial"], [data-testid="stAlertContainer"] svg {{ color: var(--fl-text-2) !important; }}
/* Home's and Players' view switch: a horizontal radio drawn as two pills */
[class*="st-key-view_"] [role="radiogroup"] {{ gap: 8px !important; flex-wrap: nowrap !important; }}
[class*="st-key-view_"] [role="radiogroup"] label {{ min-height: {TAP_PX}px; padding: 0 20px !important; margin: 0 !important;
  border-radius: 999px; border: 1px solid var(--fl-border); background: var(--fl-card); display: flex; align-items: center; cursor: pointer; }}
[class*="st-key-view_"] [role="radiogroup"] label > div:first-child {{ display: none !important; }}
[class*="st-key-view_"] [role="radiogroup"] label p {{ font-size: 16px !important; font-weight: 700 !important; color: var(--fl-text) !important; }}
[class*="st-key-view_"] [role="radiogroup"] label:has(input:checked) {{ background: var(--fl-accent); border-color: var(--fl-accent); }}
[class*="st-key-view_"] [role="radiogroup"] label:has(input:checked) p {{ color: var(--fl-on-accent) !important; }}
/* the top tab bar (laptop) and the bottom tab bar (phone) */
.st-key-fl_bars {{ min-height: {BAR_PX + BAR_GAP_PX}px; overflow: visible !important;
  gap: 0 !important; }}   /* no gap for the phone bar's empty slot (it's fixed at the foot) */
.st-key-fl_topbar {{ z-index: 999980; background: rgba(15,27,51,0.94); backdrop-filter: blur(10px);
  -webkit-backdrop-filter: blur(10px); border-bottom: 1px solid var(--fl-border); margin: 0 -24px {BAR_GAP_PX}px; padding: 0 24px !important;
  height: {BAR_PX}px; box-sizing: border-box; flex: 0 0 auto !important;   /* Streamlit's flex: 1 1 0% shrank it to 37 px */
  width: calc(100% + 48px) !important; max-width: none !important;
  align-items: center !important; gap: 4px !important; flex-wrap: nowrap !important; }}
.st-key-fl_topbar > div {{ width: auto !important; flex: 0 0 auto !important; }}
.st-key-fl_topbar .fl-brand {{ font-weight: 800; font-stretch: 112%; font-size: 16px; line-height: 22px; color: var(--fl-text); white-space: nowrap; margin-right: 8px; }}
.st-key-fl_topbar .fl-brand b {{ color: var(--fl-accent); }}
.st-key-fl_topbar [data-testid="stPageLink"] a {{
  border-radius: 999px !important; padding: 0 12px !important; background: transparent !important; border: 1px solid transparent !important;
  display: flex; align-items: center; }}
.st-key-fl_topbar [data-testid="stPageLink"] a p, .st-key-fl_topbar [data-testid="stPageLink"] a span {{ color: var(--fl-text) !important; font-size: 16px !important; font-weight: 600 !important; }}
.st-key-fl_topbar [data-testid="stPageLink"] a:hover {{ background: rgba(255,212,92,0.10) !important; }}
/* the team's header, then Settings' gear: the bar's room left, at its right end; the header's own width (the room
   left of the gear) picks the rank's form */
.st-key-fl_topbar > div:last-child {{ margin-left: auto !important; flex: 1 1 0 !important; min-width: 0 !important; }}
.st-key-fl_hdr {{ justify-content: flex-end !important; align-items: center !important; gap: 8px !important;
  flex-wrap: nowrap !important; }}
.st-key-fl_hdr > div:first-child {{ flex: 1 1 0 !important; min-width: 0 !important; width: auto !important;
  container: fl-hdr / inline-size; }}
.st-key-fl_hdr > div:last-child {{ flex: 0 0 auto !important; width: auto !important; }}
.st-key-fl_topbar [data-testid="stPageLink"] a {{ padding: 0 {TAB_PAD_PX}px !important; }}
/* Settings' gear (laptop): an icon button, 44 px, named "Settings" for screen readers and as the tooltip. The gear is
   drawn here (a mask in the text's colour): Streamlit's icon is a font ligature whose text, "settings", joined the
   link's name, so it's left out */
.st-key-fl_nav_{GEAR_KEY} [data-testid="stPageLink"] a {{ width: {TAP_PX}px; min-width: {TAP_PX}px; height: {TAP_PX}px;
  padding: 0 !important; justify-content: center; }}
.st-key-fl_nav_{GEAR_KEY} [data-testid="stPageLink"] a p {{ position: absolute !important; width: 1px; height: 1px;
  overflow: hidden; clip: rect(0 0 0 0); clip-path: inset(50%); white-space: nowrap; }}
.st-key-fl_nav_{GEAR_KEY} [data-testid="stPageLink"] a > span:has([data-testid="stIconMaterial"]) {{ display: none !important; }}
.st-key-fl_nav_{GEAR_KEY} [data-testid="stPageLink"] a::before {{ content: ""; flex: 0 0 auto; width: {GEAR_ICON_PX}px;
  height: {GEAR_ICON_PX}px; background-color: var(--fl-text); -webkit-mask: url("{GEAR_SVG}") center / contain no-repeat;
  mask: url("{GEAR_SVG}") center / contain no-repeat; }}
/* one line from 640 px up (layout check A2, A3): below 1180 px the tabs show their icons only (the names stay for
   screen readers and as tooltips); the brand is "FPL Analytics" wherever it fits (TOPBAR_BRAND_PX and the AI
   widths); the team's name shortens last */
@media (min-width: 640px) and (max-width: {TOPBAR_LABELS_PX - 1}px) {{
  .st-key-fl_topbar [data-testid="stPageLink"] a {{ width: {TAP_PX}px; padding: 0 !important; justify-content: center; }}
  .st-key-fl_topbar [data-testid="stPageLink"] a p {{ position: absolute !important; width: 1px; height: 1px; overflow: hidden;
    clip: rect(0 0 0 0); clip-path: inset(50%); white-space: nowrap; }}
}}
@media (min-width: {TOPBAR_META_PX}px) and (max-width: {TOPBAR_BRAND_PX - 1}px) {{ .st-key-fl_topbar .fl-brand b {{ display: none; }} }}
/* on laptops the top bar stays at the top while the page scrolls under it: the bars' slot is fixed at the top, across
   where the page puts it (left auto: in line with the content, a scrollbar or not), so the bar moves with its slot
   when this CSS applies (a bar fixed on its own counted as a layout shift of its own); the phone's header scrolls away
   with the page (stMain's scroll padding keeps what's scrolled to clear of the bar) */
@media (min-width: {PHONE_MAX_PX + 1}px) {{   /* its margin restated against Streamlit's box, as a fixed box's % is the window's */
  [data-testid="stLayoutWrapper"]:has(> .st-key-fl_bars) {{ position: fixed !important; top: 0 !important; left: auto !important;
    margin-left: calc((min({STREAMLIT_BOX_PX}px, 100vw) - {2 * STREAMLIT_SIDE_PX}px) / 2
                      - min({CONTENT_MAX_PX // 2 - SIDE_PX}px, calc(50vw - {SIDE_PX}px))) !important; }}
}}
/* with the AI Analyst's tab (one tab more): "FPL" below TOPBAR_FPL_AI_PX, no name from TOPBAR_META_PX to
   TOPBAR_NO_BRAND_AI_PX, "FPL" from there to TOPBAR_BRAND_AI_PX, in full elsewhere */
@media (min-width: 640px) and (max-width: {TOPBAR_FPL_AI_PX - 1}px), (min-width: {TOPBAR_NO_BRAND_AI_PX}px) and (max-width: {TOPBAR_BRAND_AI_PX - 1}px) {{
  .st-key-fl_topbar:has(.st-key-fl_nav_analyst) .fl-brand b {{ display: none; }} }}
@media (min-width: {TOPBAR_META_PX}px) and (max-width: {TOPBAR_NO_BRAND_AI_PX - 1}px) {{
  .st-key-fl_topbar:has(.st-key-fl_nav_analyst) > div:first-child {{ display: none !important; }} }}
/* each tab keeps its width while Streamlit loads its link (a 16 px placeholder before: the tabs after it jumped, A1) */
@media (min-width: {TOPBAR_LABELS_PX}px) {{
{TAB_WIDTH_CSS}}}
@media (min-width: 640px) and (max-width: {TOPBAR_META_PX - 1}px) {{ .st-key-fl_topbar .fl-meta {{ display: none; }} }}
/* the rank in full, or as '1.94M' where the header's room can't fit the full line (rather than wrapping) */
.fl-meta .rk-short {{ display: none; }}
@container fl-hdr (max-width: {HDR_FULL_RANK_PX - 1}px) {{ .fl-meta .rk-full {{ display: none; }} .fl-meta .rk-short {{ display: inline; }} }}
.fpl-header {{ display: flex; align-items: center; gap: 6px 12px; flex-wrap: nowrap; min-width: 0; justify-content: flex-end; color: var(--fl-text-2);
  font-size: 13px; line-height: 18px; background: none !important; border: 0 !important; padding: 0 !important; margin: 0 !important;
  border-radius: 0 !important; }}
.fpl-header .hdr-team {{ color: var(--fl-text); font-weight: 700; font-size: 16px; line-height: 22px; }}
.fl-hdr-who {{ display: inline-flex; flex-direction: column; flex: 0 1 auto; min-width: 0; overflow: hidden; }}
@media (min-width: 640px) {{ .st-key-fl_topbar .fl-hdr-who {{ align-items: flex-end; }} }}
.fl-hdr-who .hdr-team, .fl-hdr-who .fl-meta {{ white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 100%; }}
.st-key-fl_bottombar {{ display: none !important; }}
.fpl-status {{ display: flex; flex-wrap: wrap; gap: 4px 16px; color: var(--fl-text-2); font-size: 13px; line-height: 18px; margin: 0 0 12px; }}
.fpl-status .hdr-page, .fpl-status .hdr-item:has(.hdr-team) {{ display: none; }}
.fpl-status .hdr-amber, .fpl-status .hdr-red, .fpl-status .hdr-stale, .fpl-status .hdr-waiting, .fpl-status .hdr-unknown {{ color: var(--fl-warn); font-weight: 700; }}
.fl-foot {{ color: var(--fl-text-2); font-size: 13px; line-height: 18px; margin-top: 24px; }}
[class*="st-key-fl_more_"] [data-testid="stPageLink"] a {{ min-height: 56px !important; padding: 0 20px !important; margin: 0 0 4px;
  border-radius: 20px !important; background: var(--fl-card) !important; border: 1px solid var(--fl-border) !important; }}
[class*="st-key-fl_more_"] [data-testid="stPageLink"] a p {{ font-size: 16px !important; font-weight: 700 !important; }}
@media (max-width: {PHONE_MAX_PX}px) {{
  [data-testid="stMainBlockContainer"] {{ padding-bottom: {PHONE_FOOT_PX}px !important; }}
  [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > *, .fl-wide {{ width: calc(100vw - {2 * PHONE_SIDE_PX}px) !important;
    margin-left: calc(50% - 50vw + {PHONE_SIDE_PX}px) !important; }}
  .st-key-fl_topbar {{ margin: 0 -20px {BAR_GAP_PX}px; padding: 0 20px !important; width: calc(100% + 40px) !important; }}
  .st-key-fl_topbar > div:not(:last-child) {{ display: none !important; }}
  .st-key-fl_topbar > div:last-child {{ margin-left: 0 !important; width: 100% !important; flex: 1 1 auto !important; }}
  .fpl-header {{ justify-content: space-between; }}
  .st-key-fl_hdr > div:has(> .st-key-fl_nav_{GEAR_KEY}) {{ display: none !important; }}   /* phones: Settings stays under More */
  .st-key-fl_bottombar {{ display: flex !important; position: fixed; left: 0; right: 0; bottom: 0; z-index: 999990;
    width: auto !important;   /* left and right set it: Streamlit's 100% plus the padding was 8 px past the screen (A9-05) */
    background: var(--fl-page); border-top: 1px solid var(--fl-border);   /* solid: nothing shows through (A8) */
    height: {BOTTOM_BAR_PX}px; box-sizing: content-box;    /* its size from the first paint (A1) */
    padding: 4px 4px max({SAFE_MIN_PX}px, env(safe-area-inset-bottom)) !important;   /* clear of the iPhone home bar (A9) */
    gap: 0 !important; flex-wrap: nowrap !important; justify-content: space-around !important; }}
  .st-key-fl_bottombar > div {{ flex: 1 1 0 !important; width: auto !important; min-width: 0 !important; }}
  .st-key-fl_bottombar [class*="st-key-fl_tab_"], .st-key-fl_bottombar [class*="st-key-fl_tab_"] > div,
  .st-key-fl_bottombar [data-testid="stElementContainer"], .st-key-fl_bottombar [data-testid="stPageLink"],
  .st-key-fl_bottombar [data-testid="stPageLink"] a {{ width: 100% !important; min-width: {TAP_PX}px !important; }}
  [class*="st-key-fl_wide_"] {{ display: none !important; }}
  .fl-rows {{ display: block; }}
  [class*="st-key-fl_rowlink_"] {{ display: flex !important; position: relative; }}
  .st-key-fl_bottombar [data-testid="stPageLink"] a {{ flex-direction: column !important; justify-content: center; align-items: center;
    gap: 2px; min-height: 56px !important; padding: 4px 2px !important; background: transparent !important; border-radius: 14px !important; }}
  .st-key-fl_bottombar [data-testid="stPageLink"] a p, .st-key-fl_bottombar [data-testid="stPageLink"] a span {{
    font-size: 13px !important; line-height: 18px !important; color: var(--fl-text-2) !important; font-weight: 600 !important; margin: 0 !important; }}
  .st-key-fl_bottombar [data-testid="stIconMaterial"] {{ font-size: 24px !important; color: var(--fl-text-2) !important; }}
}}
@keyframes fl-rise {{ from {{ opacity: 0; transform: translateY(14px); }} to {{ opacity: 1; transform: none; }} }}
@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{ animation: none !important; transition: none !important; scroll-behavior: auto !important; }}
  .fl-slow {{ animation: fl-appear 0s linear {FPL_SLOW_S}s forwards !important; }}   /* not motion: a line appearing */
}}
</style>"""


def cloud_badge_css(on_cloud: bool) -> str:
    """On Streamlit Community Cloud only (app_nav.on_streamlit_cloud): its badge and the owner's avatar cover the foot
    of the page, so on a phone the tab bar's tabs sit CLOUD_BADGE_PX higher (its padding below grows by that much and
    its background fills under the badge: every tab, More included, clear of it) and each page ends that much higher
    too. '' elsewhere: local and any other host unchanged."""
    if not on_cloud:
        return ""
    return f"""<style>
@media (max-width: {PHONE_MAX_PX}px) {{
  .st-key-fl_bottombar {{ padding-bottom: calc(max({SAFE_MIN_PX}px, env(safe-area-inset-bottom)) + {CLOUD_BADGE_PX}px) !important; }}
  [data-testid="stMainBlockContainer"] {{ padding-bottom: {PHONE_FOOT_PX + CLOUD_BADGE_PX}px !important; }}
}}
</style>"""


def one_style(*blocks: str) -> str:
    """Several <style> blocks as one, for the page's first element (CSS hides an element that holds only CSS)."""
    return "<style>" + "\n".join(re.sub(r"</?style>", "", b) for b in blocks) + "</style>"


def team_chips_px(n: int) -> int:
    """Fixtures' team list on a phone with n teams chosen (CSS: two 44 px chips a row, then the 44 px cell for typing,
    then its buttons' row): its height with its label."""
    rows = int(n) // 2 + 1
    return CHIPS_LABEL_PX + rows * TAP_PX + (rows - 1) * CHIP_GAP_PX + CHIPS_BUTTONS_PX


def team_chips_css(n: int) -> str:
    """Fixtures' team list's full height on a phone (team_chips_px), held before it draws, so nothing below it moves.
    CSS only: it takes no room."""
    return (f"<style>@media (max-width: {PHONE_MAX_PX}px) {{ [class*='st-key-fp_teams_'] {{ "
            f"min-height: {team_chips_px(n)}px !important; }} }}</style>")


def active_tab_css(phone_tab: str, laptop_tab: str) -> str:
    """The lit tab: yellow with dark text in the laptop's top bar (More's pages are tabs there; Settings' gear too),
    yellow words and icon in the phone's bottom bar (More lights up for the pages under it)."""
    clean = lambda k: "".join(ch for ch in str(k) if ch.isalnum() or ch == "_")   # noqa: E731
    top = f".st-key-fl_topbar .st-key-fl_nav_{clean(laptop_tab)}"
    bottom = f".st-key-fl_bottombar .st-key-fl_tab_{clean(phone_tab)} [data-testid='stPageLink']"
    return ("<style>"
            f"{top} [data-testid='stPageLink'] a {{ background: var(--fl-accent) !important; }}"
            f"{top} [data-testid='stPageLink'] a::before {{ background-color: var(--fl-on-accent) !important; }}"
            f"{top} [data-testid='stPageLink'] a p, {top} [data-testid='stPageLink'] a span, {top} button p, "
            f"{top} [data-testid='stIconMaterial'] {{ color: var(--fl-on-accent) !important; }}"
            f"{bottom} a p, {bottom} a span, {bottom} [data-testid='stIconMaterial'] {{ color: var(--fl-accent) !important; }}"
            "</style>")
