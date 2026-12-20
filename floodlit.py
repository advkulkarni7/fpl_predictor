"""Concept A, "Floodlit": the app's one look, defined once (step B, 20 Dec 2026).

The colours are CSS variables (--fl-*); every page style uses them. The same look on phone and
laptop; only the layout changes below PHONE_MAX_PX (the bottom tab bar, the compact header).
"""
from __future__ import annotations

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

PHONE_MAX_PX = 639          # the phone layout: under 640 px wide
TAP_PX = 44                 # every control at least 44 px tall
RISE_MS = 600               # cards rise in over 600 ms (none under reduce-motion)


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
.main .block-container, [data-testid="stMainBlockContainer"] {{ padding: 0 24px 48px !important; max-width: 1200px; }}
/* type: page title 32/38 800, card titles 15/22 600, big numbers 22/28 800, body 16/22, labels 13/18 */
.stApp h1, .fl-title {{ font-size: 32px !important; line-height: 38px !important; font-weight: 800 !important;
  font-stretch: 118%; letter-spacing: 0 !important; color: var(--fl-text) !important; margin: 8px 0 4px !important; padding: 0 !important; }}
.stApp h2, .stApp h3 {{ font-weight: 700 !important; font-stretch: 112%; color: var(--fl-text) !important; letter-spacing: 0 !important; }}
.stApp h2 {{ font-size: 24px !important; line-height: 30px !important; }}
.stApp h3 {{ font-size: 20px !important; line-height: 26px !important; }}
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
.fl-pname {{ font-size: 20px; line-height: 26px; font-weight: 700; color: var(--fl-text); }}
.fl-arrow {{ font-size: 20px; color: var(--fl-accent); padding: 0 4px; }}
.fl-hit {{ align-self: flex-start; padding: 2px 12px; border: 1px solid var(--fl-warn-dot); color: var(--fl-warn); font-size: 13px; font-weight: 700; }}
[class*="st-key-fl_home_"] [data-testid="stPageLink"] a {{ padding: 0 12px !important; border-radius: 999px !important; }}
[class*="st-key-fl_home_"] [data-testid="stPageLink"] a p {{ color: var(--fl-accent) !important; font-weight: 700 !important; }}
.fl-card-title {{ margin: 8px 0 6px; }}
.st-key-fl_home_links {{ margin-top: -6px !important; }}
@media (max-width: {PHONE_MAX_PX}px) {{
  .home-decision-card {{ padding: 14px 16px !important; }}
  .fl-move-text {{ display: none !important; }}       /* the Out -> In rows say the same */
  .fl-moves {{ margin-top: 8px; gap: 6px; }}
  .st-key-fl_home_transfer, .st-key-fl_home_captain, .st-key-fl_home_chip {{ gap: 4px !important; }}
}}
.fl-stats {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 8px; }}
.fl-list {{ list-style: none; margin: 6px 0 0; padding: 0; }}
.fl-list li {{ font-size: 16px; line-height: 22px; color: var(--fl-text); margin: 0 0 8px; }}
.fl-dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 999px; background: var(--fl-warn-dot); margin-right: 8px; }}
.fl-warn {{ color: var(--fl-warn); font-weight: 700; }}
.fl-details {{ border: 1px solid var(--fl-accent) !important; margin: 4px 0 8px; }}
.fl-details-head {{ display: flex; align-items: center; gap: 12px; }}
.fl-pname-big {{ font-size: 20px; line-height: 26px; font-weight: 700; color: var(--fl-text); }}
.fl-line {{ font-size: 16px; line-height: 22px; margin-top: 8px; color: var(--fl-text); }}
.fl-cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 8px; }}
.fl-fdr {{ color: var(--fl-text-2); font-size: 13px; }}
/* the pitch: one row per line, never wrapping; each player a real button with his shirt */
[class*="st-key-fl_pitch_"] {{ flex-wrap: nowrap !important; justify-content: center !important; gap: 4px !important;
  background: var(--fl-card); border: 1px dashed var(--fl-dashed); border-radius: 20px; padding: 6px 4px !important; margin-bottom: 6px; }}
[class*="st-key-fl_pitch_"] > div {{ flex: 1 1 0 !important; min-width: 0 !important; max-width: 132px !important; width: auto !important; }}
[class*="st-key-fl_pl_"] button {{ width: 100% !important; min-height: 92px !important; padding: 40px 2px 6px !important;
  border-radius: 14px !important; white-space: pre-line !important; }}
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
@keyframes fl-shimmer {{ from {{ background-position: 200% 0; }} to {{ background-position: -200% 0; }} }}
/* tables: Streamlit's grid on laptops; the same rows as stacked cards on phones (show_table) */
.fl-rows {{ display: none; }}
.fl-row {{ background: var(--fl-card); border: 1px solid var(--fl-border); border-radius: 14px; padding: 10px 14px; margin: 0 0 8px; }}
.fl-row .fl-row-title {{ font-weight: 700; font-size: 16px; line-height: 22px; color: var(--fl-text); }}
.fl-row .fl-kv {{ display: inline-block; max-width: 100%; margin: 4px 16px 0 0; font-size: 13px; line-height: 18px;
  color: var(--fl-text); overflow-wrap: anywhere; }}
/* tab lists wrap instead of hiding tabs behind a sideways scroll */
[data-baseweb="tab-list"] {{ flex-wrap: wrap !important; overflow: visible !important; }}
/* the sticky top bar and the phone's tab bar never cover what the browser scrolls to */
[data-testid="stMain"], section.main {{ scroll-padding-top: 88px; scroll-padding-bottom: 96px; }}
.fl-row .fl-kv .k {{ color: var(--fl-text-2); margin-right: 4px; }}
[data-testid="stElementToolbar"] button {{ min-width: {TAP_PX}px !important; min-height: {TAP_PX}px !important; }}
/* small print that Streamlit draws: inline code, slider ends, heading links */
.stApp code {{ font-size: 13px !important; color: var(--fl-text) !important; background: var(--fl-page) !important; }}
[data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"], [data-testid="stSliderThumbValue"] {{
  color: var(--fl-text-2) !important; font-size: 13px !important; }}
/* slider thumbs keep Streamlit's size (their value labels sit above them) with a 44 px tap area around them */
[data-baseweb="slider"] [role="slider"]::before {{ content: ""; position: absolute; inset: -16px; }}
[data-testid="stHeaderActionElements"], .stApp h1 a[href^="#"], .stApp h2 a[href^="#"], .stApp h3 a[href^="#"] {{ display: none !important; }}
[data-testid="stTooltipHoverTarget"] {{ min-width: {TAP_PX}px; min-height: {TAP_PX}px; display: inline-flex !important; align-items: center; justify-content: center; }}
/* number boxes are typed into (their +/- buttons have no names for screen readers) */
.stNumberInput button {{ display: none !important; }}
/* alerts: cards in the same colours; warnings and errors get the warning dot's edge */
[data-testid="stAlert"] {{ border: 0 !important; background: none !important; }}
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
/* the bars sit in a slot reserved at the top of the page: the slot sticks */
[data-testid="stVerticalBlock"]:has(> .st-key-fl_topbar) {{ position: sticky; top: 0; z-index: 999980; }}
.st-key-fl_topbar {{ position: sticky; top: 0; z-index: 999980; background: rgba(15,27,51,0.94); backdrop-filter: blur(10px);
  -webkit-backdrop-filter: blur(10px); border-bottom: 1px solid var(--fl-border); margin: 0 -24px 12px; padding: 8px 24px !important;
  width: calc(100% + 48px) !important; max-width: none !important;
  align-items: center !important; gap: 4px !important; flex-wrap: nowrap !important; }}
.st-key-fl_topbar > div {{ width: auto !important; flex: 0 0 auto !important; }}
.st-key-fl_topbar .fl-brand {{ font-weight: 800; font-stretch: 112%; font-size: 18px; line-height: 22px; color: var(--fl-text); white-space: nowrap; margin-right: 8px; }}
.st-key-fl_topbar .fl-brand b {{ color: var(--fl-accent); }}
.st-key-fl_topbar [data-testid="stPageLink"] a {{
  border-radius: 999px !important; padding: 0 12px !important; background: transparent !important; border: 1px solid transparent !important;
  display: flex; align-items: center; }}
.st-key-fl_topbar [data-testid="stPageLink"] a p, .st-key-fl_topbar [data-testid="stPageLink"] a span {{ color: var(--fl-text) !important; font-size: 16px !important; font-weight: 600 !important; }}
.st-key-fl_topbar [data-testid="stPageLink"] a:hover {{ background: rgba(255,212,92,0.10) !important; }}
.st-key-fl_topbar > div:last-child {{ margin-left: auto !important; }}
@media (min-width: 640px) and (max-width: 1180px) {{ .st-key-fl_topbar {{ flex-wrap: wrap !important; }} }}
.fpl-header {{ display: flex; align-items: center; gap: 6px 12px; flex-wrap: wrap; justify-content: flex-end; color: var(--fl-text-2);
  font-size: 13px; line-height: 18px; background: none !important; border: 0 !important; padding: 0 !important; margin: 0 !important;
  border-radius: 0 !important; }}
.fpl-header .hdr-team {{ color: var(--fl-text); font-weight: 700; font-size: 16px; line-height: 22px; }}
.fpl-header .fl-pill {{ padding: 4px 12px; border: 1px solid var(--fl-border); background: var(--fl-card); color: var(--fl-text); font-weight: 700; white-space: nowrap; }}
.fpl-header .fl-pill.hdr-amber, .fpl-header .fl-pill.hdr-red {{ border-color: var(--fl-warn-dot); color: var(--fl-warn); }}
.fpl-header .fl-pill.hdr-passed {{ color: var(--fl-text-2); }}
.st-key-fl_bottombar {{ display: none !important; }}
.fpl-status {{ display: flex; flex-wrap: wrap; gap: 4px 16px; color: var(--fl-text-2); font-size: 13px; line-height: 18px; margin: 0 0 12px; }}
.fpl-status .hdr-page, .fpl-status .hdr-item:has(.hdr-team) {{ display: none; }}
.fpl-status .hdr-amber, .fpl-status .hdr-red, .fpl-status .hdr-stale, .fpl-status .hdr-waiting, .fpl-status .hdr-unknown {{ color: var(--fl-warn); font-weight: 700; }}
.fl-foot {{ color: var(--fl-text-2); font-size: 13px; line-height: 18px; margin-top: 24px; }}
[class*="st-key-fl_more_"] [data-testid="stPageLink"] a {{ min-height: 56px !important; padding: 0 20px !important; margin: 0 0 4px;
  border-radius: 20px !important; background: var(--fl-card) !important; border: 1px solid var(--fl-border) !important; }}
[class*="st-key-fl_more_"] [data-testid="stPageLink"] a p {{ font-size: 16px !important; font-weight: 700 !important; }}
@media (max-width: {PHONE_MAX_PX}px) {{
  .main .block-container, [data-testid="stMainBlockContainer"] {{ padding: 0 20px 112px !important; }}
  .st-key-fl_topbar {{ margin: 0 -20px 12px; padding: 10px 20px !important; width: calc(100% + 40px) !important; }}
  .st-key-fl_topbar > div:not(:last-child) {{ display: none !important; }}
  .st-key-fl_topbar > div:last-child {{ margin-left: 0 !important; width: 100% !important; flex: 1 1 auto !important; }}
  .fpl-header {{ justify-content: space-between; }}
  .fpl-header .fl-pill {{ margin-left: auto; }}
  .st-key-fl_bottombar {{ display: flex !important; position: fixed; left: 0; right: 0; bottom: 0; z-index: 999990;
    background: rgba(15,27,51,0.94); backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
    border-top: 1px solid var(--fl-border); padding: 4px 4px calc(4px + env(safe-area-inset-bottom)) !important;
    gap: 0 !important; flex-wrap: nowrap !important; justify-content: space-around !important; }}
  .st-key-fl_bottombar > div {{ flex: 1 1 0 !important; width: auto !important; min-width: 0 !important; }}
  .st-key-fl_bottombar [class*="st-key-fl_tab_"], .st-key-fl_bottombar [class*="st-key-fl_tab_"] > div,
  .st-key-fl_bottombar [data-testid="stElementContainer"], .st-key-fl_bottombar [data-testid="stPageLink"],
  .st-key-fl_bottombar [data-testid="stPageLink"] a {{ width: 100% !important; min-width: {TAP_PX}px !important; }}
  [class*="st-key-fl_wide_"] {{ display: none !important; }}
  .fl-rows {{ display: block; }}
  .st-key-fl_bottombar [data-testid="stPageLink"] a {{ flex-direction: column !important; justify-content: center; align-items: center;
    gap: 2px; min-height: 56px !important; padding: 4px 2px !important; background: transparent !important; border-radius: 14px !important; }}
  .st-key-fl_bottombar [data-testid="stPageLink"] a p, .st-key-fl_bottombar [data-testid="stPageLink"] a span {{
    font-size: 13px !important; line-height: 18px !important; color: var(--fl-text-2) !important; font-weight: 600 !important; margin: 0 !important; }}
  .st-key-fl_bottombar [data-testid="stIconMaterial"] {{ font-size: 24px !important; color: var(--fl-text-2) !important; }}
}}
@keyframes fl-rise {{ from {{ opacity: 0; transform: translateY(14px); }} to {{ opacity: 1; transform: none; }} }}
@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{ animation: none !important; transition: none !important; scroll-behavior: auto !important; }}
}}
</style>"""


def active_tab_css(phone_tab: str, laptop_tab: str) -> str:
    """The lit tab: yellow with dark text in the laptop's top bar (More's pages are tabs there), yellow words
    and icon in the phone's bottom bar (More lights up for the pages under it)."""
    clean = lambda k: "".join(ch for ch in str(k) if ch.isalnum() or ch == "_")   # noqa: E731
    top = f".st-key-fl_topbar .st-key-fl_nav_{clean(laptop_tab)}"
    bottom = f".st-key-fl_bottombar .st-key-fl_tab_{clean(phone_tab)} [data-testid='stPageLink']"
    return ("<style>"
            f"{top} [data-testid='stPageLink'] a {{ background: var(--fl-accent) !important; }}"
            f"{top} [data-testid='stPageLink'] a p, {top} [data-testid='stPageLink'] a span, {top} button p, "
            f"{top} [data-testid='stIconMaterial'] {{ color: var(--fl-on-accent) !important; }}"
            f"{bottom} a p, {bottom} a span, {bottom} [data-testid='stIconMaterial'] {{ color: var(--fl-accent) !important; }}"
            "</style>")
