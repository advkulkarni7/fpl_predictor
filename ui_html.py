"""Small pure helpers that build the pages' text and HTML for st.markdown.

st.markdown reads its text as Markdown: a blank (or whitespace-only) line ends an HTML block, and an
indented line after it becomes a code block, so the page shows raw "<div ..." text (audit I-DL-2).
Every multi-line HTML string goes through html_one_line() before it reaches st.markdown.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from transfer_maths import HORIZON_GWS


def age_text(minutes: float) -> str:
    """A data age in hours and minutes: '47m', '5h 47m'."""
    m = max(0, int(round(float(minutes))))
    return f"{m // 60}h {m % 60}m" if m >= 60 else f"{m}m"


def last_passed_deadline(events: list, now: datetime) -> datetime | None:
    """The most recent GW deadline at or before now, from bootstrap-static's events (None if none)."""
    passed = [datetime.fromisoformat(str(e["deadline_time"]).replace("Z", "+00:00"))
              for e in events or [] if e.get("deadline_time")]
    return max((d for d in passed if d <= now), default=None)


def freshness_label(created_at: datetime, now: datetime, last_deadline: datetime | None,
                    stale_hours: float) -> tuple[str, str]:
    """(label, tone) for the projections' age: "stale" past stale_hours; "waiting" when they were made
    before the most recent passed deadline (the next run brings the new GW's); else "fresh"."""
    age = f"updated {age_text((now - created_at).total_seconds() / 60.0)} ago"
    if (now - created_at).total_seconds() > float(stale_hours) * 3600:
        return f"Projections stale \u00b7 {age}", "stale"
    if last_deadline is not None and created_at < last_deadline <= now:
        return f"Waiting for new projections \u00b7 {age}", "waiting"
    return f"Projections fresh \u00b7 {age}", "fresh"


PENDING_CHIP_CAVEAT = "(unless you've played a Wildcard or Free Hit this GW)"


def pending_transfers_text(moves: list[str], gw: int, free_transfers: int, hit: int) -> str:
    """The notice over every page when transfers are already made for the next GW: 'Includes the 1 transfer you've made
    for GW17: Saka → Palmer. 0 free transfers left, −4 hit taken (unless …).' FPL's public data doesn't show a
    Wildcard or Free Hit played for that GW before its deadline, so its moves count against free transfers here: the
    caveat says so (audit A14-05)."""
    n, ft = len(moves), int(free_transfers)
    return (f"Includes the {n} transfer{'s' if n != 1 else ''} you've made for GW{int(gw)}: {', '.join(moves)}. "
            f"{ft} free transfer{'s' if ft != 1 else ''} left" + (f", \u2212{int(hit)} hit taken" if hit else "")
            + f" {PENDING_CHIP_CAVEAT}.")


def unprojected_text(names: list[str]) -> str:
    """The notice when a squad player is new in FPL since the last data run (transfer_maths.unprojected_rows): 'No
    projection yet for Kulusevski (new in FPL since the last data run): updated at the next data run. Until then the
    advice counts him at 0 points, in your squad and your money.'"""
    one = len(names) == 1
    return (f"No projection yet for {', '.join(names)} (new in FPL since the last data run): updated at the next data "
            f"run. Until then the advice counts {'him' if one else 'them'} at 0 points, in your squad and your money.")


def link_word(text, limit: int = 20) -> str:
    """Text from the page's URL quoted in a notice (Markdown): its letters and digits only, at most `limit`, so a
    crafted link can't put a link or formatting in the app's words (audit A13-04). The player page's and the
    entry screen's notices."""
    return "".join(ch for ch in str(text or "") if ch.isalnum())[:limit]


def safe_text(text) -> str:
    """Escape text for HTML content and single- or double-quoted attributes."""
    txt = str(text) if text is not None else ""
    return (
        txt.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


UNIT_WORDS = ("pts", "pt", "GWs", "GW", "owned", "xPts", "left")   # a number is never split from these
_NUMBER_UNIT = re.compile(r"(?<![\w.])([+\-\u2212]?\u00a3?\d[\d,.]*%?M?) (?=(?:" + "|".join(UNIT_WORDS) + r")\b)")


def nowrap_units(text: str) -> str:
    """The space between a number and its unit made non-breaking ('79%\u00a0owned', '+1.1\u00a0pts', '6\u00a0GWs'),
    so a line never ends between them (layout check A5)."""
    return _NUMBER_UNIT.sub(lambda m: m.group(1) + "\u00a0", str(text))


def html_one_line(html: str) -> str:
    """Join an HTML string onto one line: strip each line, drop blank ones, join with spaces."""
    return " ".join(line.strip() for line in str(html).splitlines() if line.strip())


def team_label(name: str | None, team_id: int) -> str:
    """The team's name from FPL, or 'Team 5558831' when FPL didn't give one."""
    return str(name).strip() if name and str(name).strip() else f"Team {int(team_id)}"


def brand_html(name: str) -> str:
    """The top bar's brand: the name's first word, then the rest in the accent ('FPL <b>Analytics</b>')."""
    first, _, rest = name.partition(" ")
    return f"<div class='fl-brand'>{safe_text(first)}" + (f" <b>{safe_text(rest)}</b>" if rest else "") + "</div>"


def foot_html(name: str, status: str | None = None) -> str:
    """A page's foot: the app's name, then the data status where the page shows it at its foot (in its own span:
    the layout check finds the status by its first words)."""
    return (f"<div class='fl-foot'>{safe_text(name)}"
            + (f" \u00b7 <span class='fl-status'>{safe_text(status)}</span>" if status else "") + "</div>")


def money_line_html(bank: float, free_transfers: int) -> str:
    """The top of Transfers: 'Bank £0.7M · 1 free transfer' (Settings changes either)."""
    ft = int(free_transfers)
    return (f"<div class='fpl-status'><span class='hdr-item'>Bank \u00a3{float(bank):.1f}M</span>"
            f"<span class='hdr-item'>{ft} free transfer{'s' if ft != 1 else ''}</span></div>")


SHORT_FIGURES = 3          # a shortened rank keeps three figures: '1.94M', '812K'
SHORT_FROM = 10_000        # ranks under this are short enough as they are ('9,876')
MILLION_FROM = 999_500     # from here the rank is in millions ('1M', not '1e+03K')


def short_count(n: int) -> str:
    """A big count in SHORT_FIGURES figures: 1,937,013 -> '1.94M', 812,345 -> '812K'; under SHORT_FROM as it is."""
    n = int(n)
    if n >= MILLION_FROM:
        return f"{n / 1_000_000:.{SHORT_FIGURES}g}M"
    return f"{n / 1_000:.{SHORT_FIGURES}g}K" if n >= SHORT_FROM else f"{n:,}"


def rank_text(rank, short: bool = False) -> str:
    """'Rank 1,234,567' from FPL's overall rank ('Rank 1.23M' when short); '' before the team has one."""
    try:
        r = int(rank)
    except (TypeError, ValueError):
        return ""
    return (f"Rank {short_count(r)}" if short else f"Rank {r:,}") if r > 0 else ""


LIVE_POINTS_HELP = "GW{gw}'s matches are still being played: FPL's live total so far."


def team_header_html(team: str, team_id: int, gw, gw_points, live: bool, next_gw, projected, rank) -> str:
    """The team's header, once a page (laptop: the top bar's right side, before Settings' gear; phone: the compact
    header): the team's name (its ID on hover) over 'GW16 61 pts · GW17 projected 51.9 · Rank 1,937,013': FPL's points
    for the latest GW (live while its matches are played: live, said on hover), your XI's projection for the next GW
    (None until the team's data has loaded), and the rank in full and short (floodlit.CSS shows the short one where
    the full one can't fit)."""
    parts = []
    try:
        pts = int(gw_points)
    except (TypeError, ValueError):
        pts = None
    if gw and pts is not None:
        tip = f" title='{safe_text(LIVE_POINTS_HELP.format(gw=int(gw)))}'" if live else ""
        parts.append(f"<span{tip}>{safe_text(nowrap_units(f'GW{int(gw)} {pts} pts'))}</span>")
    if next_gw and projected is not None:
        parts.append(f"<span>GW{int(next_gw)} projected {float(projected):.1f}</span>")
    if rank_text(rank):
        parts.append(f"<span class='rk-full'>{safe_text(rank_text(rank))}</span>"
                     f"<span class='rk-short'>{safe_text(rank_text(rank, short=True))}</span>")
    meta = DOT.join(parts)
    return (f"<div class='fpl-header'><span class='fl-hdr-who'>"
            f"<span class='hdr-team' title='Team {int(team_id)}'>{safe_text(team)}</span>"
            + (f"<span class='fl-meta'>{meta}</span>" if meta else "") + "</span></div>")


def safety_left_out_text(missing: int) -> str:
    """Scout's Safety mode ranks by projected points x start chance: one plain line on the players it
    leaves out for having no start chance yet ('' when it leaves none out)."""
    if missing <= 0:
        return ""
    return (f"{missing} player{'s have' if missing != 1 else ' has'} no start chance yet, "
            f"so Safety leaves {'them' if missing != 1 else 'him'} out.")


def start_text(chance: float | None) -> str:
    """'Starts 85%' from a 0-1 start chance; 'Starts —' when it's missing (never shown as 100%)."""
    try:
        v = float(chance)
    except (TypeError, ValueError):
        return "Starts \u2014"
    return "Starts \u2014" if v != v else f"Starts {round(v * 100):.0f}%"


def fpl_flag_text(chance_of_playing: float | None) -> str:
    """FPL's own chance of playing, worded as FPL does ('75% chance of playing'), only when FPL flags
    the player (FPL leaves it empty, or 100, for a player with no news); '' otherwise."""
    try:
        c = float(chance_of_playing)
    except (TypeError, ValueError):
        return ""
    return "" if c != c or c >= 100 else f"{round(c):.0f}% chance of playing"


def availability_html(start: float | None, chance_of_playing: float | None, start_help: str) -> str:
    """A player's one minutes figure, 'Starts X% ⓘ', plus FPL's flag when FPL flags him."""
    flag = fpl_flag_text(chance_of_playing)
    return (f"<span class='xi-role' title='{safe_text(start_help)}' style='cursor:help;'>"
            f"{safe_text(start_text(start))} &#9432;</span>"
            + (f"<span class='xi-role' style='color:var(--warning);'>{safe_text(flag)}</span>" if flag else ""))


# The ⓘ on the captain's gain: how the pick is made (Cap EV, transfer_maths: 2 x xPts + 0.15 x the high-low gap)
# and what the figure is (tm.captain_gain: the expected points difference).
CAPTAIN_GAIN_FIGURE = ("The figure shown is the expected points difference: the armband counts his points once "
                       "more, so captaining him instead of the next option gains his projection less theirs (twice "
                       "that in a Triple Captain week).")
CAPTAIN_SCORE_HELP = ("The captain is picked on a captain score: his projected points doubled, plus a bonus for "
                      "haul potential (a wider range between his high and low projections). " + CAPTAIN_GAIN_FIGURE)
PROJECTED_POINTS_HELP = "The captain is the player with the most projected points. " + CAPTAIN_GAIN_FIGURE


def captain_gain_text(gain: tuple[str, float, float, str] | None, mult: int = 2) -> tuple[str, str]:
    """('about 1.3 pts more than Gabriel as captain', what the figure is, for an ⓘ) from tm.captain_gain; when the
    pick projects less than the next best (the captain score's bonus for a higher ceiling puts him first), words
    instead of a figure: 'picked for his higher ceiling; Gabriel projects 0.2 more'. ('', '') without a next best."""
    if not gain:
        return "", ""
    name, pts, lead, unit = gain
    help_txt = CAPTAIN_SCORE_HELP if unit == "Cap EV" else PROJECTED_POINTS_HELP
    if lead < 0:
        return f"picked for his higher ceiling; {name} projects {-lead:.1f} more", help_txt
    if lead == 0:
        return f"about level with {name} as captain", help_txt
    return f"about {pts:.1f} pts more than {name} as {'Triple Captain' if int(mult) == 3 else 'captain'}", help_txt


def decision_banner_html(title: str, primary_action: str, reasons: list | None) -> str:
    """One-line HTML for a decision card: the call and its reasons, in one neutral style (no made-up
    confidence or risk figure: I-HO-6, 19 Dec 2026). A reason may be (text, help): an ⓘ shows the help."""
    def item(r) -> str:
        text, help_txt = r if isinstance(r, tuple) else (r, "")
        text = nowrap_units(text)
        info = (f" <span title='{safe_text(help_txt)}' style='cursor:help;'>&#9432;</span>" if help_txt else "")
        return f"<li style='margin:4px 0; color:var(--fl-text-2); font-size:16px; line-height:22px;'>{safe_text(text)}{info}</li>"

    reasons_html = "".join(item(r) for r in (reasons or []))
    return html_one_line(f"""
        <div class='rec-box'>
            <div class='kpi-label'>{safe_text(title)}</div>
            <div style='font-size:22px; font-weight:800; color:var(--text);'>{safe_text(primary_action)}</div>
            <ul style='margin:0.55rem 0 0 1.0rem; padding:0;'>{reasons_html}</ul>
        </div>
        """)


ROTATION_TEXT = "rotation risk"     # a start chance under the app's likely-starter line (tm.VALUE_MIN_START)
DOT = " \u00b7 "                    # the separator between facts on a line
PLANNED_MARK = "\u25b6 "            # the planned week in a chip table


def owned_text(owned: float | None) -> str:
    """FPL's selected-by %, e.g. '12.3% owned', '42% owned' (no '.0'); '' when unknown."""
    try:
        v = float(owned)
    except (TypeError, ValueError):
        return ""
    if v != v:
        return ""
    txt = f"{v:.1f}"
    return f"{txt[:-2] if txt.endswith('.0') else txt}%\u00a0owned"


def free_hit_list_html(rows: list[dict], start_help: str) -> str:
    """The Free Hit squad as a list to enter in FPL (chip_planner.free_hit_rows): two short lines a
    player, so it fits a phone with no sideways scrolling. Line 1: position, name, C / V, keep; line 2:
    club, price, projected points, start chance, rotation risk and FPL's flag in words, ownership."""
    def badge(text: str, tone: str) -> str:
        return (f"<span style='display:inline-block; margin-left:0.35rem; padding:0 0.35rem; border-radius:0.4rem; "
                f"font-size:13px; font-weight:700; border:1px solid var(--{tone}); color:var(--{tone});'>"
                f"{safe_text(text)}</span>")

    def row(r: dict) -> str:
        slot = "" if r["slot"] == "XI" else f"{r['slot']} \u00b7 "
        role = {"C": badge("C captain", "primary"), "V": badge("V vice", "accent")}.get(r["role"], "")
        keep = badge("keep", "muted") if r["keep"] else ""
        facts = [safe_text(r["club"]), f"\u00a3{r['price']:.1f}M", f"{r['pts']:.1f}\u00a0pts",
                 f"<span title='{safe_text(start_help)}' style='cursor:help;'>{safe_text(start_text(r['start']))} &#9432;</span>"]
        if r["rotation"]:
            facts.append(f"<span style='color:var(--warning);'>{ROTATION_TEXT}</span>")
        if r["flag"] is not None:
            facts.append(f"<span style='color:var(--warning);'>{safe_text(fpl_flag_text(r['flag']))}</span>")
        if owned_text(r["owned"]):
            facts.append(safe_text(owned_text(r["owned"])))
        return (f"<div style='padding:0.38rem 0; border-bottom:1px solid var(--line);'>"
                f"<div style='color:var(--text); font-weight:700; overflow-wrap:anywhere;'>"
                f"<span style='color:var(--muted); font-weight:600; display:inline-block; min-width:2.4rem;'>{safe_text(r['pos'])}</span>"
                f"{safe_text(slot)}{safe_text(r['name'])}{role}{keep}</div>"
                f"<div style='color:var(--muted); font-size:13px; padding-left:2.4rem; overflow-wrap:anywhere;'>"
                f"{DOT.join(facts)}</div></div>")

    head = lambda t: f"<div class='fl-card-title' style='margin:12px 0 4px;'>{t}</div>"   # sentence case, no spacing
    xi = "".join(row(r) for r in rows if r["slot"] == "XI")
    bench = "".join(row(r) for r in rows if r["slot"] != "XI")
    return html_one_line(f"<div class='fh-list' style='max-width:100%;'>{head('Starting XI')}{xi}"
                         f"{head('Bench, in autosub order')}{bench}</div>")


def chip_weeks_html(rows: list[dict], chips: tuple[str, ...] = ("Free Hit", "Bench Boost")) -> str:
    """A small table of each chip's gain per GW (chip_planner.chip_week_rows), ▶ on the planned week."""
    cell = "padding:0.25rem 0.6rem; text-align:right; border-bottom:1px solid var(--line);"
    head = "".join(f"<th style='{cell} color:var(--muted); font-weight:600;'>{safe_text(c)}</th>" for c in chips)
    body = "".join(
        f"<tr><td style='{cell} text-align:left; color:var(--muted);'>GW{r['gw']}</td>"
        + "".join(f"<td style='{cell} color:var(--text);{' font-weight:800;' if c in r['planned'] else ''}'>"
                  f"{PLANNED_MARK if c in r['planned'] else ''}+{r[c]:.1f}</td>" for c in chips) + "</tr>"
        for r in rows)
    return html_one_line(f"<table style='border-collapse:collapse; font-size:13px; margin:0.2rem 0 0.4rem;'>"
                         f"<tr><th style='{cell} text-align:left;'></th>{head}</tr>{body}</table>")


def _sign(r: float) -> str:
    return "+" if r > 0 else "\u2212" if r < 0 else ""


def signed(x, dp: int = 1) -> str:
    """The app's one signed number (audit A14-06: five formatters, some with '-', some with '−'): '+1.2', '−0.4' with a
    real minus, '+0.0' (or '0' for a whole number), never '−0.0'; something that isn't a number reads as 0."""
    try:
        r = round(float(x), dp)
    except (TypeError, ValueError):
        r = 0.0
    if r == 0:
        return "0" if dp == 0 else f"+{0:.{dp}f}"
    return f"{_sign(r)}{abs(r):.{dp}f}"


def money_delta(x, dp: int = 1) -> str:
    """A money change: '+£1.9M', '−£0.4M', '£0.0M'."""
    try:
        r = round(float(x), dp)
    except (TypeError, ValueError):
        r = 0.0
    return f"{_sign(r)}\u00a3{abs(r):.{dp}f}M"


AUTOSUB_RULE_TEXT = ("expected from autosubs: when a starter doesn't play, FPL brings on your first bench "
                     "player who did (bench ordered to get the most).")


def autosub_help_text(auto: float, total: float | None = None) -> str:
    """The ⓘ line for an XI total that includes autosubs (tm.xi_total_and_range, unrounded): the XI's own
    points rounded once, as the formation table shows them, and the rest of the shown total from autosubs,
    so the two add up to the total as shown."""
    auto = float(auto or 0.0)
    if total is None:
        return f"{round(auto, 1):.1f} {AUTOSUB_RULE_TEXT}"
    xi_pts = round(float(total) - auto, 1)
    rest = round(round(float(total), 1) - xi_pts, 1) + 0.0     # + 0.0: never -0.0
    return f"{xi_pts:.1f} from your best XI plus {rest:.1f} {AUTOSUB_RULE_TEXT}"


def free_option_text(hits: dict, free_transfers: int, weeks: int = HORIZON_GWS) -> str:
    """What a hit has to beat, each figure beside the move it belongs to (tm.hit_options): the best free
    move, or the two best when the best next GW and the best over the horizon (weeks) are different moves."""
    nxt, five = hits.get("free_next_move"), hits.get("free_horizon_move")
    if int(free_transfers) <= 0 or not (nxt or five):
        return "doing nothing"
    g_next = f"{signed(hits.get('free_next', 0))} pts next GW"
    g_five = f"{signed(hits.get('free_horizon', 0))} over {weeks} GWs"
    if nxt == five:
        return f"your best free move, {nxt}: {g_next}, {g_five}"
    return f"your best free moves: {nxt}, {g_next}; {five}, {g_five}"


def free_hit_record_html(rows: list[dict], baseline: float) -> str:
    """The Free Hit record (Season Tracker): per finished Free Hit GW your points, the squad the app
    would have suggested and your own squad's XI (both scored afterwards with the actual points) and
    the gain the projections gave; an average row with two or more, and the backtest's baseline."""
    cell = "padding:0.25rem 0.5rem; text-align:right; border-bottom:1px solid var(--line);"
    pts = lambda v: "\u2014" if v is None else (f"{float(v):.0f}" if float(v).is_integer() else f"{float(v):.1f}")
    def line(label: str, you, sugg, own, gain, muted: bool = False) -> str:
        tone = "var(--muted)" if muted else "var(--text)"
        vals = [pts(you), pts(sugg), pts(own), "\u2014" if gain is None else signed(gain)]
        return (f"<tr><td style='{cell} text-align:left; color:var(--muted);'>{safe_text(label)}</td>"
                + "".join(f"<td style='{cell} color:{tone};'>{v}</td>" for v in vals) + "</tr>")
    body = []
    for r in rows:
        rv = r.get("review") or {}
        body.append(line(f"GW{r['gw']}", r.get("yours"), rv.get("suggested"), rv.get("own"), rv.get("predicted_gain")))
    reviewed = [r for r in rows if r.get("review")]
    if len(rows) >= 2:
        avg = lambda vals: (sum(vals) / len(vals)) if vals else None
        body.append(line("Average", avg([r["yours"] for r in rows if r.get("yours") is not None]),
                         avg([r["review"]["suggested"] for r in reviewed]), avg([r["review"]["own"] for r in reviewed]),
                         avg([r["review"]["predicted_gain"] for r in reviewed])))
    body.append(line("Backtest", None, baseline, None, None, muted=True))
    head = "".join(f"<th style='{cell} color:var(--muted); font-weight:600;'>{h}</th>"
                   for h in ("", "You", "Suggested", "Your squad", "Gain predicted"))
    return html_one_line(f"<table style='border-collapse:collapse; font-size:13px; margin:0.2rem 0 0.4rem;'>"
                         f"<tr>{head}</tr>{''.join(body)}</table>")


PHONE_TABLE_ROWS = 40     # rows a table shows as stacked cards on a phone; the note under it says how many more


PERCENT_FORMAT = "percent"   # Streamlit's named number format: a 0-1 share shown as a percent (the laptop's "93%")


def cell_text(value, fmt: str | None = None) -> str:
    """One table cell as text: a printf format when the table gives one ('%.1f', '£%.1fM') or PERCENT_FORMAT (a 0-1
    share as a whole percent, '93%'), else up to two decimals without trailing zeros; '—' when empty; never '-0'."""
    if value is None or (isinstance(value, float) and value != value):
        return "\u2014"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (list, tuple)):
        return ", ".join(cell_text(v) for v in value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if fmt == PERCENT_FORMAT:
            return f"{round(float(value) * 100):.0f}%"
        if fmt and "%" in fmt:
            try:
                txt = fmt % value
            except (TypeError, ValueError):
                txt = str(value)
            return txt.replace("-0.0", "0.0") if txt.lstrip("+-\u2212").strip("0.%") == "" else txt
        if isinstance(value, float) and not float(value).is_integer():
            txt = f"{value:.2f}".rstrip("0").rstrip(".")
            return "0" if txt in ("-0", "0", "") else txt
        return str(int(value)) if float(value).is_integer() else str(value)
    return str(value)


LINK_PREFIXES = ("http://", "https://", "data:")   # cell values that are pictures or links, not words
TITLE_COLUMNS = ("Player", "player_name", "Name")   # the column a phone row is titled with, when the table has one


def link_like(values) -> bool:
    """True when every non-empty value is a web or data address (a photo, badge, shirt or link column)."""
    vals = [str(v) for v in values if v is not None and v == v and str(v).strip()]
    return bool(vals) and all(v.startswith(LINK_PREFIXES) for v in vals)


def phone_columns(rows: list[dict], columns: list[str], skip: set | None = None) -> tuple[str | None, list[str]]:
    """(title column, the other columns) for a table's phone rows: picture and link columns (skip, and any whose
    values are addresses) left out; the title is the player's name when the table has it, else the first column."""
    keep = [c for c in columns if c not in (skip or set()) and not link_like(r.get(c) for r in rows)]
    title = next((c for c in TITLE_COLUMNS if c in keep), keep[0] if keep else None)
    return title, [c for c in keep if c != title]


def rows_html(rows: list[dict], columns: list[str], labels: dict | None = None, formats: dict | None = None,
              max_rows: int = PHONE_TABLE_ROWS, skip: set | None = None) -> str:
    """A table as stacked cards for phones (no sideways scroll): each row titled with the player's name (else
    its first column), the other columns as 'label value' pairs that wrap; the same values and formats as the
    laptop's table. Picture and link columns are left out (phone_columns)."""
    labels, formats = labels or {}, formats or {}
    title_col, rest = phone_columns(rows, columns, skip)
    out = [row_html(r, title_col, rest, labels, formats) for r in rows[:max_rows]]
    return "<div class='fl-rows'>" + "".join(out) + rows_note(len(rows), max_rows) + "</div>"


def row_html(row: dict, title_col: str | None, rest: list[str], labels: dict, formats: dict) -> str:
    """One phone row card (rows_html): its title, then the other columns as 'label value' pairs, a number never split
    from its unit ('6 GWs' on one line: nowrap_units, audit A9-04)."""
    title = safe_text(cell_text(row.get(title_col), formats.get(title_col))) if title_col else ""
    kv = "".join(f"<span class='fl-kv'><span class='k'>{safe_text(labels.get(c, c))}</span> "
                 f"{safe_text(nowrap_units(cell_text(row.get(c), formats.get(c))))}</span>" for c in rest
                 if str(row.get(c) if row.get(c) is not None else "-").strip())   # an empty cell: no label alone
    return f"<div class='fl-row'><div class='fl-row-title'>{title}</div>{kv}</div>"


def rows_note(n_rows: int, max_rows: int = PHONE_TABLE_ROWS) -> str:
    """Under a phone's rows: how many of the table's rows it shows, when it can't show them all."""
    return (f"<div class='fl-small'>The first {max_rows} of {n_rows} rows; a laptop shows them all.</div>"
            if n_rows > max_rows else "")


FDR_MIN, FDR_MAX = 1, 5     # FPL's fixture difficulty scale


def fdr_band(difficulty: float) -> int:
    """A difficulty (the app's 1-5 rating, decimals allowed) as FPL's whole-number band, 1 to 5 (halves round up)."""
    return int(min(FDR_MAX, max(FDR_MIN, math.floor(float(difficulty) + 0.5))))


def fdr_chip_html(difficulty: float, home: bool, colours: dict) -> str:
    """'H D3' for a player's next fixture (Home's player details): the app's 1-5 difficulty (decimals) as the Fixtures
    grid shows it, FPL's whole-number band (fdr_band) in its colours (colours: band -> (cell, text)), the exact
    figure on hover. Never cut down (2.92 is D3, not D2; batch 1, A14-03)."""
    band = fdr_band(difficulty)
    bg, fg = colours[band]
    return (f"{'H' if home else 'A'} <span title='Difficulty {float(difficulty):.1f} (1 easy to 5 hard)' "
            f"style='background:{bg};color:{fg};padding:0 0.35rem;border-radius:4px;'>D{band}</span>")


def fixture_grid_html(rows: list[dict], gws: list[int], colours: dict) -> str:
    """The fixture difficulty grid: a row per team (its name on laptops, its short name on phones), a cell per GW
    with the opponent's short name and H or A, in FPL's difficulty colours (colours: band -> (cell, text)); a
    double shows both opponents, a blank shows a dash. rows: {"team", "short", "cells": {gw: [(opp, venue,
    difficulty)]}, "avg": {gw: difficulty}}. Every cell says its fixtures and difficulty on hover."""
    head = "".join(f"<th scope='col'>GW{int(g)}</th>" for g in gws)
    body = []
    for r in rows:
        cells = []
        for g in gws:
            fx = r["cells"].get(g) or []
            if not fx:
                cells.append(f"<td class='fl-fx-blank' title='GW{int(g)}: no game'>\u2013</td>")
                continue
            bg, fg = colours[fdr_band(r["avg"][g])]
            what = " + ".join(f"{o} ({'home' if v == 'H' else 'away'})" for o, v, _ in fx)
            txt = "<br>".join(f"{safe_text(o)}\u00a0{safe_text(v)}" for o, v, _ in fx)
            cells.append(f"<td style='background:{bg};color:{fg};' title='GW{int(g)}: {safe_text(what)}, "
                         f"difficulty {float(r['avg'][g]):.1f}'>{txt}</td>")
        body.append(f"<tr><th scope='row'><span class='fl-fx-long'>{safe_text(r['team'])}</span>"
                    f"<span class='fl-fx-short'>{safe_text(r['short'])}</span></th>{''.join(cells)}</tr>")
    key = "".join(f"<span class='fl-fx-key' style='background:{colours[b][0]};color:{colours[b][1]};'>{b}</span>"
                  for b in range(FDR_MIN, FDR_MAX + 1))
    return (f"<div class='fl-fx'><table><thead><tr><th scope='col'><span class='fl-small'>Team</span></th>{head}"
            f"</tr></thead><tbody>{''.join(body)}</tbody></table>"
            f"<div class='fl-small fl-fx-legend'>Difficulty {key} easy to hard \u00b7 \u2013 no game</div></div>")


STAT_TONES = {"positive": "var(--fl-accent)", "warning": "var(--fl-warn)", "danger": "var(--fl-warn)",
              "neutral": "var(--fl-text)"}   # a stat card's figure colour by its tone


def stat_cards_html(cards: list[dict]) -> str:
    """Stat cards ({"label", "value", "delta", "tone", "help"}) in one grid that fits as many a row as the width
    allows (floodlit.CSS .fl-kpis); a card with help gets an ⓘ; numbers never split from their units."""
    def one(c: dict) -> str:
        info = " <span style='cursor:help;'>&#9432;</span>" if c.get("help") else ""
        colour = STAT_TONES.get(c.get("tone", "neutral"), STAT_TONES["neutral"])
        return (f"<div class='kpi-block' title='{safe_text(c.get('help', ''))}'>"
                f"<div class='kpi-label'>{safe_text(c.get('label', ''))}{info}</div>"
                f"<div class='kpi-value' style='color:{colour};'>{safe_text(nowrap_units(c.get('value', '')))}</div>"
                f"<div class='kpi-delta'>{safe_text(nowrap_units(c.get('delta', '')))}</div></div>")
    return "<div class='fl-kpis'>" + "".join(one(c) for c in cards) + "</div>"


# ── Transfers (step D, 20 Dec 2026) ─────────────────────────────────────────────────────────────────

def plan_gap_text(gap: float) -> str:
    """A plan's gap to the chosen one as its card says it ('level with the chosen plan', '−0.1 pts vs ...'); the
    AI Analyst quotes the same words."""
    return "level with the chosen plan" if round(float(gap), 1) == 0 else f"{signed(gap)}\u00a0pts vs the chosen plan"


def plan_card_html(title: str, first_line: str, total: float, gap: float, chosen: bool, note: str = "",
                   weeks: int = HORIZON_GWS) -> str:
    """One plan the planner solved: its name, its total over its weeks (hits taken off), what it does next GW, and
    'Chosen' or its gap to the chosen plan (an ⓘ says why a plan with more points wasn't chosen)."""
    vs = plan_gap_text(gap)
    tag = ("<span class='fl-pill fl-chosen'>Chosen</span>" if chosen else
           f"<span class='fl-gap'>{vs}"
           + (f" <span title='{safe_text(note)}' style='cursor:help;'>&#9432;</span>" if note else "") + "</span>")
    return (f"<div class='fpl-card fl-card fl-plan{' fl-plan-chosen' if chosen else ''}'><div class='fl-plan-head'>"
            f"<span class='fl-card-title'>{safe_text(title)}</span>{tag}</div>"
            f"<div class='fl-big'>{float(total):.1f}\u00a0pts</div>"
            f"<div class='fl-small'>over {weeks}\u00a0GWs, hits taken off</div>"
            f"<div class='fl-line'>{safe_text(first_line)}</div></div>")


WEEK_FIELDS = ("Chip", "Moves", "Free transfers", "Hit", "Points", "Captain")   # planner.week_rows' columns after GW


def week_plan_html(rows: list[dict], fields: tuple[str, ...] = WEEK_FIELDS) -> str:
    """The plan week by week (planner.week_rows): a table on laptops whose moves wrap (a Wildcard week lists all its
    changes), one card per GW on phones (floodlit.CSS); empty fields are left out of a phone's card. fields: the
    columns after GW (the player page's weeks give their own)."""
    def cell(r, k):
        v = r.get(k)
        txt = f"{float(v):.1f}" if k == "Points" and v not in (None, "") else ("" if v is None else str(v))
        empty = " class='fl-empty'" if not txt.strip() else ""
        return f"<td data-k='{safe_text(k)}'{empty}>{safe_text(txt)}</td>"
    head = "".join(f"<th scope='col'>{safe_text(k)}</th>" for k in ("GW",) + tuple(fields))
    body = "".join(f"<tr><th scope='row'>GW{int(r['GW'])}</th>" + "".join(cell(r, k) for k in fields) + "</tr>"
                   for r in rows)
    return f"<div class='fl-weeks'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


SAME_POINTS = 0.05     # a gap that rounds to 0.0 reads "the same projected points"
SAME_PRICE = 0.05      # a price gap under £0.05M reads "the same price" (FPL prices step by £0.1M)


def close_call_text(chosen: str, alt: str, pts_gap: float, price_gap: float, weeks: int = HORIZON_GWS) -> str:
    """'Jackson or Calvert-Lewin: the same projected points over 6 GWs; Calvert-Lewin is £0.7M cheaper.' The gaps
    are the alternative's less the chosen player's (points over the plan's weeks, price in £m)."""
    if abs(pts_gap) < SAME_POINTS:
        pts = f"the same projected points over {weeks} GWs"
    else:
        pts = f"{alt} {abs(pts_gap):.1f}\u00a0pts {'ahead' if pts_gap > 0 else 'behind'} over {weeks}\u00a0GWs"
    if abs(price_gap) < SAME_PRICE:
        price = "the same price"
    else:
        price = f"{alt} is \u00a3{abs(price_gap):.1f}M {'cheaper' if price_gap < 0 else 'more expensive'}"
    return f"{chosen} or {alt}: {pts}; {price}."


def why_html(out_side: tuple[str, str, str], in_side: tuple[str, str, str], out_rows: list[dict],
             in_rows: list[dict]) -> str:
    """'Why this transfer': the player out and the player in, each (shirt, name, start chance), and per GW of the
    horizon each one's fixture and projected points, with the totals: the unrounded weeks added and rounded once
    (audit A4-04: the rounded weeks added gave 18.8 for his 18.9), so a total can be 0.1 off the weeks shown (its ⓘ)."""
    def head(side, tag):
        shirt, name, start = side
        return (f"<div class='fl-why-who'>{shirt}<span class='fl-side-text'><span class='fl-tag'>{tag}</span>"
                f"<span class='fl-pname-sm'>{safe_text(name)}</span><span class='fl-small'>{safe_text(start)}</span></span></div>")
    one = lambda x: f"{round(float(x), 1) + 0.0:.1f}"   # noqa: E731  never '-0.0'
    body = "".join(
        f"<tr><th scope='row'>GW{int(o['gw'])}</th><td>{safe_text(o['fixture'])} <b>{one(o['pts'])}</b></td>"
        f"<td>{safe_text(i['fixture'])} <b>{one(i['pts'])}</b></td></tr>" for o, i in zip(out_rows, in_rows))
    tot = lambda rows: one(sum(float(r["pts"]) for r in rows))   # noqa: E731
    return (f"<div class='fpl-card fl-card fl-why'><div class='fl-why-heads'>{head(out_side, 'Out')}"
            f"<span class='fl-arrow' aria-hidden='true'>\u2192</span>{head(in_side, 'In')}</div>"
            f"<table><thead><tr><th scope='col'>GW</th><th scope='col'>{safe_text(out_side[1])}</th>"
            f"<th scope='col'>{safe_text(in_side[1])}</th></tr></thead><tbody>{body}</tbody>"
            f"<tfoot><tr><th scope='row' title='{safe_text(WHY_TOTAL_HELP)}'>{len(out_rows)}\u00a0GWs\u00a0&#9432;</th>"
            f"<td><b>{tot(out_rows)}</b></td><td><b>{tot(in_rows)}</b></td></tr></tfoot></table></div>")


WHY_TOTAL_HELP = ("Each week's projected points added before rounding, so a total can be 0.1 more or less than the "
                  "rounded weeks above it added.")


PHOTO_ASPECT = 110 / 140   # FPL's player photos are 110 x 140 px
LOGO_PX = 16               # a club's logo beside its name, at the small text's height


def photo_html(url: str, height: int) -> str:
    """A player's photo, `height` px tall (only for photos the data job found load: photos.py)."""
    return (f"<img class='fl-photo' src='{safe_text(url)}' alt='' width='{round(height * PHOTO_ASPECT)}' "
            f"height='{int(height)}'>")


def logo_html(url: str, size: int = LOGO_PX) -> str:
    """A club's logo beside its name (only logos the data job found load)."""
    return f"<img class='fl-logo' src='{safe_text(url)}' alt='' width='{int(size)}' height='{int(size)}'>"


def identity_html(picture: str, name: str, club: str, subtitle: str = "", logo: str = "") -> str:
    """A player's name with his picture (photo or club shirt), his club under it (with its logo when given) and
    an optional line."""
    return (f"<div class='entity-line'>{picture}<div class='fl-side-text'>"
            f"<span class='fl-pname-sm'>{safe_text(name)}</span>"
            f"<span class='fl-small'>{logo_html(logo) if logo else ''}{safe_text(club)}</span>"
            + (f"<span class='fl-small'>{safe_text(nowrap_units(subtitle))}</span>" if subtitle else "") + "</div></div>")


# ── Home (step C, 20 Dec 2026) ───────────────────────────────────────────────────────────────────────

def deadline_long_text(deadline: datetime, tz_name: str | None) -> str:
    """'Deadline Saturday 26 December at 06:00 EST' in the viewer's time zone, named (zone_text: a shared screenshot
    or a device set to another zone said nothing of it, audit A10-04); UTC when the zone is unknown. 'at 06:00 EST'
    stays on one line (a 360 px phone wraps the line before it)."""
    try:
        local = deadline.astimezone(ZoneInfo(str(tz_name)))
    except (ZoneInfoNotFoundError, ValueError, TypeError):
        local = deadline.astimezone(timezone.utc)
    return f"Deadline {local:%A} {local.day} {local:%B} at\u00a0{local:%H:%M}\u00a0{zone_text(local)}"


def zone_text(local: datetime) -> str:
    """A time's zone in a few letters: its short name ('GMT', 'EST', 'IST', 'UTC'), else its offset from UTC
    ('UTC+4', 'UTC+5:30', 'UTC\u22123') for a zone whose short name is only a number."""
    name = local.tzname() or ""
    if name.isalpha():
        return name
    minutes = round((local.utcoffset() or timedelta(0)).total_seconds() / 60)
    sign = "+" if minutes >= 0 else "\u2212"
    h, m = divmod(abs(minutes), 60)
    return f"UTC{sign}{h}" + (f":{m:02d}" if m else "")


def move_row_html(out_shirt: str, out_name: str, out_start: str, in_shirt: str, in_name: str, in_start: str) -> str:
    """One planned move on Home's transfer card: Out → In, each with its shirt and start chance."""
    def side(shirt, name, start, tag):
        return (f"<span class='fl-side'>{shirt}<span class='fl-side-text'>"
                f"<span class='fl-pname'>{safe_text(name)}</span>"
                f"<span class='fl-small'><span class='fl-tag'>{tag}</span> \u00b7 {safe_text(start)}</span></span></span>")
    return (f"<span class='fl-move'>{side(out_shirt, out_name, out_start, 'Out')}"
            f"<span class='fl-arrow' aria-hidden='true'>\u2192</span>{side(in_shirt, in_name, in_start, 'In')}</span>")


@dataclass(frozen=True)
class CardLine:
    """A call card line that phones shorten, so Home's three calls fit a phone's first screen (audit A9-03): more, the
    rest of the line, and a wide_only line show only on screens wider than a phone's (floodlit's .fl-wide-only)."""
    text: str
    more: str = ""
    wide_only: bool = False


def call_card_html(title: str, call: str, lines: list, extra_html: str = "", value_color: str = "") -> str:
    """A Home call card: its title, the call, then its lines (text, (text, help) for an ⓘ, or a CardLine), then any
    extra HTML (the moves: phones then hide the first line, the same moves in words). The markup Home's tests read:
    kpi-label, home-decision-value, home-decision-sub."""
    def line(x, first: bool) -> str:
        cut = x if isinstance(x, CardLine) else CardLine(x[0] if isinstance(x, tuple) else x)
        help_txt = x[1] if isinstance(x, tuple) else ""
        text = safe_text(nowrap_units(cut.text)) + (
            f"<span class='fl-wide-only'>{safe_text(nowrap_units(cut.more))}</span>" if cut.more else "")
        cls = ("fl-move-text " if first and extra_html else "") + ("fl-wide-only " if cut.wide_only else "") \
            + "home-decision-sub"
        if help_txt:
            return f"<div class='{cls}' title='{safe_text(help_txt)}'>{text} &#9432;</div>"
        return f"<div class='{cls}'>{text}</div>"
    shown = [x for x in lines if x and (x.text if isinstance(x, CardLine) else x[0] if isinstance(x, tuple) else x)]
    return (f"<div class='fpl-card home-decision-card'><div class='kpi-label'>{safe_text(title)}</div>"
            f"<div class='home-decision-value'"
            + (f" style='color:{safe_text(value_color)};'" if value_color else "") + f">{safe_text(call)}</div>"
            + "".join(line(x, k == 0) for k, x in enumerate(shown))
            + (f"<div class='fl-moves'>{extra_html}</div>" if extra_html else "") + "</div>")


def money_card_html(bank: float, team_value: float | None, available: float, available_help: str,
                    free_transfers: int) -> str:
    """Home's Money card: bank, team value, money available (its ⓘ) and free transfers."""
    ft = int(free_transfers)
    items = [("Bank", f"\u00a3{float(bank):.1f}M", ""),
             ("Team value", f"\u00a3{float(team_value):.1f}M" if team_value else "\u2014",
              "FPL's team value: every player at today's price, plus the bank."),
             ("Money available", f"\u00a3{float(available):.1f}M", available_help),
             ("Free transfers", str(ft), "")]
    cells = "".join(
        f"<div class='fl-stat'><div class='fl-small'>{safe_text(k)}"
        + (f" <span title='{safe_text(h)}' style='cursor:help;'>&#9432;</span>" if h else "")
        + f"</div><div class='fl-big'>{safe_text(v)}</div></div>" for k, v, h in items)
    return f"<div class='fpl-card fl-card'><div class='fl-card-title'>Money</div><div class='fl-stats'>{cells}</div></div>"


def worth_a_look_html(rows: list[tuple[str, str]], news_rows: list[dict] | None = None) -> str:
    """Home's 'Worth a look': each player with a plain reason, then news on the squad that FPL hasn't caught
    up with (news.ahead_of_fpl), or a line saying there is nobody."""
    body = "".join(f"<li><span class='fl-dot' aria-hidden='true'></span><b>{safe_text(n)}</b>: {safe_text(why)}</li>"
                   for n, why in rows)
    body += "".join(f"<li><span class='fl-dot' aria-hidden='true'></span>{news_fact_html(r)}</li>"
                    for r in news_rows or [])
    return (f"<div class='fpl-card fl-card'><div class='fl-card-title'>Worth a look</div>"
            f"<ul class='fl-list'>{body or '<li>Nobody below the likely-starter line or flagged by FPL.</li>'}"
            "</ul></div>")


def news_fact_html(row: dict) -> str:
    """One news fact: the name before its colon in bold, the source and how long ago in small type, and the
    line for news FPL's flag doesn't show yet."""
    fact = str(row.get("fact") or "")
    name, sep, rest = fact.partition(": ")
    text = f"<b>{safe_text(name)}</b>: {safe_text(rest)}" if sep else safe_text(fact)
    when = " \u00b7 ".join(x for x in (row.get("source"), row.get("ago")) if x)
    return (text + (f" <span class='fl-small'>\u00b7 {safe_text(when)}</span>" if when else "")
            + (f"<div class='fl-small fl-warn'>{safe_text(row['flag'])}</div>" if row.get("flag") else ""))


NEWS_STYLE = ("<style>.fl-news{width:100%;border-collapse:collapse;font-size:15px;line-height:21px}"
              ".fl-news th{text-align:left;color:var(--fl-text-2);font-weight:600;font-size:13px;padding:6px 10px;"
              "border-bottom:1px solid var(--fl-border)}.fl-news td{vertical-align:top;padding:8px 10px;"
              "border-bottom:1px solid var(--fl-border);color:var(--fl-text);overflow-wrap:anywhere}"
              ".fl-news td.fl-nowrap{white-space:nowrap}"
              ".fl-row a.fl-read{display:inline-block;min-height:44px;min-width:44px;line-height:44px}</style>")


def _link(url: str) -> str:
    """'Read' linking to the story (web pages only), or a dash."""
    return (f"<a class='fl-read' href='{safe_text(url)}' target='_blank' rel='noopener noreferrer'>Read</a>"
            if str(url or "").startswith(("https://", "http://")) else "\u2014")


def news_table_html(rows: list[dict]) -> str:
    """The News view on a laptop: a table that wraps (nothing cut off): player, the fact, FPL's flag, source,
    when, link."""
    head = "".join(f"<th>{h}</th>" for h in ("Player", "News", "FPL", "Source", "When", "Link"))
    body = "".join(
        f"<tr><td>{safe_text(r['player'])}<div class='fl-small'>{safe_text(r['club'])}</div></td>"
        f"<td>{news_fact_html({**r, 'source': '', 'ago': ''})}</td><td class='fl-nowrap'>{safe_text(r['fpl'])}</td>"
        f"<td>{safe_text(r['source'])}</td><td class='fl-nowrap'>{safe_text(r['ago'])}</td>"
        f"<td class='fl-nowrap'>{_link(r['link'])}</td></tr>" for r in rows)
    return f"{NEWS_STYLE}<table class='fl-news'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def news_rows_html(rows: list[dict]) -> str:
    """The News view on a phone: one card per fact (no sideways scroll): the player and club, the fact, then
    FPL's flag, the source, when and the link."""
    out = [f"<div class='fl-row'><div class='fl-row-title'>{safe_text(r['player'])} "
           f"<span class='fl-small'>{safe_text(r['club'])}</span></div>"
           f"<div>{news_fact_html({**r, 'source': '', 'ago': ''})}</div>"
           f"<span class='fl-kv'><span class='k'>FPL</span> {safe_text(r['fpl'])}</span>"
           f"<span class='fl-kv'>{safe_text(r['source'])} \u00b7 {safe_text(r['ago'])}</span>"
           f"<span class='fl-kv'>{_link(r['link'])}</span></div>" for r in rows]
    return NEWS_STYLE + "<div class='fl-rows'>" + "".join(out) + "</div>"


# ── The AI Analyst (Floodlit look) ───────────────────────────────────────────────────────────────

def alerts_html(alerts: list[dict]) -> str:
    """The analyst's alerts as one Floodlit card: a dot (orange for critical and warning) and the words."""
    dot = "<span class='fl-dot' aria-hidden='true'></span>"
    items = "".join(
        f"<li>{dot if a.get('level') in ('critical', 'warning') else ''}"
        f"<b>{safe_text(a.get('title', ''))}</b>: {safe_text(a.get('message', ''))}</li>" for a in alerts)
    return f"<div class='fpl-card fl-card'><div class='fl-card-title'>Worth knowing</div><ul class='fl-list'>{items}</ul></div>"


def sources_html(sources: list[dict]) -> str:
    """'Sources used: The app's figures (data 20 Dec 12:53 UTC) · BBC (2h ago) · FPL (3h ago)' under an answer."""
    parts = [f"{safe_text(s.get('name', ''))} ({safe_text(s.get('when', ''))})" if s.get("when")
             else safe_text(s.get("name", "")) for s in sources]
    return f"<div class='fl-small'>Sources used: {' &middot; '.join(parts)}</div>" if parts else ""


QUESTIONS_HELP = ("The AI runs on a free allowance shared by everyone: each visit gets up to {cap} questions, "
                  "fewer when the day's allowance runs low. A busy answer doesn't count.")


def questions_left_html(left: int, cap: int) -> str:
    """How many questions this visit has left, with an ⓘ on why there's a number."""
    help_txt = safe_text(QUESTIONS_HELP.format(cap=int(cap)))
    if left <= 0:
        text = "No questions left for now: the free AI allowance is shared. Try again later."
    else:
        text = f"{int(left)} question{'s' if left != 1 else ''} left on this visit"
    return f"<div class='fl-small' title='{help_txt}' style='cursor:help;'>{safe_text(text)} &#9432;</div>"


WHY_CAPTAIN_MISSING = "The numbers behind each option come with the next data update."
DETAILS_MISSING = "The numbers behind it come with the next data update."     # the player page, before the file
NO_GAME = "No game this GW."


def why_captain_lines(row: dict) -> list[str]:
    """One option's lines for Why this captain (captain_view.why_rows): per fixture next GW, the opponent and venue
    with his team's expected goals and his chance to score, then the opponent's goals and expected goals conceded over
    its last games; then his last scores. 'No game next GW' in a blank."""
    lines = []
    for f in row.get("fixtures", []):
        venue = "H" if f["home"] else "A"
        lines.append(f"v {f['opp']} ({venue}) \u00b7 his team's expected goals {f['team_xg']:.1f} \u00b7 "
                     f"{round(100 * f['p_score'])}% to score")
        if f.get("opp_games"):
            lines.append(f"{f['opp']} conceded {f['opp_gc']} (expected {f['opp_xgc']:.1f}) in their last {f['opp_games']}")
    if not row.get("fixtures"):
        lines.append("No game next GW")
    scores = str(row.get("last5") or "").split()
    if scores:      # fewer than 5 for a player with fewer games: the label says how many
        lines.append(f"Last {len(scores)} scores: " + " \u00b7 ".join(scores))
    return lines


def why_captain_html(rows: list[dict], names: dict, captain_id: int | None) -> str:
    """Why this captain: the top options (best first, the pick marked C), each with why_captain_lines; one plain line
    when the data job hasn't written the details yet. Display only."""
    if not any(r.get("fixtures") or r.get("last5") for r in rows):
        return f"<div class='fl-small'>{safe_text(WHY_CAPTAIN_MISSING)}</div>"
    items = []
    for r in rows:
        mark = " <span class='fl-tag'>C</span>" if r["pid"] == captain_id else ""
        body = "".join(f"<div class='fl-small'>{safe_text(nowrap_units(t))}</div>" for t in why_captain_lines(r))
        items.append(f"<div class='fl-why-cap'><div class='fl-pname-sm'>{safe_text(names.get(r['pid'], str(r['pid'])))}"
                     f"{mark}</div>{body}</div>")
    return "<div class='fl-why-caps'>" + "".join(items) + "</div>"


PLAYER_WEEK_FIELDS = ("Opponent", "xPts", "Starts")     # the player page's next 8 GWs, after GW
MODEL_VS_SHOWN = ("The parts are the match model's. The xPts shown ({shown}) is that model rescaled to past actual "
                  "points and blended with recent form, so the two can differ.")


def season_stats_html(rows: list[dict]) -> str:
    """The player page's season so far (player_view.season_stats): each FPL total, its rate per 90 under it."""
    def total(r):
        if r["total"] is None:
            return "\u2014"
        return f"{r['total']:.1f}" if r["stat"] in ("xG", "xA") else f"{r['total']:.0f}"
    cells = "".join(f"<div class='fl-stat'><div class='fl-small'>{safe_text(r['stat'])}</div>"
                    f"<div class='fl-big'>{total(r)}</div>"
                    + (f"<div class='fl-small'>{r['per90']:.2f} per\u00a090</div>" if r["per90"] is not None else "")
                    + "</div>" for r in rows)
    return f"<div class='fpl-card fl-card'><div class='fl-card-title'>This season</div><div class='fl-stats'>{cells}</div></div>"


def why_number_html(why: dict | None, short: dict, gw: int, missing: str) -> str:
    """Why this number (player_view.why_number): per fixture in GW gw his chances to start, score and assist, his
    team's clean-sheet chance and a keeper's expected saves, then the model's points by part, and one line from
    their sum to the xPts shown (its \u24d8 says what the step is). missing: the one plain line when there are no
    parts to show."""
    head = f"<div class='fl-card-title'>Why this number: GW{int(gw)}</div>"
    if not why:
        return f"<div class='fpl-card fl-card'>{head}<div class='fl-small'>{safe_text(missing)}</div></div>"
    lines = []
    for f in why["fixtures"]:
        opp = short.get(f["opp"], str(f["opp"])) if f["opp"] is not None else ""
        bits = [f"v {opp} ({'H' if f['home'] else 'A'})", f"Starts {round(100 * f['p_start'])}%",
                f"{round(100 * f['p_score'])}% to score", f"{round(100 * f['p_assist'])}% to assist",
                f"clean sheet {round(100 * f['team_cs'])}%"]
        if f["exp_saves"] >= 0.05:
            bits.append(f"{f['exp_saves']:.1f} saves expected")
        lines.append(f"<div class='fl-line'>{safe_text(nowrap_units(DOT.join(bits)))}</div>")
    cells = "".join(f"<div class='fl-stat'><div class='fl-small'>{safe_text(k)}</div><div class='fl-big'>{signed(v)}</div></div>"
                    for k, v in why["parts"])
    shown = f"{float(why['shown']):.1f}"
    note = safe_text(MODEL_VS_SHOWN.format(shown=shown))
    to_shown = DOT.join([f"Parts add to {float(why['total']):.1f}",
                         f"blended with recent form and calibration {signed(why['gap'])}", f"shown {shown}"])
    return (f"<div class='fpl-card fl-card'>{head}{''.join(lines)}<div class='fl-stats'>{cells}</div>"
            f"<div class='fl-small' style='margin-top:8px;'>{safe_text(to_shown)} "
            f"<span title='{note}' style='cursor:help;'>&#9432;</span></div></div>")


def player_details_html(name: str, shirt: str, club: str, position: str, price: float, sell: float | None,
                        start: str, flag: str, news: str, fixtures: list[tuple[str, str, str]],
                        points: list[tuple[str, str]], news_rows: list[dict] | None = None, logo: str = "",
                        why: list[str] | None = None, top1k: str = "") -> str:
    """A player's details on Home's pitch: club and position, price now and selling price, start chance and
    FPL's flag, how many of the top 1,000 own him (top1k.owned_line, when there is one), the next 3 fixtures with
    FPL's difficulty in words, projected points for the next 3 GWs, and his latest news facts (news.player_news)
    with their sources and times."""
    why_html = ("<div class='fl-card-title'>Why this captain</div>"
                + "".join(f"<div class='fl-small'>{safe_text(nowrap_units(t))}</div>" for t in why)) if why else ""
    latest = ("<div class='fl-card-title'>Latest news</div><ul class='fl-list'>"
              + "".join(f"<li>{news_fact_html(r)}</li>" for r in news_rows) + "</ul>") if news_rows else ""
    fx = "".join(f"<li><span class='fl-small'>{safe_text(g)}</span> {safe_text(opp)} "
                 f"<span class='fl-fdr'>{safe_text(d)}</span></li>" for g, opp, d in fixtures)
    pts = "".join(f"<li><span class='fl-small'>{safe_text(g)}</span> <b>{safe_text(p)}</b></li>" for g, p in points)
    money = f"Price now \u00a3{float(price):.1f}M" + (f" \u00b7 Sells for \u00a3{float(sell):.1f}M" if sell else "")
    return ("<div class='fpl-card fl-card fl-details'>"
            f"<div class='fl-details-head'>{shirt}<div><div class='fl-pname-big'>{safe_text(name)}</div>"
            f"<div class='fl-small'>{logo_html(logo) if logo else ''}{safe_text(club)} \u00b7 {safe_text(position)}</div></div></div>"
            f"<div class='fl-line'>{safe_text(money)}</div>"
            f"<div class='fl-line'>{safe_text(start)}"
            + (f" \u00b7 <span class='fl-warn'>{safe_text(flag)}</span>" if flag else "") + "</div>"
            + (f"<div class='fl-small'>{safe_text(news)}</div>" if news else "")
            + (f"<div class='fl-small'>{safe_text(nowrap_units(top1k))}</div>" if top1k else "")
            + f"<div class='fl-cols'><div><div class='fl-card-title'>Next 3 fixtures</div><ul class='fl-list'>{fx}</ul></div>"
            f"<div><div class='fl-card-title'>Projected points</div><ul class='fl-list'>{pts}</ul></div></div>{why_html}{latest}</div>")


def notice_html(text: str) -> str:
    """A page's one plain line in a card, as HTML: st.info's look, but it comes with the page's CSS (drawn in the page's
    top slot: fpl_dashboard.notice_in_top_slot), so it's never painted unstyled first and then moved."""
    return f"<div class='fl-notice'>{safe_text(nowrap_units(text))}</div>"


FPL_SLOW_TEXT = "FPL is slow to answer: still trying."
NO_CALL = "NO CALL"      # a call card when its call couldn't be worked out (said plainly, never shown as a call)
TRANSFER_CALL_FAILED = "The transfer call couldn't be worked out right now. Try again in a minute."
NO_PLAN_TEXT = ("The week-by-week plan couldn't be made right now, so there's no transfer call. Try again in a minute.")
BACKUP_CHIPS_TEXT = "Today's projections are from the backup model; the chip plan returns with the next update"


def plan_wait_html(horizon: int, loading: bool | None = None) -> str:
    """The placeholder while the week-by-week plan is made (5-10 s the first time): the three call cards,
    empty, and one line saying what's happening. loading True: the team's data is still coming from FPL, and the line
    says FPL_SLOW_TEXT if it still is FPL_SLOW_S seconds on (floodlit's .fl-slow, audit A8-03); False: the data is in
    (Home draws it again), the words' room kept, never shown, so nothing below moves; None: neither."""
    card = ("<div class='fpl-card fl-card fl-wait'><div class='kpi-label'>{t}</div><div class='fl-skel'></div>"
            "<div class='fl-skel fl-skel-short'></div></div>")
    slow = "" if loading is None else \
        f" <span class='{'fl-slow' if loading else 'fl-slow fl-slow-done'}'>{FPL_SLOW_TEXT}</span>"
    return ("<div class='fl-wait-wrap' role='status'><div class='fl-small'>Working out your plan for the next "
            f"{int(horizon)} GWs (a few seconds the first time)\u2026{slow}</div>"
            + "".join(card.format(t=t) for t in ("Transfer", "Captain", "Chips")) + "</div>")
