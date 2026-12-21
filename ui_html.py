"""Small pure helpers that build the pages' text and HTML for st.markdown.

st.markdown reads its text as Markdown: a blank (or whitespace-only) line ends an HTML block, and an
indented line after it becomes a code block, so the page shows raw "<div ..." text (audit I-DL-2).
Every multi-line HTML string goes through html_one_line() before it reaches st.markdown.
"""
from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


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


def html_one_line(html: str) -> str:
    """Join an HTML string onto one line: strip each line, drop blank ones, join with spaces."""
    return " ".join(line.strip() for line in str(html).splitlines() if line.strip())


DEADLINE_AMBER_HOURS = 24   # the header's countdown turns amber in the last day before the deadline
DEADLINE_RED_HOURS = 3      # and red in the last 3 hours (UI audit, track 1 step 1.1)


def countdown_text(minutes: float) -> str:
    """Time left in words: '42m', '5h 12m', or '6d 17h' from a day up."""
    m = max(0, int(float(minutes)))
    return f"{m // 1440}d {m % 1440 // 60}h" if m >= 1440 else age_text(m)


def deadline_status(deadline: datetime, now: datetime, tz_name: str | None) -> tuple[str, str]:
    """('Deadline Fri 26 Dec 11:00 · 6d 17h left', tone) in the viewer's time zone (UTC, and said so,
    when it's unknown); tone 'ok', 'amber' under DEADLINE_AMBER_HOURS, 'red' under DEADLINE_RED_HOURS,
    or 'passed'."""
    left = (deadline - now).total_seconds() / 60.0
    if left < 0:
        return "Deadline passed", "passed"
    try:
        local, zone = deadline.astimezone(ZoneInfo(str(tz_name))), ""
    except (ZoneInfoNotFoundError, ValueError, TypeError):
        local, zone = deadline.astimezone(timezone.utc), " UTC"
    tone = "red" if left < DEADLINE_RED_HOURS * 60 else "amber" if left < DEADLINE_AMBER_HOURS * 60 else "ok"
    return f"Deadline {local:%a %d %b %H:%M}{zone} \u00b7 {countdown_text(left)} left", tone


def team_label(name: str | None, team_id: int) -> str:
    """The team's name from FPL, or 'Team 5558831' when FPL didn't give one."""
    return str(name).strip() if name and str(name).strip() else f"Team {int(team_id)}"


def header_html(page: str, team: str, team_id: int, gw: int, deadline_text: str, deadline_tone: str,
                bank: float, free_transfers: int, data_label: str, data_tone: str) -> str:
    """Home's status line under the title: page, team (its ID on hover), GW, the deadline countdown, bank
    and free transfers, the data status; tones as classes (hdr-amber, hdr-red, hdr-fresh, ...) next to the
    words. (The team's own header is team_header_html.)"""
    ft = int(free_transfers)
    parts = [f"<span class='hdr-team' title='Team {int(team_id)}'>{safe_text(team)}</span>", f"GW{int(gw)}",
             f"<span class='hdr-{safe_text(deadline_tone)}'>{safe_text(deadline_text)}</span>" if deadline_text else "",
             f"Bank \u00a3{float(bank):.1f}M", f"{ft} FT{'s' if ft != 1 else ''}",
             f"<span class='hdr-{safe_text(data_tone)}'>{safe_text(data_label)}</span>" if data_label else ""]
    return (f"<div class='fpl-status'><span class='hdr-page'>{safe_text(page)}</span>"
            + "".join(f"<span class='hdr-item'>{p}</span>" for p in parts if p) + "</div>")


def money_line_html(bank: float, free_transfers: int) -> str:
    """The top of Transfers: 'Bank £0.7M · 1 free transfer' (Settings changes either)."""
    ft = int(free_transfers)
    return (f"<div class='fpl-status'><span class='hdr-item'>Bank \u00a3{float(bank):.1f}M</span>"
            f"<span class='hdr-item'>{ft} free transfer{'s' if ft != 1 else ''}</span></div>")


def rank_text(rank) -> str:
    """'Rank 1,234,567' from FPL's overall rank; '' before the team has one."""
    try:
        r = int(rank)
    except (TypeError, ValueError):
        return ""
    return f"Rank {r:,}" if r > 0 else ""


def points_text(points) -> str:
    """'1,021 pts' from FPL's overall points; '' when FPL gave none."""
    try:
        return f"{int(points):,} pts"
    except (TypeError, ValueError):
        return ""


def team_header_html(team: str, team_id: int, points, rank, gw: int, countdown: str, deadline_text: str,
                     tone: str) -> str:
    """The team's header, once a page (laptop: the top bar's right side; phone: the compact header): the team's
    name (its ID on hover), FPL's overall points and rank, and the deadline countdown pill."""
    meta = " \u00b7 ".join(p for p in (points_text(points), rank_text(rank)) if p)
    pill = f"GW{int(gw)} \u00b7 {countdown}" if countdown else f"GW{int(gw)}"
    return (f"<div class='fpl-header'><span class='hdr-team' title='Team {int(team_id)}'>{safe_text(team)}</span>"
            + (f"<span class='fl-meta'>{safe_text(meta)}</span>" if meta else "")
            + f"<span class='fl-pill hdr-{safe_text(tone)}' title='{safe_text(deadline_text)}'>{safe_text(pill)}</span>"
            + "</div>")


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


# The ⓘ on the captain's lead: Cap EV in plain words (transfer_maths: 2 x xPts + 0.15 x the high-low gap).
CAPTAIN_SCORE_HELP = ("The captain score: double his projected points, plus a little for a wider range of "
                      "outcomes.")
PROJECTED_POINTS_HELP = "Projected points next GW."


def captain_gap_text(margin: tuple[str, float, str] | None) -> tuple[str, str]:
    """('2.5 ahead of Ødegaard, the next best', what the number is, for an ⓘ) from tm.captain_margin;
    ('', '') without a next-best captain."""
    if not margin:
        return "", ""
    name, gap, unit = margin
    return (f"{gap:.1f} ahead of {name}, the next best",
            CAPTAIN_SCORE_HELP if unit == "Cap EV" else PROJECTED_POINTS_HELP)


def decision_banner_html(title: str, primary_action: str, reasons: list | None) -> str:
    """One-line HTML for a decision card: the call and its reasons, in one neutral style (no made-up
    confidence or risk figure: I-HO-6, 19 Dec 2026). A reason may be (text, help): an ⓘ shows the help."""
    def item(r) -> str:
        text, help_txt = r if isinstance(r, tuple) else (r, "")
        info = (f" <span title='{safe_text(help_txt)}' style='cursor:help;'>&#9432;</span>" if help_txt else "")
        return f"<li style='margin:0.15rem 0; color:var(--muted); font-size:0.82rem;'>{safe_text(text)}{info}</li>"

    reasons_html = "".join(item(r) for r in (reasons or []))
    return html_one_line(f"""
        <div class='rec-box'>
            <div class='kpi-label'>{safe_text(title)}</div>
            <div style='font-size:1.15rem; font-weight:800; color:var(--text);'>{safe_text(primary_action)}</div>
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
    return f"{txt[:-2] if txt.endswith('.0') else txt}% owned"


def free_hit_list_html(rows: list[dict], start_help: str) -> str:
    """The Free Hit squad as a list to enter in FPL (chip_planner.free_hit_rows): two short lines a
    player, so it fits a phone with no sideways scrolling. Line 1: position, name, C / V, keep; line 2:
    club, price, projected points, start chance, rotation risk and FPL's flag in words, ownership."""
    def badge(text: str, tone: str) -> str:
        return (f"<span style='display:inline-block; margin-left:0.35rem; padding:0 0.35rem; border-radius:0.4rem; "
                f"font-size:0.8125rem; font-weight:700; border:1px solid var(--{tone}); color:var(--{tone});'>"
                f"{safe_text(text)}</span>")

    def row(r: dict) -> str:
        slot = "" if r["slot"] == "XI" else f"{r['slot']} \u00b7 "
        role = {"C": badge("C captain", "primary"), "V": badge("V vice", "accent")}.get(r["role"], "")
        keep = badge("keep", "muted") if r["keep"] else ""
        facts = [safe_text(r["club"]), f"\u00a3{r['price']:.1f}M", f"{r['pts']:.1f} pts",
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
                f"<div style='color:var(--muted); font-size:0.82rem; padding-left:2.4rem; overflow-wrap:anywhere;'>"
                f"{DOT.join(facts)}</div></div>")

    head = lambda t: (f"<div style='color:var(--muted); font-size:0.8125rem; font-weight:700; letter-spacing:0.06em; "
                      f"text-transform:uppercase; margin:0.6rem 0 0.1rem;'>{t}</div>")
    xi = "".join(row(r) for r in rows if r["slot"] == "XI")
    bench = "".join(row(r) for r in rows if r["slot"] != "XI")
    return html_one_line(f"<div class='fh-list' style='max-width:100%;'>{head('Starting XI')}{xi}"
                         f"{head('Bench, in autosub order')}{bench}</div>")


def free_hit_copy_text(rows: list[dict], gw: int, summary: dict) -> str:
    """A plain-text copy of the Free Hit list to paste, or to follow on the FPL app."""
    def line(r: dict) -> str:
        tag = {"C": " (C)", "V": " (V)"}.get(r["role"], "") + (" keep" if r["keep"] else "")
        return f"{r['pos']:<3} {r['name']} ({r['club']}) \u00a3{r['price']:.1f}M{tag}"
    out = [f"Free Hit GW{gw}: {summary['total']:.1f} pts projected, \u00a3{summary['cost']:.1f}M of "
           f"\u00a3{summary['budget']:.1f}M", ""]
    out += [line(r) for r in rows if r["slot"] == "XI"]
    out += ["", "Bench (goalkeeper, then subs in order):"]
    out += [line(r) if r["slot"] == "Bench GK" else f"{r['slot']}: {line(r)}" for r in rows if r["slot"] != "XI"]
    return "\n".join(out)


def chip_weeks_html(rows: list[dict], chips: tuple[str, ...] = ("Free Hit", "Bench Boost")) -> str:
    """A small table of each chip's gain per GW (chip_planner.chip_week_rows), ▶ on the planned week."""
    cell = "padding:0.25rem 0.6rem; text-align:right; border-bottom:1px solid var(--line);"
    head = "".join(f"<th style='{cell} color:var(--muted); font-weight:600;'>{safe_text(c)}</th>" for c in chips)
    body = "".join(
        f"<tr><td style='{cell} text-align:left; color:var(--muted);'>GW{r['gw']}</td>"
        + "".join(f"<td style='{cell} color:var(--text);{' font-weight:800;' if c in r['planned'] else ''}'>"
                  f"{PLANNED_MARK if c in r['planned'] else ''}+{r[c]:.1f}</td>" for c in chips) + "</tr>"
        for r in rows)
    return html_one_line(f"<table style='border-collapse:collapse; font-size:0.88rem; margin:0.2rem 0 0.4rem;'>"
                         f"<tr><th style='{cell} text-align:left;'></th>{head}</tr>{body}</table>")


def _signed_1(v: float) -> str:
    """'+6.8' / '\u22121.2', never '-0.0'."""
    v = round(float(v), 1)
    return "+0.0" if v == 0 else (f"+{v:.1f}" if v > 0 else f"\u2212{abs(v):.1f}")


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


def free_option_text(hits: dict, free_transfers: int) -> str:
    """What a hit has to beat, each figure beside the move it belongs to (tm.hit_options): the best free
    move, or the two best when the best next GW and the best over 5 GWs are different moves."""
    nxt, five = hits.get("free_next_move"), hits.get("free_5gw_move")
    if int(free_transfers) <= 0 or not (nxt or five):
        return "doing nothing"
    g_next = f"{_signed_1(hits.get('free_next', 0))} pts next GW"
    g_five = f"{_signed_1(hits.get('free_5gw', 0))} over 5 GWs"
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
        vals = [pts(you), pts(sugg), pts(own), "\u2014" if gain is None else _signed_1(gain)]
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
    return html_one_line(f"<table style='border-collapse:collapse; font-size:0.88rem; margin:0.2rem 0 0.4rem;'>"
                         f"<tr>{head}</tr>{''.join(body)}</table>")


PHONE_TABLE_ROWS = 40     # rows a table shows as stacked cards on a phone; the note under it says how many more


def cell_text(value, fmt: str | None = None) -> str:
    """One table cell as text: a printf format when the table gives one ('%.1f', '£%.1fM'), else up to two
    decimals without trailing zeros; '—' when empty; never '-0'."""
    if value is None or (isinstance(value, float) and value != value):
        return "\u2014"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (list, tuple)):
        return ", ".join(cell_text(v) for v in value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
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


def rows_html(rows: list[dict], columns: list[str], labels: dict | None = None, formats: dict | None = None,
              max_rows: int = PHONE_TABLE_ROWS) -> str:
    """A table as stacked cards for phones (no sideways scroll): each row's first column as its title, the
    other columns as 'label value' pairs that wrap; the same values and formats as the laptop's table."""
    labels, formats = labels or {}, formats or {}
    out = []
    for r in rows[:max_rows]:
        title = safe_text(cell_text(r.get(columns[0]), formats.get(columns[0]))) if columns else ""
        kv = "".join(f"<span class='fl-kv'><span class='k'>{safe_text(labels.get(c, c))}</span> "
                     f"{safe_text(cell_text(r.get(c), formats.get(c)))}</span>" for c in columns[1:])
        out.append(f"<div class='fl-row'><div class='fl-row-title'>{title}</div>{kv}</div>")
    more = len(rows) - max_rows
    note = (f"<div class='fl-small'>The first {max_rows} of {len(rows)} rows; a laptop shows them all.</div>"
            if more > 0 else "")
    return "<div class='fl-rows'>" + "".join(out) + note + "</div>"


# ── Home (step C, 20 Dec 2026) ───────────────────────────────────────────────────────────────────────

def deadline_long_text(deadline: datetime, tz_name: str | None) -> str:
    """'Deadline Saturday 26 December at 06:00' in the viewer's time zone (UTC, and said so, when unknown)."""
    try:
        local, zone = deadline.astimezone(ZoneInfo(str(tz_name))), ""
    except (ZoneInfoNotFoundError, ValueError, TypeError):
        local, zone = deadline.astimezone(timezone.utc), " UTC"
    return f"Deadline {local:%A} {local.day} {local:%B} at {local:%H:%M}{zone}"


def move_row_html(out_shirt: str, out_name: str, out_start: str, in_shirt: str, in_name: str, in_start: str) -> str:
    """One planned move on Home's transfer card: Out → In, each with its shirt and start chance."""
    def side(shirt, name, start, tag):
        return (f"<span class='fl-side'>{shirt}<span class='fl-side-text'>"
                f"<span class='fl-pname'>{safe_text(name)}</span>"
                f"<span class='fl-small'><span class='fl-tag'>{tag}</span> \u00b7 {safe_text(start)}</span></span></span>")
    return (f"<span class='fl-move'>{side(out_shirt, out_name, out_start, 'Out')}"
            f"<span class='fl-arrow' aria-hidden='true'>\u2192</span>{side(in_shirt, in_name, in_start, 'In')}</span>")


def call_card_html(title: str, call: str, lines: list, extra_html: str = "", value_color: str = "") -> str:
    """A Home call card: its title, the call, then its lines (text, or (text, help) for an ⓘ), then any extra
    HTML (the moves: phones then hide the first line, the same moves in words). The markup Home's tests read:
    kpi-label, home-decision-value, home-decision-sub."""
    def line(x, first: bool) -> str:
        text, help_txt = x if isinstance(x, tuple) else (x, "")
        cls = ("fl-move-text " if first and extra_html else "") + "home-decision-sub"
        if help_txt:
            return f"<div class='{cls}' title='{safe_text(help_txt)}'>{safe_text(text)} &#9432;</div>"
        return f"<div class='{cls}'>{safe_text(text)}</div>"
    shown = [x for x in lines if x and (x[0] if isinstance(x, tuple) else x)]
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


def player_details_html(name: str, shirt: str, club: str, position: str, price: float, sell: float | None,
                        start: str, flag: str, news: str, fixtures: list[tuple[str, str, str]],
                        points: list[tuple[str, str]], news_rows: list[dict] | None = None) -> str:
    """A player's details on Home's pitch: club and position, price now and selling price, start chance and
    FPL's flag, the next 3 fixtures with FPL's difficulty in words, projected points for the next 3 GWs, and
    his latest news facts (news.player_news) with their sources and times."""
    latest = ("<div class='fl-card-title'>Latest news</div><ul class='fl-list'>"
              + "".join(f"<li>{news_fact_html(r)}</li>" for r in news_rows) + "</ul>") if news_rows else ""
    fx = "".join(f"<li><span class='fl-small'>{safe_text(g)}</span> {safe_text(opp)} "
                 f"<span class='fl-fdr'>{safe_text(d)}</span></li>" for g, opp, d in fixtures)
    pts = "".join(f"<li><span class='fl-small'>{safe_text(g)}</span> <b>{safe_text(p)}</b></li>" for g, p in points)
    money = f"Price now \u00a3{float(price):.1f}M" + (f" \u00b7 Sells for \u00a3{float(sell):.1f}M" if sell else "")
    return ("<div class='fpl-card fl-card fl-details'>"
            f"<div class='fl-details-head'>{shirt}<div><div class='fl-pname-big'>{safe_text(name)}</div>"
            f"<div class='fl-small'>{safe_text(club)} \u00b7 {safe_text(position)}</div></div></div>"
            f"<div class='fl-line'>{safe_text(money)}</div>"
            f"<div class='fl-line'>{safe_text(start)}"
            + (f" \u00b7 <span class='fl-warn'>{safe_text(flag)}</span>" if flag else "") + "</div>"
            + (f"<div class='fl-small'>{safe_text(news)}</div>" if news else "")
            + f"<div class='fl-cols'><div><div class='fl-card-title'>Next 3 fixtures</div><ul class='fl-list'>{fx}</ul></div>"
            f"<div><div class='fl-card-title'>Projected points</div><ul class='fl-list'>{pts}</ul></div></div>{latest}</div>")


def plan_wait_html(horizon: int) -> str:
    """The placeholder while the week-by-week plan is made (5-10 s the first time): the three call cards,
    empty, and one line saying what's happening."""
    card = ("<div class='fpl-card fl-card fl-wait'><div class='kpi-label'>{t}</div><div class='fl-skel'></div>"
            "<div class='fl-skel fl-skel-short'></div></div>")
    return ("<div class='fl-wait-wrap' role='status'><div class='fl-small'>Working out your plan for the next "
            f"{int(horizon)} GWs (a few seconds the first time)\u2026</div>"
            + "".join(card.format(t=t) for t in ("Transfer", "Captain", "Chips")) + "</div>")
