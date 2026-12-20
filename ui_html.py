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
