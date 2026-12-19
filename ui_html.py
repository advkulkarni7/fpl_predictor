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
    """The one header line: page, team (its ID on hover), GW, the deadline countdown, bank and free
    transfers, the data status; tones as classes (hdr-amber, hdr-red, hdr-fresh, ...) next to the words."""
    ft = int(free_transfers)
    parts = [f"<span class='hdr-team' title='Team {int(team_id)}'>{safe_text(team)}</span>", f"GW{int(gw)}",
             f"<span class='hdr-{safe_text(deadline_tone)}'>{safe_text(deadline_text)}</span>" if deadline_text else "",
             f"Bank \u00a3{float(bank):.1f}M", f"{ft} FT{'s' if ft != 1 else ''}",
             f"<span class='hdr-{safe_text(data_tone)}'>{safe_text(data_label)}</span>" if data_label else ""]
    return (f"<div class='fpl-header'><span class='hdr-page'>{safe_text(page)}</span>"
            + "".join(f"<span class='hdr-item'>{p}</span>" for p in parts if p) + "</div>")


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
