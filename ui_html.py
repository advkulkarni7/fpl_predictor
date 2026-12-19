"""Small pure helpers that build the pages' text and HTML for st.markdown.

st.markdown reads its text as Markdown: a blank (or whitespace-only) line ends an HTML block, and an
indented line after it becomes a code block, so the page shows raw "<div ..." text (audit I-DL-2).
Every multi-line HTML string goes through html_one_line() before it reaches st.markdown.
"""
from __future__ import annotations

from datetime import datetime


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


# Hover text for the confidence figure on decision cards.
CONFIDENCE_HELP = ("Confidence is signal strength from model agreement, gain margin, fixture context, and "
                   "availability. It is not a guarantee.")


def decision_banner_html(
    title: str,
    primary_action: str,
    confidence: float | None,
    reasons: list[str] | None,
    risk_level: str | None = "Medium",
) -> str:
    """One-line HTML for a decision card; confidence and risk None (a close call): neither is shown."""
    risk_cls = "danger" if risk_level == "High" else "warning" if risk_level == "Medium" else ""
    risk_html = (f"<div style='font-size:0.78rem; color:var(--muted); margin-top:0.2rem;'>Risk: {safe_text(risk_level)}</div>"
                 if risk_level else "")
    conf_html = (
        "<div style='text-align:right;'>"
        "<div style='font-size:0.68rem; color:var(--accent); font-family:Space Mono;'>CONFIDENCE "
        f"<span title='{safe_text(CONFIDENCE_HELP)}' style='cursor:help; color:var(--muted); margin-left:0.2rem;'>ⓘ</span></div>"
        f"<div style='font-size:1.25rem; font-weight:800; color:var(--primary);'>{float(confidence):.0f}%</div></div>"
    ) if confidence is not None else ""
    reasons_html = "".join(
        f"<li style='margin:0.15rem 0; color:var(--muted); font-size:0.82rem;'>{safe_text(r)}</li>"
        for r in (reasons or [])
    )
    return html_one_line(f"""
        <div class='rec-box {risk_cls}'>
            <div class='kpi-label'>{safe_text(title)}</div>
            <div style='display:flex; justify-content:space-between; gap:0.8rem; align-items:flex-start;'>
                <div>
                    <div style='font-size:1.15rem; font-weight:800; color:var(--text);'>{safe_text(primary_action)}</div>
                    {risk_html}
                </div>
                {conf_html}
            </div>
            <ul style='margin:0.55rem 0 0 1.0rem; padding:0;'>{reasons_html}</ul>
        </div>
        """)
