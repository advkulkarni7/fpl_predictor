"""The new look, part 1 (I-SH-1/3/4/5/13/14, I-HO-2/5, I-EN-3): one header line (team name, GW, a deadline
countdown in the viewer's time, bank and free transfers, the data status) instead of the page hero cards and
the top bar's chips; the theme from .streamlit/config.toml; the bank reminder once, in Settings."""
import re
import tomllib
from datetime import datetime, timedelta, timezone

import pytest

from conftest import ROOT, goto
from ui_html import countdown_text, deadline_status, header_html, team_label

NOW = datetime(2026, 12, 19, 18, 0, tzinfo=timezone.utc)
DEADLINE = datetime(2026, 12, 26, 11, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize("minutes,text", [(42, "42m"), (5 * 60 + 12, "5h 12m"), (24 * 60, "1d 0h"),
                                          (6 * 1440 + 17 * 60 + 5, "6d 17h")])
def test_countdown_text(minutes, text):
    assert countdown_text(minutes) == text


def test_the_deadline_in_the_viewers_time_zone():
    text, tone = deadline_status(DEADLINE, NOW, "America/New_York")
    assert text == "Deadline Sat 26 Dec 06:00 \u00b7 6d 17h left" and tone == "ok"     # 26 Dec 2026 is a Saturday
    assert deadline_status(DEADLINE, NOW, "Europe/London")[0].startswith("Deadline Sat 26 Dec 11:00 \u00b7")
    assert deadline_status(DEADLINE, NOW, "Not/AZone")[0].startswith("Deadline Sat 26 Dec 11:00 UTC")
    assert deadline_status(DEADLINE, NOW, None)[0].startswith("Deadline Sat 26 Dec 11:00 UTC")


@pytest.mark.parametrize("left,tone", [(timedelta(hours=24), "ok"), (timedelta(hours=23, minutes=59), "amber"),
                                       (timedelta(hours=3), "amber"), (timedelta(hours=2, minutes=59), "red"),
                                       (timedelta(minutes=-1), "passed")])
def test_the_countdown_turns_amber_under_24_h_and_red_under_3_h(left, tone):
    text, got = deadline_status(NOW + left, NOW, "UTC")
    assert got == tone
    if tone == "passed":
        assert text == "Deadline passed"


def test_the_header_is_one_line_with_every_part():
    html = header_html("Home", "Dexter", 5558831, 17, "Deadline Sat 26 Dec 11:00 \u00b7 6d 17h left", "amber",
                       0.7, 1, "Projections fresh \u00b7 updated 2h 5m ago", "fresh")
    assert "\n" not in html
    for part in ("Home", "Dexter", "title='Team 5558831'", "GW17", "Deadline Sat 26 Dec 11:00", "Bank \u00a30.7M",
                 "1 FT", "Projections fresh"):
        assert part in html, part
    assert "hdr-amber" in html and "hdr-fresh" in html
    assert "2 FTs" in header_html("Home", "X", 1, 17, "", "ok", 0.0, 2, "", "fresh")


def test_the_team_name_falls_back_to_the_id():
    assert team_label("Dexter", 5558831) == "Dexter"
    assert team_label(None, 5558831) == "Team 5558831" and team_label("  ", 5558831) == "Team 5558831"


def test_config_toml_is_dark_for_everyone_with_the_apps_accent():
    """Until step 3 brings light mode back: one dark [theme], no light/dark pair (so a phone in light mode
    still gets the dark theme, with no white header and no red accents), matching the app's own CSS."""
    text = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    theme = tomllib.loads(text)["theme"]
    assert theme["base"] == "dark" and "light" not in theme and "dark" not in theme
    assert theme["primaryColor"].lower() == "#ffd45c" and "ff4b4b" not in text.lower()       # no red (Floodlit accent)
    src = (ROOT / "fpl_dashboard.py").read_text(encoding="utf-8")
    assert re.search(r'^APP_THEME = "dark"', src, re.M) and "get_theme_tokens(APP_THEME)" in src


# ── Pages ────────────────────────────────────────────────────────────────────────────────────────────
PAGES = ["Home", "My Squad", "Fixture Planner", "Transfer Planner", "Use Chips", "Scout", "Season Tracker",
         "AI Analyst"]


@pytest.mark.smoke
def test_every_page_has_one_header_and_no_hero_or_bank_footer(monkeypatch, fresh_streamlit_cache):
    from streamlit.testing.v1 import AppTest

    import fpl_phase1_model as p1
    from conftest import TEAM_ID
    import requests

    def no_entry(team_id):
        raise requests.Timeout("entry/ timed out")

    monkeypatch.setattr(p1, "fetch_entry", no_entry)        # the name falls back to the ID
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    for page in PAGES:
        goto(at, page)
        at.run()
        assert not at.exception, (page, [str(e.value) for e in at.exception])
        text = " ".join(str(m.value) for m in at.markdown)
        assert text.count("class='fpl-header'") == 1, page
        assert f"'>Team {TEAM_ID}</span>" in text and "GW" in text, page          # entry/ failed: the ID shows
        assert "fpl-shell-topbar" not in text and "fpl-shell-chip" not in text, page    # no top bar, no hero chips
        captions = " ".join(str(c.value) for c in at.caption)
        assert "Always verify bank balance" not in captions, page
        if page == "Home":
            assert not re.search(r"\d+\.\dh remaining|Deadline \d{4}-\d\d-\d\d \d\d:\d\d UTC", text), "old strip"
    goto(at, "Settings")      # the bank reminder is on Settings (step B: no sidebar)
    at.run()
    assert any("bank" in str(c.value).lower() and "FPL app" in str(c.value) for c in at.caption)
