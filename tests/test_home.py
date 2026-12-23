"""Step C (20 Dec 2026): Home with this week's calls and my team: shirts in club colours, the pitch's lines,
FPL's difficulty in words, what's worth a look, the deadline in the viewer's time, and Home's calls equal to
Transfers' and Chips' from the first visit."""
import html
import re
from datetime import datetime, timezone

import pandas as pd
import pytest

import shirts
import team_view
import ui_html


# ── Shirts ─────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.smoke
def test_every_club_in_the_bootstrap_has_its_shirt():
    import fpl_phase1_model as p1
    teams = p1.fetch_bootstrap()["teams"]
    missing = [t["name"] for t in teams if int(t["code"]) not in shirts.SHIRTS]
    assert not missing, missing


def test_a_club_not_in_the_map_gets_the_neutral_grey_shirt():
    assert shirts.shirt_for(99999) == shirts.NEUTRAL and shirts.shirt_for(None) == shirts.NEUTRAL
    svg = shirts.shirt_svg(3)
    assert "\n" not in svg and "#EF0107" in svg and "aria-hidden='true'" in svg      # Arsenal red, decorative
    assert shirts.shirt_data_uri(3).startswith("data:image/svg+xml")


# ── Fixtures, the pitch, worth a look ──────────────────────────────────────────────────────────────

FIX = [{"event": 17, "team_h": 1, "team_a": 2, "team_h_difficulty": 2, "team_a_difficulty": 4},
       {"event": 18, "team_h": 3, "team_a": 1, "team_h_difficulty": 3, "team_a_difficulty": 5},
       {"event": 18, "team_h": 1, "team_a": 4, "team_h_difficulty": 1, "team_a_difficulty": 2}]
SHORT = {1: "ARS", 2: "CHE", 3: "LIV", 4: "WOL"}


def test_next_fixtures_with_fpls_difficulty_as_a_number_and_a_word():
    fx = team_view.next_fixtures(FIX, 1, [17, 18, 19], SHORT)
    assert team_view.fixture_text(fx[17]) == "ARS".replace("ARS", "CHE") + " (H)"
    assert team_view.fixture_text(fx[18]) == "LIV (A) + WOL (H)"            # a double
    assert team_view.fixture_text(fx[19]) == "No game"                      # a blank
    assert [f.difficulty for f in fx[18]] == [5, 1]
    assert team_view.fdr_text(5) == "5 very hard" and team_view.fdr_text(2) == "2 easy" and team_view.fdr_text(None) == ""


def test_pitch_lines_go_goalkeeper_to_forwards():
    xi = pd.DataFrame({"player_id": range(11), "position": ["Forward", "Goalkeeper"] + ["Defender"] * 4
                       + ["Midfielder"] * 4 + ["Forward"]})
    lines = team_view.pitch_lines(xi)
    assert [p for p, _ in lines] == ["Goalkeeper", "Defender", "Midfielder", "Forward"]
    assert [len(d) for _, d in lines] == [1, 4, 4, 2]


def test_worth_a_look_names_each_player_with_a_plain_reason_or_nobody():
    sq = pd.DataFrame({"player_id": [1, 2, 3], "player_name": ["Saka", "Palmer", "Haaland"]})
    rows = team_view.worth_a_look(sq, {1: 0.45, 2: 0.9, 3: 0.95}, {2: 75, 3: None}, 0.6)
    assert rows[0] == ("Saka", "45% to start (under the likely-starter line of 60%)")
    assert rows[1] == ("Palmer", "FPL gives 75% chance of playing")
    assert team_view.worth_a_look(sq, {1: 0.9, 2: 0.9, 3: 0.9}, {}, 0.6) == []
    assert "Nobody" in ui_html.worth_a_look_html([])


# ── Text ───────────────────────────────────────────────────────────────────────────────────────────

def test_the_deadline_in_full_words_in_the_viewers_time():
    d = datetime(2026, 12, 26, 11, 0, tzinfo=timezone.utc)
    # batch 4 (audit A10-04): the viewer's zone is named, 'at 06:00 EST' on one line
    assert ui_html.deadline_long_text(d, "America/New_York") == "Deadline Saturday 26 December at\u00a006:00\u00a0EST"
    assert ui_html.deadline_long_text(d, None) == "Deadline Saturday 26 December at\u00a011:00\u00a0UTC"


def test_call_cards_keep_the_markup_and_show_each_help():
    h = ui_html.call_card_html("Transfer", "USE NOW", ["GW17: Saka \u2192 Palmer.", ("Beats rolling by 1.5", "why")],
                               ui_html.move_row_html("<svg></svg>", "Saka", "Starts 90%", "<svg></svg>", "Palmer", "Starts 95%"))
    assert "<div class='kpi-label'>Transfer</div><div class='home-decision-value'>USE NOW</div>" in h
    assert "title='why'>Beats rolling by 1.5 &#9432;" in h and "Out" in h and "Starts 95%" in h
    m = ui_html.money_card_html(0.7, 103.3, 101.1, "help", 1)
    for part in ("Bank", "\u00a30.7M", "Team value", "\u00a3103.3M", "Money available", "\u00a3101.1M", "Free transfers"):
        assert part in m, part


# ── Home (AppTest) ─────────────────────────────────────────────────────────────────────────────────

def _card(at, label: str) -> str:
    raw = " ".join(str(m.value) for m in at.markdown)
    m = re.search(rf"kpi-label'>{label}[^<]*</div><div class='home-decision-value'[^>]*>([^<]*)</div>", raw)
    return html.unescape(m.group(1)).strip() if m else ""


def _whole_card(at, label: str) -> str:
    """A call card's whole markup: the call, every line under it (with each ⓘ's text) and the moves."""
    return next((str(m.value) for m in at.markdown
                 if f"<div class='kpi-label'>{label}</div><div class='home-decision-value'" in str(m.value)), "")


@pytest.mark.smoke
@pytest.mark.parametrize("team", [5558831, 54837, 863740])
def test_homes_calls_from_the_first_visit_equal_transfers_and_chips(team, fresh_streamlit_cache):
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    from conftest import ROOT, goto
    st.cache_resource.clear()                                    # no stored plan: Home makes it
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.query_params["team_id"] = str(team)
    at.session_state["cfg_team_id"] = team
    at.session_state["entry_gate_done"] = True
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    home_call, home_cap = _card(at, "Transfer"), _card(at, "Captain")
    home_chip = _card(at, r"(?:Chips|Wildcard|Chip|Bench Boost|Triple Captain|Free Hit)")
    assert home_call and home_cap and home_chip
    home_card = _whole_card(at, "Transfer")
    goto(at, "Transfer Planner")
    at.run()
    tp = _card(at, "Transfer")                     # step D: Transfers' call card, in Home's style
    assert tp == home_call, (tp, home_call)
    # batch 4 (audit A4-01, A14-08): the whole card, not only its call: the same lines under it on both pages
    assert home_card and _whole_card(at, "Transfer") == home_card, (_whole_card(at, "Transfer"), home_card)
    goto(at, "Use Chips")
    at.run()
    calls = [d.value for d in at.dataframe if {"Chip", "Call"} <= set(d.value.columns)]
    plays = dict(zip(calls[0]["Chip"], calls[0]["Call"])) if calls else {}
    if home_chip.startswith("PLAY "):
        names = {"FH": "Free Hit", "BB": "Bench Boost", "TC": "Triple Captain", "WC": "Wildcard"}
        assert plays.get(names[home_chip[5:]], "").startswith("Play GW"), (home_chip, plays)
    goto(at, "Home")
    at.run()
    assert (_card(at, "Transfer"), _card(at, "Captain")) == (home_call, home_cap)     # after other pages too


@pytest.mark.smoke
def test_a_tapped_player_opens_his_details_and_plan_a_transfer_opens_transfers():
    from streamlit.testing.v1 import AppTest
    from conftest import ROOT, TEAM_ID
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.query_params["team_id"] = str(TEAM_ID)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    at.run()
    players = [b for b in at.button if (b.key or "").startswith("fl_pl_")]
    assert len(players) == 15                                     # the XI and the bench, each a button
    caps, vices = sum("(C)" in b.label for b in players), sum("(V)" in b.label for b in players)
    # batch 1: in a Free Hit or Wildcard week the armband is that squad's, marked where he's on your pitch
    chip_week = any(s in str(m.value) for m in at.markdown for s in ("Free Hit squad: captain", "Wildcard squad: captain"))
    assert (caps <= 1 and vices <= 1) if chip_week else (caps == 1 and vices == 1)
    players[0].click().run()
    assert not at.exception, [str(e.value) for e in at.exception]
    text = re.sub(r"<[^>]+>", " ", html.unescape(" ".join(str(m.value) for m in at.markdown)))
    for part in ("Next 3 fixtures", "Projected points", "Price now", "Starts "):
        assert part in text, part
    assert re.search(r"\d (very easy|easy|medium|hard|very hard)", text)
    at.button(key=f"fl_plan_{players[0].key[6:]}").click().run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.session_state["transfer_focus_player"]
    raw = " ".join(str(m.value) for m in at.markdown)
    assert "<h1 class='fl-title'>Transfers</h1>" in raw


@pytest.mark.smoke
def test_more_about_my_team_keeps_my_squads_sections():
    from conftest import goto
    from streamlit.testing.v1 import AppTest
    from conftest import ROOT, TEAM_ID
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    goto(at, "My Squad")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert any("Formation" in d.value.columns for d in at.dataframe)          # formation alternatives
    text = " ".join(str(m.value) for m in at.markdown)
    assert "Full Squad Stats" in text and "xPts incl. autosubs" in text
