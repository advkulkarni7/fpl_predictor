"""One availability figure per player (I-MS-2): the start chance ("Starts X% ⓘ"), plus FPL's own chance of
playing only when FPL flags the player, worded as FPL does. A 0% never shows as 100%; a missing value shows
"—"."""
import re

import pytest

from ui_html import availability_html, fpl_flag_text, start_text


@pytest.mark.parametrize("v,text", [(0.0, "Starts 0%"), (0.004, "Starts 0%"), (0.85, "Starts 85%"),
                                    (1.0, "Starts 100%"), (None, "Starts \u2014"), (float("nan"), "Starts \u2014")])
def test_the_start_chance_in_words(v, text):
    assert start_text(v) == text


@pytest.mark.parametrize("chance,text", [(None, ""), (100, ""), (75, "75% chance of playing"),
                                         (0, "0% chance of playing"), (25.0, "25% chance of playing")])
def test_fpls_flag_only_when_fpl_flags_the_player(chance, text):
    assert fpl_flag_text(chance) == text


def test_a_zero_percent_player_never_shows_100():
    html = availability_html(0.0, 0, "help")
    assert "Starts 0%" in html and "0% chance of playing" in html and "100%" not in html


def test_a_missing_value_shows_a_dash_not_100():
    html = availability_html(None, None, "help")
    assert "Starts \u2014" in html and "100%" not in html and "chance of playing" not in html


def test_a_card_shows_at_most_the_start_chance_and_fpls_flag():
    html = availability_html(0.62, 75, "help")
    assert html.count("Starts ") == 1 and html.count("chance of playing") == 1
    assert not re.search(r"Full|[Rr]eliab|Amber|Red |Green", html)


def test_safety_says_how_many_it_leaves_out():
    from ui_html import safety_left_out_text
    assert safety_left_out_text(0) == ""
    assert safety_left_out_text(1) == "1 player has no start chance yet, so Safety leaves him out."
    assert safety_left_out_text(3) == "3 players have no start chance yet, so Safety leaves them out."


@pytest.mark.smoke
def test_scout_safety_says_when_it_leaves_players_out(tmp_path, monkeypatch, fresh_streamlit_cache):
    """Three players without a start chance (e.g. a new signing before the next data run): Safety ranks the
    rest and says so in one line; with every start chance known it says nothing."""
    import shutil

    import pandas as pd
    from streamlit.testing.v1 import AppTest

    from conftest import ROOT, TEAM_ID
    d = tmp_path / "data"
    shutil.copytree(ROOT / "data", d)
    for name in ("player_fixture_scores.csv", "fpl_predictions.csv"):
        df = pd.read_csv(d / name)
        cols = [c for c in df.columns if c.startswith("start_gw")]
        top = df.sort_values("expected_pts", ascending=False).head(3).index
        df.loc[top, cols] = None
        df.to_csv(d / name, index=False)
    monkeypatch.setenv("FPL_DATA_DIR", str(d))
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    at.session_state["nav_page_radio"] = "Scout"
    at.run()
    assert not any("no start chance" in str(c.value) for c in at.caption)      # Value mode: no line
    next(r for r in at.radio if r.label == "Objective mode").set_value("Safety")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    lines = [str(c.value) for c in at.caption if "no start chance" in str(c.value)]
    assert len(lines) == 1 and re.match(r"\d+ players have no start chance yet, so Safety leaves them out\.", lines[0])


@pytest.mark.smoke
@pytest.mark.parametrize("page", ["Home", "My Squad", "Transfer Planner", "Scout"])
def test_no_page_shows_full_or_reliability_labels(page):
    from streamlit.testing.v1 import AppTest

    from conftest import ROOT, TEAM_ID
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    at.session_state["nav_page_radio"] = page
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    if page == "Scout":
        next(r for r in at.radio if r.label == "Objective mode").set_value("Safety")
        at.run()
        assert not at.exception, [str(e.value) for e in at.exception]
    text = " ".join([str(m.value) for m in at.markdown] + [str(c.value) for c in at.caption])
    text = re.sub(r"<style.*?</style>", " ", text, flags=re.S)
    bad = re.search(r"Full \d|[Rr]eliability|Amber \d|Green \d|Red \d|p_plays_full", text)
    assert not bad, (page, bad.group(0), text[max(0, bad.start() - 80):bad.end() + 40])
