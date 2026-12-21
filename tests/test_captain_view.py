"""Why this captain (overnight 21 Dec, step 5): the top 3 options on the captain score, and the numbers behind each
from the data job's fixture details (captain_view, ui_html.why_captain_*). Display only. Fixed data."""
import pandas as pd
import pytest

import captain_view
import ui_html

SHORT = {10: "MCI", 20: "ARS", 30: "LIV"}


def _details() -> pd.DataFrame:
    """GW 17: player 7 at home to ARS, player 8 in a double (ARS away, LIV home); GW 18: player 7 again."""
    return pd.DataFrame({"gw": [17, 17, 17, 18], "player_id": [7, 8, 8, 7], "opp": [20, 20, 30, 30],
                         "home": [1, 0, 1, 0], "team_xg": [2.14, 1.2, 1.6, 1.0], "p_score": [0.452, 0.3, 0.35, 0.2],
                         "opp_gc6": [9, 9, None, 4], "opp_xgc6": [8.41, 8.41, None, 5.0], "opp_games6": [6, 6, None, 6],
                         "last5": ["2 8 1 6 13", "1 1 2", "1 1 2", "2 8 1 6 13"]})


def test_the_options_are_the_top_three_on_the_captain_score():
    xi = pd.DataFrame({"player_id": [1, 2, 3, 4], "player_name": list("ABCD"), "expected_pts": [5.0, 7.0, 6.0, 4.0]})
    assert captain_view.captain_options(xi) == [2, 3, 1]
    xi["captain_ev"] = [9.0, 1.0, 2.0, 3.0]                     # Cap EV when the data has it (tm.captain_score)
    assert captain_view.captain_options(xi, n=2) == [1, 4]
    assert captain_view.captain_options(pd.DataFrame()) == []


def test_each_option_gets_his_fixtures_and_last_scores():
    rows = captain_view.why_rows(_details(), [7, 8, 9], 17, SHORT)
    assert [r["pid"] for r in rows] == [7, 8, 9]
    f = rows[0]["fixtures"]
    assert f == [{"opp": "ARS", "home": True, "team_xg": 2.14, "p_score": 0.452, "opp_gc": 9, "opp_xgc": 8.41, "opp_games": 6}]
    assert len(rows[1]["fixtures"]) == 2 and rows[1]["fixtures"][1]["opp_gc"] is None        # a double; no history
    assert rows[2] == {"pid": 9, "fixtures": [], "last5": ""}                                  # not in the details
    assert rows[0]["last5"] == "2 8 1 6 13"
    assert captain_view.why_rows(pd.DataFrame(), [7], 17, SHORT) == [{"pid": 7, "fixtures": [], "last5": ""}]


def test_the_lines_say_it_plainly():
    rows = captain_view.why_rows(_details(), [7, 8], 17, SHORT)
    assert ui_html.why_captain_lines(rows[0]) == [
        "v ARS (H) \u00b7 his team's expected goals 2.1 \u00b7 45% to score",
        "ARS conceded 9 (expected 8.4) in their last 6",
        "Last 5 scores: 2 \u00b7 8 \u00b7 1 \u00b7 6 \u00b7 13"]
    two = ui_html.why_captain_lines(rows[1])
    assert two[0].startswith("v ARS (A)") and two[2].startswith("v LIV (H)") and len(two) == 4   # LIV's has no history
    assert two[3] == "Last 3 scores: 1 \u00b7 1 \u00b7 2"                       # only 3 games: says 3
    assert ui_html.why_captain_lines({"pid": 1, "fixtures": [], "last5": ""}) == ["No game next GW"]


def test_the_card_marks_the_pick_and_says_when_the_details_arent_there_yet():
    rows = captain_view.why_rows(_details(), [7, 8], 17, SHORT)
    h = ui_html.why_captain_html(rows, {7: "Haaland", 8: "Saka"}, captain_id=7)
    assert h.index("Haaland") < h.index("Saka") and h.count("fl-tag'>C<") == 1
    assert "-0.0" not in h and "45%" in h
    empty = ui_html.why_captain_html(captain_view.why_rows(pd.DataFrame(), [7], 17, SHORT), {7: "Haaland"}, 7)
    assert ui_html.WHY_CAPTAIN_MISSING in empty


def test_the_open_card_keeps_its_last_line_inside():
    """Streamlit's markdown block pulls what follows up by 16 px; as the card's last block, the list makes room for
    it (the open card's last line used to sit on the card's bottom edge)."""
    import re

    import floodlit
    rule = re.search(r"\.fl-why-caps \{ display: grid; gap: 10px; margin: 6px 0 (\d+)px; \}", floodlit.CSS)
    assert rule and int(rule.group(1)) >= floodlit.MARKDOWN_PULL_PX + 4


def _home(monkeypatch, details: pd.DataFrame, why_open: bool = False, picked: int | None = None):
    from streamlit.testing.v1 import AppTest

    from conftest import ROOT, TEAM_ID
    monkeypatch.setattr(captain_view, "load_details", lambda path: details)
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.query_params["team_id"] = str(TEAM_ID)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    at.session_state["fl_why_cap"] = why_open
    if picked is not None:
        at.session_state["fl_player"] = picked
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def _team_details(gw_of_next: int, pids: list[int]) -> pd.DataFrame:
    return pd.DataFrame({"gw": gw_of_next, "player_id": pids, "opp": 1, "home": 1, "team_xg": 2.0, "p_score": 0.4,
                         "opp_gc6": 9, "opp_xgc6": 8.0, "opp_games6": 6, "last5": "1 2 3 4 5", "team_cs": 0.3,
                         "p_start": 0.9, "p_assist": 0.2, "exp_saves": 0.0, "xpts": 4.0})


def test_a_details_file_without_a_column_the_pages_read_is_not_shown(tmp_path, caplog):
    full = _team_details(17, [7, 8])
    assert set(captain_view.DETAIL_COLUMNS) <= set(full.columns)
    full.to_csv(tmp_path / "ok.csv", index=False)
    assert len(captain_view.load_details(tmp_path / "ok.csv")) == 2
    full.drop(columns="team_xg").to_csv(tmp_path / "old.csv", index=False)     # an older file, say
    assert captain_view.load_details(tmp_path / "old.csv").empty and "lacks team_xg" in caplog.text
    assert captain_view.load_details(tmp_path / "none.csv").empty


@pytest.mark.smoke
def test_home_opens_why_this_captain_with_the_top_three(monkeypatch, fresh_streamlit_cache):
    import html as _html
    import fpl_phase1_model as p1
    nxt = next(e["id"] for e in p1.fetch_bootstrap()["events"] if e.get("is_next"))
    every = [int(e["id"]) for e in p1.fetch_bootstrap()["elements"]]
    at = _home(monkeypatch, _team_details(nxt, every))
    assert any(b.key == "fl_why_cap_btn" and b.label == "Why?" for b in at.button)          # closed: just the button
    assert "<div class='fl-why-caps'>" not in " ".join(str(m.value) for m in at.markdown)   # the card, not its CSS
    at = _home(monkeypatch, _team_details(nxt, every), why_open=True)
    raw = _html.unescape(" ".join(str(m.value) for m in at.markdown))
    card = raw.split("<div class='fl-why-caps'>")[1]
    assert card.count("<div class='fl-why-cap'>") == captain_view.CAPTAIN_OPTIONS and card.count("fl-tag'>C<") == 1
    assert "40% to score" in card and "in their last 6" in card and "Last 5 scores: 1 \u00b7 2" in card
    assert any(b.key == "fl_why_cap_btn" and b.label == "Hide" for b in at.button)


@pytest.mark.smoke
def test_without_the_file_the_card_says_so(monkeypatch, fresh_streamlit_cache):
    at = _home(monkeypatch, pd.DataFrame(), why_open=True)
    assert ui_html.WHY_CAPTAIN_MISSING in " ".join(str(m.value) for m in at.markdown)


@pytest.mark.smoke
def test_the_player_panel_shows_why_for_a_captain_option(monkeypatch, fresh_streamlit_cache):
    import fpl_phase1_model as p1
    nxt = next(e["id"] for e in p1.fetch_bootstrap()["events"] if e.get("is_next"))
    every = [int(e["id"]) for e in p1.fetch_bootstrap()["elements"]]
    at = _home(monkeypatch, _team_details(nxt, every))
    cap = next(b for b in at.button if str(b.key).startswith("fl_pl_") and "(C)" in str(b.label))
    pid = int(str(cap.key).split("_")[-1])
    at = _home(monkeypatch, _team_details(nxt, every), picked=pid)
    raw = " ".join(str(m.value) for m in at.markdown)
    assert "<div class='fl-card-title'>Why this captain</div>" in raw and "40% to score" in raw
