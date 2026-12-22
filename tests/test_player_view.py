"""The player page (overnight 21 Dec, step 6): his season so far with rates per 90, his next 8 GWs with start chances,
and the model's parts of next GW's number (player_view, ui_html, the page). Display only. Fixed data."""
import html
import re

import pandas as pd
import pytest

import app_nav
import captain_view
import fpl_model_v2
import player_view
import ui_html

SHORT = {20: "ARS", 30: "LIV"}


def test_the_season_totals_and_their_rates_per_90():
    rows = player_view.season_stats({"minutes": 900, "goals_scored": 5, "assists": 2, "expected_goals": "4.50",
                                     "expected_assists": "1.80", "defensive_contribution": 30, "bonus": 7})
    by = {r["stat"]: r for r in rows}
    assert [r["stat"] for r in rows] == ["Minutes", "Goals", "Assists", "xG", "xA", "Defensive contributions", "Bonus"]
    assert by["Minutes"] == {"stat": "Minutes", "total": 900.0, "per90": None}        # minutes have no rate
    assert by["Goals"]["per90"] == pytest.approx(0.5) and by["xG"]["total"] == 4.5    # FPL's xG comes as text
    assert by["Defensive contributions"]["per90"] == pytest.approx(3.0)


def test_no_rate_before_a_full_games_minutes_and_a_missing_field_is_a_dash():
    rows = {r["stat"]: r for r in player_view.season_stats({"minutes": 60, "goals_scored": 1})}
    assert rows["Goals"]["per90"] is None and rows["Goals"]["total"] == 1.0          # one cameo isn't a rate
    assert rows["Bonus"]["total"] is None
    h = ui_html.season_stats_html(player_view.season_stats({"minutes": 900, "goals_scored": 5}))
    assert "0.50 per\u00a090" in h and "\u2014" in h and "-0.0" not in h


def _details() -> pd.DataFrame:
    """GW 17: player 7 in a double (ARS at home, LIV away); GW 18: player 7 once; player 8 only in GW 18."""
    parts = {"pts_app": [1.9, 1.8, 1.9, 1.0], "pts_goals": [1.2, 0.9, 1.0, 0.5], "pts_assists": [0.5, 0.4, 0.5, 0.2],
             "pts_cs": [0.0, 0.0, 0.0, 0.0], "pts_gc": [0.0, 0.0, 0.0, 0.0], "pts_saves": [0.0, 0.0, 0.0, 0.0],
             "pts_dc": [0.02, 0.01, 0.0, 0.0], "pts_bonus": [0.6, 0.5, 0.6, 0.1], "pts_cards": [-0.1, -0.1, -0.1, 0.0]}
    d = pd.DataFrame({"gw": [17, 17, 18, 18], "player_id": [7, 7, 7, 8], "opp": [20, 30, 30, 20],
                      "home": [1, 0, 1, 0], "p_start": [0.9, 0.85, 0.9, 0.5], "p_score": [0.45, 0.38, 0.4, 0.1],
                      "p_assist": [0.3, 0.25, 0.3, 0.05], "team_cs": [0.35, 0.2, 0.3, 0.1],
                      "exp_saves": [0.0, 0.0, 0.0, 0.0], **parts})
    d["xpts"] = d[list(parts)].sum(axis=1)
    return d


def test_why_this_number_adds_his_fixtures_parts_biggest_first():
    w = player_view.why_number(_details(), 7, 17, 6.1)
    assert [f["opp"] for f in w["fixtures"]] == [20, 30] and w["fixtures"][1]["home"] is False   # a double
    labels = [k for k, _ in w["parts"]]
    assert labels[:3] == ["Playing", "Goals", "Bonus"]
    assert dict(w["parts"])["Playing"] == pytest.approx(3.7)
    assert "Defensive contributions" not in labels and "Clean sheet" not in labels    # rounds to 0.0: left out
    assert w["total"] == pytest.approx(_details().query("gw == 17")["xpts"].sum())      # the parts' sum
    assert w["shown"] == 6.1 and w["gap"] == pytest.approx(6.1 - 7.6)                  # parts 7.63, shown 6.1
    assert player_view.why_number(_details(), 8, 17, 6.1) is None                     # no fixture that GW
    assert player_view.why_number(pd.DataFrame(), 7, 17, 6.1) is None                 # no file yet
    assert player_view.why_number(pd.DataFrame({"x": [1]}), 7, 17, 6.1) is None


def test_one_line_takes_the_parts_to_the_xpts_shown():
    assert player_view.shown_gap(6.34, 5.86) == pytest.approx(-0.4)     # as the page rounds them: 6.3, -0.4, 5.9
    assert player_view.shown_gap(2.76, 2.64) == pytest.approx(-0.2)     # 2.8 - 0.2 = 2.6 (the raw -0.12 wouldn't add up)
    w = {"fixtures": [], "parts": [("Playing", 2.0)], "total": 6.34, "shown": 5.86,
         "gap": player_view.shown_gap(6.34, 5.86)}
    text = html.unescape(ui_html.why_number_html(w, SHORT, 17, ui_html.DETAILS_MISSING))
    assert "Parts add to 6.3 \u00b7 blended with recent form and calibration \u22120.4 \u00b7 shown 5.9" in text
    assert "&#9432;" in ui_html.why_number_html(w, SHORT, 17, "")                    # the step keeps its explanation
    up = dict(w, total=4.0, shown=4.3, gap=player_view.shown_gap(4.0, 4.3))
    assert "calibration +0.3 \u00b7 shown 4.3" in html.unescape(ui_html.why_number_html(up, SHORT, 17, ""))
    level = html.unescape(ui_html.why_number_html(dict(w, total=5.04, shown=4.96, gap=player_view.shown_gap(5.04, 4.96)),
                                                  SHORT, 17, ""))
    assert "calibration +0.0 \u00b7 shown 5.0" in level and "-0.0" not in level


def test_the_labels_cover_the_models_parts_and_weeks():
    assert set(player_view.PART_LABELS) == set(fpl_model_v2.POINT_PARTS)
    assert player_view.PLAYER_WEEKS == fpl_model_v2.N_WEEKS


def test_the_why_card_says_it_plainly():
    h = ui_html.why_number_html(player_view.why_number(_details(), 7, 17, 6.1), SHORT, 17, ui_html.DETAILS_MISSING)
    text = html.unescape(h)
    assert "Why this number: GW17" in text and "v ARS (H)" in text and "v LIV (A)" in text
    assert "45% to score" in text and "30% to assist" in text and "clean sheet 35%" in text
    assert "+3.7" in text and "\u22120.2" in text and "-0.0" not in text            # signed parts, a real minus
    assert "The xPts shown (6.1)" in text and "&#9432;" in h                           # how the shown figure differs
    assert "saves expected" not in text                                                # not a keeper
    assert "Parts add to 7.6 \u00b7 blended with recent form and calibration \u22121.5 \u00b7 shown 6.1" in text
    assert ui_html.DETAILS_MISSING in ui_html.why_number_html(None, SHORT, 17, ui_html.DETAILS_MISSING)


def test_the_weeks_table_takes_the_player_pages_columns():
    h = ui_html.week_plan_html([{"GW": 17, "Opponent": "ARS (H)", "xPts": "5.1", "Starts": "85%"}],
                               ui_html.PLAYER_WEEK_FIELDS)
    assert re.findall(r"<th scope='col'>([^<]+)</th>", h) == ["GW", "Opponent", "xPts", "Starts"]
    assert "<td data-k='Starts'>85%</td>" in h
    assert "Moves" in ui_html.week_plan_html([{"GW": 17}])                            # the plan's default


def test_the_details_card_leaves_room_below_it_for_its_buttons():
    """Streamlit's markdown block pulls what follows up by 16 px: Plan a transfer sat on the details card's edge."""
    import floodlit
    assert f".st-key-fl_details .fl-details {{ margin: 0 0 {floodlit.MARKDOWN_PULL_PX}px !important; }}" in floodlit.CSS


def test_the_pickers_height_is_held_while_it_loads():
    """Its placeholder is shorter than the picker: the cards below moved (layout shift 0.102 at 360 px, 21 Dec)."""
    import floodlit
    from conftest import ROOT
    assert f".st-key-fl_player_pick {{ min-height: {floodlit.PLAYER_PICK_PX}px; }}" in floodlit.CSS
    src = (ROOT / "fpl_dashboard.py").read_text(encoding="utf-8")
    assert src.index('st.container(key="fl_player_pick")') < src.index('st.selectbox("Player"')


def test_the_player_page_is_a_linked_view_of_players():
    assert app_nav.page_of("players", "player") == "Player"
    assert "player" not in dict(app_nav.VIEWS["players"])                              # not in the switch
    assert app_nav.view_of("players", "player") == "player"


def test_a_tapped_row_gives_the_players_page_in_the_url():
    assert app_nav.player_page_params(411) == {"view": "player", "player": "411"}
    assert app_nav.picked_row({"cells": [(2, "Player")], "rows": []}) == 2             # a laptop's tap on a cell
    assert app_nav.picked_row({"cells": [], "rows": [5]}) == 5
    assert app_nav.picked_row({"cells": [], "rows": []}) is None and app_nav.picked_row(None) is None


def test_the_row_check_is_part_of_the_layout_check():
    import sys

    from conftest import ROOT
    sys.path.insert(0, str(ROOT / "tools" / "ui_audit"))
    import layout_checks as lc
    src = (ROOT / "tools" / "ui_audit" / "layout_checks.py").read_text(encoding="utf-8")
    run = src[src.index("def run("):]
    assert 'res["sizes"][size]["players"]["row_opens"] = check_row_opens(' in run and callable(lc.check_row_opens)


# ── The page (AppTest) ─────────────────────────────────────────────────────────────────────────────────

def _every_player_details(next_gw: int, pids: list[int]) -> pd.DataFrame:
    d = pd.DataFrame({"gw": next_gw, "player_id": pids, "opp": 1, "home": 1, "p_start": 0.9, "p_score": 0.4,
                      "p_assist": 0.2, "team_cs": 0.3, "exp_saves": 0.0, "team_xg": 1.6, "opp_gc6": 9,
                      "opp_xgc6": 8.0, "opp_games6": 6, "pts_app": 1.9, "pts_goals": 1.5,
                      "pts_assists": 0.6, "pts_cs": 0.0, "pts_gc": 0.0, "pts_saves": 0.0, "pts_dc": 0.0,
                      "pts_bonus": 0.5, "pts_cards": -0.1, "last5": "1 2 3 4 5"})
    d["xpts"] = d[list(player_view.PART_LABELS)].sum(axis=1)
    return d


def _page(monkeypatch, details: pd.DataFrame, player: str | None):
    from streamlit.testing.v1 import AppTest

    from conftest import ROOT, TEAM_ID, goto
    monkeypatch.setattr(captain_view, "load_details", lambda path: details)
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.query_params["team_id"] = str(TEAM_ID)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    goto(at, "Player")
    if player is not None:
        at.query_params["player"] = player
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def _bootstrap():
    import fpl_phase1_model as p1
    b = p1.fetch_bootstrap()
    return next(e["id"] for e in b["events"] if e.get("is_next")), [int(e["id"]) for e in b["elements"]], b


@pytest.mark.smoke
def test_the_player_page_shows_his_season_weeks_and_why(monkeypatch, fresh_streamlit_cache):
    nxt, every, b = _bootstrap()
    at = _page(monkeypatch, _every_player_details(nxt, every), None)                   # none asked for: the captain
    raw = html.unescape(" ".join(str(m.value) for m in at.markdown if "<style" not in str(m.value)))
    assert "<h1 class='fl-title'>Players</h1>" in raw
    assert "This season" in raw and "Minutes" in raw and "Defensive contributions" in raw
    assert f"Next {player_view.PLAYER_WEEKS} GWs" in raw and raw.count("<th scope='row'>GW") == player_view.PLAYER_WEEKS
    assert f"Why this number: GW{nxt}" in raw and "Parts add to 4.4 \u00b7 blended with recent form and calibration" in raw
    assert "-0.0" not in raw
    pick = at.selectbox(key=next(s.key for s in at.selectbox if str(s.key).startswith("fl_pick_player_")))
    assert pick.value in every
    assert at.radio[0].value is None                                                   # the switch: none selected


@pytest.mark.smoke
def test_without_the_details_the_page_says_so_and_an_unknown_id_says_so(monkeypatch, fresh_streamlit_cache):
    at = _page(monkeypatch, pd.DataFrame(), None)                       # none asked for: the captain's page
    raw = " ".join(str(m.value) for m in at.markdown)
    assert ui_html.DETAILS_MISSING in raw or ui_html.NO_GAME in raw
    assert "This season" in raw
    # batch 1 (A6-03): an unknown ID in the link says so and opens nobody's page in his place (it was the captain's)
    at = _page(monkeypatch, pd.DataFrame(), "not-a-player")
    assert any("No player \u201cnotaplayer\u201d in today's data" in str(i.value) for i in at.info)
    assert "This season" not in " ".join(str(m.value) for m in at.markdown)


@pytest.mark.smoke
def test_home_opens_a_players_page_from_his_details(monkeypatch, fresh_streamlit_cache):
    from streamlit.testing.v1 import AppTest

    from conftest import ROOT, TEAM_ID
    nxt, every, b = _bootstrap()
    monkeypatch.setattr(captain_view, "load_details", lambda path: _every_player_details(nxt, every))
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.query_params["team_id"] = str(TEAM_ID)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    at.run()
    first = next(x for x in at.button if (x.key or "").startswith("fl_pl_"))
    first.click().run()
    pid = first.key[6:]
    link = next(p for p in at.get("page_link") if str(p.proto.label) == "Player page")   # a link, as the bars'
    assert link.proto.query_string == f"team_id={TEAM_ID}&view=player&player={pid}"     # (a phone keeps a link's URL)
    at = _page(monkeypatch, _every_player_details(nxt, every), pid)                     # where it goes
    raw = html.unescape(" ".join(str(m.value) for m in at.markdown if "<style" not in str(m.value)))
    assert "This season" in raw and f"Why this number: GW{nxt}" in raw
    pick = next(s for s in at.selectbox if str(s.key).startswith("fl_pick_player_"))
    assert str(pick.value) == pid                                                      # his page, not the captain's


@pytest.mark.smoke
def test_a_row_of_the_players_list_opens_his_page_with_the_team(monkeypatch, fresh_streamlit_cache):
    from streamlit.proto import Arrow_pb2
    from streamlit.testing.v1 import AppTest

    from conftest import ROOT, TEAM_ID, goto
    nxt, every, b = _bootstrap()
    monkeypatch.setattr(captain_view, "load_details", lambda path: _every_player_details(nxt, every))
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.query_params["team_id"] = str(TEAM_ID)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    goto(at, "Scout")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    picks = [d for d in at.dataframe if Arrow_pb2.Arrow.SINGLE_CELL in d.proto.selection_mode]
    assert len(picks) == 1                                    # the list: a laptop's tap on any cell picks its row
    rows = [x for x in at.button if (x.key or "").startswith("fl_rowbtn_")]
    assert len(rows) == ui_html.PHONE_TABLE_ROWS              # a phone: a button over each card it shows
    pid = rows[2].key.rsplit("_", 1)[1]
    rows[2].click().run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.query_params["view"] == ["player"] and at.query_params["player"] == [pid]
    assert at.query_params["team_id"] == [str(TEAM_ID)]       # the team stays in the URL
    pick = next(s for s in at.selectbox if str(s.key).startswith("fl_pick_player_"))
    assert str(pick.value) == pid and "This season" in " ".join(str(m.value) for m in at.markdown)
