"""The Season page for a real team (needs FPL): the records in order, and one plain line for a team with no
finished GW."""
import html
import re

import pytest

import fpl_phase1_model as p1
import season_record
from conftest import ROOT, TEAM_ID, goto

SECTIONS = ["Your season", "Your transfers", "Your captains", "How accurate the projections have been",
            "Free Hit record", "Your team now"]


def _season_page(monkeypatch=None, **patches):
    from streamlit.testing.v1 import AppTest
    for name, fn in patches.items():
        monkeypatch.setattr(p1, name, fn)
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    goto(at, "Season Tracker")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert not at.error, [str(e.value) for e in at.error]
    return at


def _titles(at) -> list[str]:
    return [html.unescape(re.sub(r"<[^>]+>", "", str(m.value))) for m in at.markdown
            if str(m.value).startswith("<div class='fl-card-title'>")]


@pytest.mark.smoke
def test_the_season_page_shows_the_records_in_order():
    at = _season_page()
    titles = _titles(at)
    assert [t for t in titles if t in SECTIONS] == SECTIONS, titles
    tables = {tuple(f.value.columns): f.value for f in at.dataframe}
    season = tables[("GW", "Points", "Hits", "Overall rank", "Rank move")]
    last = season_record.counted_gws(p1.fetch_bootstrap()["events"], p1.fetch_fixtures())["last"]
    played = [r for r in p1.fetch_entry_history(TEAM_ID)["current"] if r["event"] <= last]
    assert len(season) == len(played) and season.iloc[0]["GW"] == f"GW{played[-1]['event']}"   # the latest first
    transfers = tables[("GW", "Out", "In", "Window", "Out pts", "In pts", "Net", "Hit")]
    captains = tables[("GW", "Captain", "His pts", "Best pick", "Best pts", "Missed")]
    assert len(transfers) >= 1 and len(captains) == len(played)
    assert not any(re.search(r"[-\u2212]0(\.0)?$", str(v)) for v in transfers["Net"]), "never -0"
    accuracy = [str(i.value) for i in at.info if "Nothing scored yet" in str(i.value)] + [
        str(m.value) for m in at.markdown if "the app put players in the right order" in str(m.value)]
    assert len(accuracy) == 1, accuracy                     # in plain words, scored or not yet


@pytest.mark.smoke
def test_the_rank_card_shows_the_headers_rank_for_the_latest_gw():
    at = _season_page()
    text = " ".join(str(m.value) for m in at.markdown)
    header = re.search(r"class='rk-full'>Rank ([\d,]+)<", text)
    card = re.search(r"kpi-label'>Overall rank after GW(\d+)(?: <span[^>]*>[^<]*</span>)?</div>"
                     r"<div class='kpi-value'[^>]*>([\d,]+)<", text)
    assert header and card, (bool(header), bool(card))
    if int(card.group(1)) != (p1.fetch_entry(TEAM_ID).get("current_event") or 0):
        pytest.skip("the header's entry is for a later GW than the Season page's latest")
    assert card.group(2) == header.group(1)


@pytest.mark.smoke
def test_a_team_with_no_finished_gameweek_sees_one_plain_line(monkeypatch, fresh_streamlit_cache):
    real = p1.fetch_entry_history
    last = season_record.counted_gws(p1.fetch_bootstrap()["events"], p1.fetch_fixtures())["last"]

    def first_gw_not_finished(team_id):
        h = real(team_id)
        row = dict(h["current"][-1], event=last + 1)       # joined in the GW being played (or the next one)
        return {**h, "current": [row]}

    at = _season_page(monkeypatch, fetch_entry_history=first_gw_not_finished)
    infos = [str(i.value) for i in at.info]
    assert infos.count(season_record.NO_FINISHED_GW_LINE) == 1, infos
    assert not [t for t in _titles(at) if t in SECTIONS], _titles(at)          # no empty records
    assert not at.dataframe and not at.tabs
