"""News in the app (item 3), display only: Worth a look, a player's details, the captain card, the line for
news FPL's flag doesn't show yet, and the News view; every page without a news file. Fixed news; the smoke
tests read the live FPL API for the team, as the other smoke tests do."""
import html
import json
import re
import shutil
from datetime import timedelta

import pytest

import news
import ui_html
from test_news_collect import NOW, bootstrap


def fact(pid, text, hours_ago=1, status="out", kind="injury", source="BBC", team=1, link="https://bbc.co.uk/a"):
    return {"id": f"{pid}-{text}", "feed": "bbc", "source": source, "headline": text, "link": link,
            "published": news.iso(NOW - timedelta(hours=hours_ago)), "player_id": pid, "team_id": team,
            "type": kind, "status": status, "expected_return": None, "fact": text, "state": "fact"}


ELEMENTS = bootstrap()["elements"]          # Saka (1) no flag; Haaland (5) flagged 75% at 16:00 today
DATA = {**news.empty(), "items": [
    fact(1, "Saka: hamstring injury, out for three weeks", hours_ago=2),
    fact(1, "Saka: back in training", hours_ago=30, status="back in training", kind="return"),
    fact(5, "Haaland: knee knock, doubtful", hours_ago=1, status="doubtful", team=13),      # after FPL's 16:00
    fact(5, "Haaland: scan today", hours_ago=5, status=None, team=13),                    # before FPL's update
    fact(6, "Palmer: scores twice", hours_ago=1, status=None, kind="other", team=6),
    fact(None, "Arsenal: Saliba and Calafiori benched", hours_ago=3, status=None, kind="rotation"),
    {**fact(1, "Saka: Hamstring injury - 75% chance of playing"), "feed": "fpl", "source": "FPL"},
    {**fact(2, "Gabriel: knee injury"), "state": "pending", "fact": None},
]}


def test_news_fpl_hasnt_caught_up_with_says_so_with_its_source():
    assert news.disagrees({"status": "out"}, None) and news.disagrees({"status": "doubtful"}, 100)
    assert not news.disagrees({"status": "out"}, 75)               # FPL flags him already
    assert not news.disagrees({"status": "fit"}, None) and not news.disagrees({"status": None}, None)
    row = news.news_row(DATA["items"][0], NOW, None)
    assert row["flag"] == "News may not be in FPL's flag yet (BBC)" and row["ago"] == "2h ago"


def test_worth_a_look_has_squad_news_newer_than_fpls_last_update():
    rows = news.ahead_of_fpl(DATA, [1, 5, 6], ELEMENTS, NOW)
    assert [r["fact"] for r in rows] == ["Haaland: knee knock, doubtful", "Saka: hamstring injury, out for three weeks"]
    assert rows[0]["flag"] == "" and rows[1]["flag"].startswith("News may not be in FPL's flag yet")
    assert news.ahead_of_fpl(DATA, [6], ELEMENTS, NOW) == []       # "scores twice" isn't availability news
    assert news.ahead_of_fpl(DATA, [2, 3], ELEMENTS, NOW) == []     # not the squad's / no fact yet
    later = NOW + timedelta(hours=news.RECENT_HOURS)
    assert news.ahead_of_fpl(DATA, [1], ELEMENTS, later) == []      # older than 48 hours


def test_a_players_details_show_his_latest_three_facts_without_fpls_own():
    many = {**news.empty(), "items": [{**fact(1, f"Saka: update {k}", hours_ago=k), "headline": f"Saka ruled out: update {k}"}
                                   for k in range(1, 6)]
            + [{**fact(1, "Saka: FPL"), "feed": "fpl"}]}
    rows = news.player_news(many, 1, NOW, None)
    assert [r["fact"] for r in rows] == ["Saka: update 1", "Saka: update 2", "Saka: update 3"]


def test_the_captain_card_line_names_the_source_and_time():
    line = news.captain_news(DATA, 1, 7, ELEMENTS, NOW)
    assert line == ("Saka: hamstring injury, out for three weeks \u00b7 BBC \u00b7 2h ago. "
                    "News may not be in FPL's flag yet (BBC)")
    assert news.captain_news(DATA, 6, 7, ELEMENTS, NOW) == ""       # "scores twice": no line
    assert news.captain_news(DATA, 1, 5, ELEMENTS, NOW + timedelta(hours=49)) == ""


def test_the_news_view_shows_my_team_by_default_everyone_with_the_switch_and_one_club():
    teams = bootstrap()["teams"]
    mine = news.view_rows(DATA, NOW, ELEMENTS, teams, [1, 5])
    assert [r["player"] for r in mine] == ["Haaland", "Saka", "Haaland", "Saka"]
    assert mine[0]["fpl"] == "75% chance" and mine[1]["fpl"] == "No flag" and mine[1]["link"].startswith("https://")
    everyone = news.view_rows(DATA, NOW, ELEMENTS, teams)
    assert len(everyone) == 6 and any(r["club"] == "Club news" and r["player"] == "Arsenal" for r in everyone)
    assert {r["player"] for r in news.view_rows(DATA, NOW, ELEMENTS, teams, None, 1)} == {"Saka", "Arsenal"}


def google(pid, text, feed="google_news", **kw):
    """A Google News fact (the outlet is the source shown, the feed says where it came from)."""
    return {**fact(pid, text, source="AFP.com", link="https://news.google.com/a", **kw), "feed": feed,
            "id": f"{feed}-{pid}-{text}"}


def test_a_google_news_fact_on_its_own_shows_only_in_the_news_view_without_the_flag():
    """Saka has no FPL flag, so 'out' would raise the flag line; from Google News alone it stays in the News
    view, without the flag (Reddit is the same: neither is a direct source)."""
    teams = bootstrap()["teams"]
    for feed in ("google_news", "reddit"):
        alone = {**news.empty(), "items": [google(1, "Saka: hamstring injury, out", feed=feed)]}
        assert news.ahead_of_fpl(alone, [1], ELEMENTS, NOW) == []
        assert news.player_news(alone, 1, NOW, None) == []
        assert news.captain_news(alone, 1, 5, ELEMENTS, NOW) == ""
        [row] = news.view_rows(alone, NOW, ELEMENTS, teams)
        assert row["fact"] == "Saka: hamstring injury, out" and row["source"] == "AFP.com" and row["flag"] == ""


@pytest.mark.parametrize("backer", [
    {**fact(1, "Saka: hamstring, out", hours_ago=20, source="Guardian"), "feed": "guardian"},
    {**fact(1, "Saka: Hamstring injury - Expected back 10 Jan", hours_ago=30), "feed": "fpl", "source": "FPL"},
])
def test_a_google_news_fact_shows_everywhere_once_fpl_or_a_direct_source_says_the_same(backer):
    data = {**news.empty(), "items": [google(1, "Saka: hamstring injury, out"), backer]}
    flag = "News may not be in FPL's flag yet (AFP.com)"
    assert [(r["fact"], r["flag"]) for r in news.ahead_of_fpl(data, [1], ELEMENTS, NOW)] == \
        [("Saka: hamstring injury, out", flag)]
    assert news.player_news(data, 1, NOW, None)[0]["fact"] == "Saka: hamstring injury, out"
    assert news.captain_news(data, 1, 5, ELEMENTS, NOW).startswith("Saka: hamstring injury, out \u00b7 AFP.com")
    assert news.view_rows(data, NOW, ELEMENTS, bootstrap()["teams"])[0]["flag"] == flag


def test_a_direct_source_saying_something_else_doesnt_back_a_google_news_fact():
    """The same player but another status (doubtful), or another type: the Google fact stays in the News view."""
    teams = bootstrap()["teams"]
    for other in (fact(1, "Saka: hamstring injury, doubtful", hours_ago=20, status="doubtful"),
                  fact(1, "Saka: rested", hours_ago=20, kind="rotation"),
                  fact(7, "Odegaard: hamstring injury, out", hours_ago=20)):
        data = {**news.empty(), "items": [google(1, "Saka: hamstring injury, out"), other]}
        assert "Saka: hamstring injury, out" not in [r["fact"] for r in news.player_news(data, 1, NOW, None)]
        assert not news.captain_news(data, 1, 5, ELEMENTS, NOW).startswith("Saka: hamstring injury, out")
        assert "Saka: hamstring injury, out" not in [r["fact"] for r in news.ahead_of_fpl(data, [1], ELEMENTS, NOW)]
        assert [r["flag"] for r in news.view_rows(data, NOW, ELEMENTS, teams)
                if r["fact"] == "Saka: hamstring injury, out"] == [""]


def test_only_a_fact_whose_headline_backs_a_status_shows_where_decisions_are_made():
    """'Gakpo: comes back' and 'Rashford: starts' (ESPN, 21 Dec) go to the News view only; a status or a
    suspension the headline names shows on Home, in a player's details and on the captain line."""
    def direct(pid, text, headline, status, kind, hours_ago=1):
        return {**fact(pid, text, hours_ago=hours_ago, status=status, kind=kind), "headline": headline}
    data = {**news.empty(), "items": [
        direct(5, "Haaland: starts", "Arsenal vs. Man City team news, lineups: Haaland starts", None, "rotation"),
        direct(5, "Haaland: comes back", "Guardiola praises Haaland after he comes back to haunt Spurs", None,
               "return", 2),
        direct(6, "Palmer: suspension confirmed", "Palmer suspension confirmed after fifth booking", None,
               "suspension"),
        direct(1, "Saka: head injury, not a big concern", "Saka head injury not a 'big concern' - Arteta",
               "doubtful", "injury"),                                 # stored before the negation fix
        direct(1, "Saka: back in training", "Saka back in training ahead of Boxing Day", "back in training",
               "return", 3)]}
    assert news.player_news(data, 5, NOW) == [] and news.captain_news(data, 5, None, ELEMENTS, NOW) == ""
    assert [r["fact"] for r in news.player_news(data, 1, NOW)] == ["Saka: back in training"]
    assert news.captain_news(data, 1, 5, ELEMENTS, NOW).startswith("Saka: back in training \u00b7 BBC")
    assert [r["fact"] for r in news.ahead_of_fpl(data, [1, 5, 6], ELEMENTS, NOW)] == [
        "Palmer: suspension confirmed", "Saka: back in training"]
    assert len(news.view_rows(data, NOW, ELEMENTS, bootstrap()["teams"])) == 5       # all of them here


def test_the_direct_sources_are_fpl_and_the_outlets_own_feeds():
    import importlib.util
    from conftest import ROOT
    spec = importlib.util.spec_from_file_location("collect_news_feeds", ROOT / "jobs" / "collect_news.py")
    cn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cn)
    assert set(news.DIRECT_FEEDS) == {"fpl", "bbc", "sky", "guardian", "espn"} == {"fpl", *cn.FEEDS}


def test_an_empty_or_missing_file_shows_nothing():
    for data in (news.empty(), news.load("does-not-exist.json")):
        assert news.ahead_of_fpl(data, [1], ELEMENTS, NOW) == [] and news.player_news(data, 1, NOW) == []
        assert news.captain_news(data, 1, 5, ELEMENTS, NOW) == "" and news.view_rows(data, NOW, ELEMENTS, []) == []


def test_ago_text():
    assert [news.ago_text(news.iso(NOW - timedelta(minutes=m)), NOW) for m in (2, 45, 125, 3000)] == \
        ["just now", "45m ago", "2h ago", "2d ago"]


def test_the_html_escapes_the_news_and_links_only_to_web_pages():
    rows = news.view_rows({**news.empty(), "items": [fact(1, "Saka: <b>out</b>", link="javascript:alert(1)")]},
                          NOW, ELEMENTS, bootstrap()["teams"])
    for h in (ui_html.news_table_html(rows), ui_html.news_rows_html(rows)):
        assert "<b>out</b>" not in h and "&lt;b&gt;out&lt;/b&gt;" in h and "javascript:" not in h
        assert "\n" not in h
    ok = news.view_rows(DATA, NOW, ELEMENTS, bootstrap()["teams"], [1])
    assert "href='https://bbc.co.uk/a' target='_blank' rel='noopener noreferrer'" in ui_html.news_table_html(ok)
    wl = ui_html.worth_a_look_html([("Saka", "FPL gives 75% chance of playing")], news.ahead_of_fpl(DATA, [1], ELEMENTS, NOW))
    assert "<b>Saka</b>: hamstring injury, out for three weeks" in wl and "BBC \u00b7 2h ago" in wl
    assert "News may not be in FPL&#39;s flag yet (BBC)" in wl and "\n" not in wl
    assert "Nobody below" in ui_html.worth_a_look_html([], []) and "Nobody below" not in wl


def test_news_is_a_third_players_view_in_the_url():
    import app_nav
    assert app_nav.VIEWS["players"][-1] == ("news", "News")
    assert app_nav.page_of("players", "news") == "News" and app_nav.WHERE["News"] == ("players", "news")


# ── the pages ──

PAGES = ["Home", "My Squad", "Fixture Planner", "Transfer Planner", "Use Chips", "Scout", "News",
         "Season Tracker", "AI Analyst"]


def _app(tmp_path, monkeypatch, news_items=None, page="Home", picked=None):
    from streamlit.testing.v1 import AppTest
    from conftest import ROOT, TEAM_ID, goto
    d = tmp_path / "data"
    shutil.copytree(ROOT / "data", d)
    (d / "news.json").unlink(missing_ok=True)
    if news_items is not None:
        (d / "news.json").write_text(news.dumps({**news.empty(), "items": news_items}), encoding="utf-8")
    monkeypatch.setenv("FPL_DATA_DIR", str(d))
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    if picked is not None:
        at.session_state["fl_player"] = picked
    goto(at, page)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at, html.unescape(" ".join(str(m.value) for m in at.markdown))


@pytest.mark.smoke
@pytest.mark.parametrize("page", PAGES)
def test_every_page_without_a_news_file(page, tmp_path, monkeypatch, fresh_streamlit_cache):
    at, text = _app(tmp_path, monkeypatch, None, page)
    assert not at.error and "News may not be in FPL" not in text and "Latest news" not in text
    if page == "News":
        assert "No news facts here from the last 7 days." in text


@pytest.mark.smoke
def test_home_shows_squad_news_with_source_time_and_the_flag_line(tmp_path, monkeypatch, fresh_streamlit_cache):
    """A fact on every player (an hour old, newer than FPL's last update): Worth a look lists the squad's, the
    captain card has one line, and a player's details show his."""
    import pandas as pd
    from conftest import ROOT
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)
    ids = pd.read_csv(ROOT / "data" / "fpl_predictions.csv")["player_id"].astype(int).tolist()
    items = [{**fact(pid, f"Player{pid}: hamstring injury, out"), "published": news.iso(now - timedelta(hours=1)),
              "id": f"x{pid}", "source": "Sky Sports"} for pid in ids]
    at, text = _app(tmp_path, monkeypatch, items)
    look = text[text.index("Worth a look"):]
    assert re.search(r"Player\d+</b>: hamstring injury, out <span class='fl-small'>\u00b7 Sky Sports \u00b7 1h ago", look)
    captain = re.search(r"home-decision-sub'>(Player\d+: hamstring injury, out \u00b7 Sky Sports \u00b7 1h ago[^<]*)<", text)
    assert captain, text[:3000]
    squad_id = int(re.search(r"Player(\d+)", captain.group(1)).group(1))
    _, text = _app(tmp_path / "2", monkeypatch, items, picked=squad_id)
    assert "Latest news" in text and f"Player{squad_id}</b>: hamstring injury, out" in text


@pytest.mark.smoke
def test_the_news_view_lists_facts_with_links(tmp_path, monkeypatch, fresh_streamlit_cache):
    import pandas as pd
    from conftest import ROOT
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)
    ids = pd.read_csv(ROOT / "data" / "fpl_predictions.csv")["player_id"].astype(int).tolist()
    items = [{**fact(pid, f"Player{pid}: back in training", status="back in training", kind="return"),
              "published": news.iso(now - timedelta(hours=3)), "id": f"y{pid}"} for pid in ids]
    at, text = _app(tmp_path, monkeypatch, items, "News")
    assert text.count("<tr>") == 1 + 15                      # my team's 15 by default, plus the header row
    assert text.count("class='fl-row'") == 15 and "href='https://bbc.co.uk/a'" in text
    next(t for t in at.toggle if t.label == "All players").set_value(True)
    at.run()
    assert html.unescape(" ".join(str(m.value) for m in at.markdown)).count("<tr>") == 1 + len(ids)
