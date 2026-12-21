"""News dates (21 Dec): an item counts by its own date (the publisher's, the post's or FPL's), and an out,
injury or doubtful item goes once the player has played since it with no FPL flag. Applied when the app loads
the file (news.current), so items already in data/news.json go at once."""
from datetime import datetime, timedelta, timezone

import news

NOW = datetime(2026, 12, 21, 22, 0, tzinfo=timezone.utc)
ELEMENTS = [{"id": 1, "web_name": "Raya", "team": 1, "chance_of_playing_next_round": None, "news_added": None},
            {"id": 2, "web_name": "Saka", "team": 1, "chance_of_playing_next_round": None, "news_added": None}]
TEAMS = [{"id": 1, "name": "Arsenal"}, {"id": 2, "name": "Newcastle"}]


def item(pid, fact, published, feed="bbc", source="BBC", status="out", kind="injury"):
    return {"id": f"{feed}-{pid}-{published}", "feed": feed, "source": source, "headline": f"{fact} ruled out",
            "link": "https://example.com/a", "published": news.iso(published), "player_id": pid, "team_id": 1,
            "type": kind, "status": status, "expected_return": None, "fact": fact, "state": "fact"}


def match(fid, kickoff, played):
    """A played fixture (finished_provisional, with its stats) whose bps list names the players who played."""
    return {"id": fid, "event": 16, "team_h": 1, "team_a": 2, "kickoff_time": news.iso(kickoff),
            "finished": False, "finished_provisional": True, "team_h_score": 1, "team_a_score": 1,
            "stats": [{"identifier": "bps", "h": [{"value": 12, "element": p} for p in played], "a": []}]}


def shown(data, fixtures, elements=ELEMENTS):
    """The facts the News view shows after the app's load-time rules."""
    return [r["fact"] for r in news.view_rows(news.current(data, NOW, fixtures, elements), NOW, elements, TEAMS)]


def test_an_item_with_an_old_publication_date_is_dropped():
    """A BBC report dated 21 Nov is a month old, whatever day it was collected."""
    old = item(2, "Saka: hamstring, out", datetime(2026, 11, 21, 18, 0, tzinfo=timezone.utc))
    data = {**news.empty(), "items": [old]}
    assert shown(data, []) == []
    assert news.prune([old], NOW) == []


def test_an_item_without_a_trustworthy_date_is_dropped():
    """Google News gave an AFP report from 21 Nov as 27 hours old: its date is Google's, not the article's. An item
    without a readable date is left out too. The same report from BBC shows."""
    afp = item(1, "Raya: injury, out", NOW - timedelta(hours=27), feed="google_news", source="AFP.com")
    undated = {**item(1, "Raya: knee, out", NOW), "published": "sometime"}
    bbc = item(1, "Raya: knee injury, out", NOW - timedelta(hours=27))
    assert shown({**news.empty(), "items": [afp, undated]}, []) == []
    assert news.facts({**news.empty(), "items": [afp, undated]}, NOW) == []
    assert news.prune([afp, undated], NOW) == []
    assert shown({**news.empty(), "items": [afp, bbc]}, []) == ["Raya: knee injury, out"]


def test_an_out_item_goes_once_he_has_played_since_it_with_no_fpl_flag():
    """Saka 'out' on 15 Dec, then he played on 20 Dec and FPL shows no flag: the report is out of date. While FPL
    flags him (75%), it stays."""
    data = {**news.empty(), "items": [item(2, "Saka: hamstring, out", NOW - timedelta(days=6))]}
    played = [match(160, NOW - timedelta(days=1, hours=4), played=[2])]
    assert shown(data, played) == []
    assert shown(data, [match(160, NOW - timedelta(days=1, hours=4), played=[1])]) == ["Saka: hamstring, out"]
    flagged = [{**ELEMENTS[0]}, {**ELEMENTS[1], "chance_of_playing_next_round": 75}]
    assert shown(data, played, flagged) == ["Saka: hamstring, out"]


def test_a_current_item_still_shows_including_an_injury_in_his_latest_match():
    """Raya hurt in the match that kicked off at 17:30 yesterday, reported at 19:00, FPL not flagging him yet: he
    has played since nothing after the report, so it shows. A fresh doubtful report shows too."""
    kickoff = NOW - timedelta(hours=28, minutes=30)
    raya = item(1, "Raya: knee injury, out", kickoff + timedelta(hours=1, minutes=30))
    saka = item(2, "Saka: knock, doubtful", NOW - timedelta(hours=2), status="doubtful")
    data = {**news.empty(), "items": [raya, saka]}
    assert shown(data, [match(160, kickoff, played=[1, 2])]) == ["Saka: knock, doubtful", "Raya: knee injury, out"]
