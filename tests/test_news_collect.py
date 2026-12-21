"""News collection (item 1): the feed parsers, name matching, the stored file and the hourly job, on fixed
sample feeds. Nothing here touches the network."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import news
from conftest import ROOT

import importlib.util
_spec = importlib.util.spec_from_file_location("collect_news", ROOT / "jobs" / "collect_news.py")
cn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cn)

NOW = datetime(2026, 12, 20, 20, 0, tzinfo=timezone.utc)

BBC_RSS = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:media="http://search.yahoo.com/mrss/"><channel><title>BBC Sport</title>
<item><title>Saka ruled out for three weeks with hamstring injury</title>
<description>Arsenal winger Bukayo Saka will miss ...</description>
<link>https://www.bbc.co.uk/sport/football/articles/abc?at_medium=RSS</link>
<pubDate>Sun, 20 Dec 2026 18:00:00 GMT</pubDate></item>
<item><title>Gakpo nets twice as Liverpool beat Spurs</title>
<link>https://www.bbc.co.uk/sport/football/videos/xyz</link>
<pubDate>Sat, 19 Dec 2026 20:17:15 GMT</pubDate></item>
<item><title>No date on this one</title><link>https://example.com/x</link></item>
</channel></rss>"""

GOOGLE_RSS = b"""<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel><title>Google News</title>
<item><title>Gabriel injury blow for Arsenal ahead of Brentford trip - London Evening Standard</title>
<link>https://news.google.com/rss/articles/CBMi1</link><pubDate>Sun, 20 Dec 2026 15:22:26 GMT</pubDate>
<source url="https://www.standard.co.uk">London Evening Standard</source></item>
<item><title>Gabriel injury blow for Arsenal ahead of Brentford trip - Football London</title>
<link>https://news.google.com/rss/articles/CBMi2</link><pubDate>Sun, 20 Dec 2026 15:40:00 GMT</pubDate>
<source url="https://www.football.london">Football London</source></item>
</channel></rss>"""

ESPN_JSON = json.dumps({"header": "Premier League News", "articles": [
    {"headline": "Haaland doubtful for Boxing Day with knee knock", "published": "2026-12-20T19:35:24Z",
     "links": {"web": {"href": "https://www.espn.com/soccer/story/_/id/1"}}},
    {"headline": "", "published": "2026-12-20T19:00:00Z", "links": {}},
]}).encode()

REDDIT_JSON = json.dumps({"data": {"children": [
    {"data": {"title": "Arteta press conference: Saka out, Martinelli back in training",
              "created_utc": 1766250000, "permalink": "/r/FantasyPL/comments/abc/arteta/"}}]}}).encode()


def bootstrap():
    """Two clubs; Arsenal has three players called Gabriel (as in 2026/27), and two Palmers in the league."""
    el = lambda i, web, first, second, team, **kw: {"id": i, "web_name": web, "first_name": first,
                                                    "second_name": second, "known_name": "", "team": team,
                                                    "status": "a", "news": "", "news_added": None,
                                                    "chance_of_playing_next_round": None, **kw}
    return {
        "teams": [{"id": 1, "name": "Arsenal", "short_name": "ARS"}, {"id": 13, "name": "Man City", "short_name": "MCI"},
                  {"id": 6, "name": "Chelsea", "short_name": "CHE"}, {"id": 8, "name": "Crystal Palace", "short_name": "CRY"}],
        "elements": [
            el(1, "Saka", "Bukayo", "Saka", 1),
            el(2, "Gabriel", "Gabriel", "dos Santos Magalhães", 1),
            el(3, "Martinelli", "Gabriel", "Martinelli Silva", 1),
            el(4, "G.Jesus", "Gabriel", "Fernando de Jesus", 1),
            el(5, "Haaland", "Erling", "Haaland", 13, status="d", chance_of_playing_next_round=75,
               news="Knee injury - 75% chance of playing", news_added="2026-12-20T16:00:07.5Z"),
            el(6, "Palmer", "Cole", "Palmer", 6),
            el(7, "Palmer", "Kaine", "Palmer", 8),
            el(8, "Ødegaard", "Martin", "Ødegaard", 1, status="i", chance_of_playing_next_round=0,
               news="Ankle injury - Expected back 2 Jan", news_added="2026-12-01T10:00:00Z"),
        ],
    }


# ── parsers ──

def test_rss_items_have_headline_source_time_and_link_only():
    items = news.parse_rss(BBC_RSS, "bbc", "BBC")
    assert [i["headline"] for i in items] == ["Saka ruled out for three weeks with hamstring injury",
                                              "Gakpo nets twice as Liverpool beat Spurs"]   # no date: skipped
    first = items[0]
    assert set(first) == {"id", "feed", "source", "headline", "link", "published"}         # never article text
    assert first["source"] == "BBC" and first["published"] == "2026-12-20T18:00:00+00:00"
    assert first["link"].startswith("https://www.bbc.co.uk/")


def test_google_news_takes_the_outlet_as_source_and_cuts_it_from_the_title():
    items = news.parse_rss(GOOGLE_RSS, "google_news", "Google News")
    assert items[0]["headline"] == "Gabriel injury blow for Arsenal ahead of Brentford trip"
    assert items[0]["source"] == "London Evening Standard" and items[1]["source"] == "Football London"


def test_espn_and_reddit_parsers():
    espn = news.parse_espn(ESPN_JSON)
    assert len(espn) == 1 and espn[0]["source"] == "ESPN" and espn[0]["published"] == "2026-12-20T19:35:24+00:00"
    red = news.parse_reddit(REDDIT_JSON)
    assert red[0]["source"] == "r/FantasyPL" and red[0]["link"].startswith("https://www.reddit.com/r/FantasyPL/")
    assert red[0]["published"] == "2025-12-20T17:00:00+00:00"


def test_fpl_items_are_facts_in_fpls_own_words_from_the_last_week():
    items = news.fpl_items(bootstrap(), NOW)
    assert len(items) == 1                                      # Ødegaard's news is 19 days old
    it = items[0]
    assert it["player_id"] == 5 and it["team_id"] == 13 and it["state"] == "fact"
    assert it["fact"] == "Haaland: Knee injury - 75% chance of playing"
    assert (it["type"], it["status"], it["source"]) == ("injury", "doubtful", "FPL")


def test_fpl_flags_in_words():
    assert news.fpl_status({"status": "s", "chance_of_playing_next_round": 0}) == ("suspension", "out")
    assert news.fpl_status({"status": "i", "chance_of_playing_next_round": 0}) == ("injury", "out")
    assert news.fpl_status({"status": "d", "chance_of_playing_next_round": 50}) == ("injury", "doubtful")
    assert news.fpl_status({"status": "u", "chance_of_playing_next_round": 0}) == ("transfer", "out")


# ── name matching ──

def test_a_name_matches_one_player_using_the_club():
    idx = news.name_index(bootstrap())
    assert news.match_player("Saka", 1, idx) == (1, 1)
    assert news.match_player("Bukayo Saka", None, idx) == (1, 1)
    assert news.match_player("Odegaard", 1, idx) == (8, 1)            # accents don't matter
    assert news.match_player("Cole Palmer", None, idx) == (6, 6)
    assert news.match_player("Palmer", 6, idx) == (6, 6)              # the club tells the two apart


def test_an_ambiguous_name_goes_to_the_club_not_a_player():
    idx = news.name_index(bootstrap())
    assert news.match_player("Gabriel", 1, idx) == (None, 1)          # three Arsenal players called Gabriel
    assert news.match_player("Palmer", None, idx) == (None, None)     # two Palmers, no club: no guess
    assert news.match_player("Martinelli", 1, idx) == (3, 1)


def test_a_name_from_another_club_is_matched_across_the_league():
    idx = news.name_index(bootstrap())
    assert news.match_player("Haaland", 1, idx) == (5, 13)            # an Arsenal story naming Haaland
    assert news.match_player("Nobody", 1, idx) == (None, 1)


def test_club_aliases():
    idx = news.name_index(bootstrap())
    assert news.clubs_named("Manchester City boost as Haaland trains", idx) == [13]
    assert news.club_of("Man City", idx) == 13 and news.club_of("Palace", idx) == 8


def test_only_headlines_naming_a_player_with_news_words_go_to_the_ai():
    idx = news.name_index(bootstrap())
    assert news.worth_sending("Saka ruled out for three weeks", idx)
    assert not news.worth_sending("Gakpo nets twice as Liverpool beat Spurs", idx)   # no player we know
    assert not news.worth_sending("Saka scores twice", idx)                          # no availability news


# ── the stored file ──

def test_merge_keeps_new_items_worth_a_fact_once_and_drops_the_same_story_from_another_outlet():
    idx = news.name_index(bootstrap())
    # the two outlets' copies, as a dated feed lists them (Google News's own items are left out: news.dated)
    found = news.parse_rss(BBC_RSS, "bbc", "BBC") + news.parse_rss(GOOGLE_RSS, "sky", "Sky Sports")
    assert news.merge([], news.parse_rss(GOOGLE_RSS, "google_news", "Google News"), idx, NOW) == []
    items = news.merge([], found, idx, NOW)
    heads = [i["headline"] for i in items]
    assert heads.count("Gabriel injury blow for Arsenal ahead of Brentford trip") == 1
    assert "Gakpo nets twice as Liverpool beat Spurs" not in heads
    assert all(i["state"] == "pending" and i["fact"] is None for i in items)
    again = news.merge(items, found, idx, NOW)
    assert news.same_items(items, again)                              # nothing new: the same items


def test_prune_keeps_a_week_and_at_most_600_items_facts_first():
    old = {"id": "old", "feed": "bbc", "headline": "x", "published": news.iso(NOW - timedelta(days=8)), "state": "fact"}
    many = [{"id": str(i), "feed": "bbc", "headline": str(i), "published": news.iso(NOW - timedelta(minutes=i)),
             "state": "fact" if i % 2 else "pending"} for i in range(700)]
    kept = news.prune([old] + many, NOW)
    assert len(kept) == news.MAX_ITEMS and "old" not in {k["id"] for k in kept}
    assert sum(k["state"] == "fact" for k in kept) == 350                  # every fact kept before pending ones
    assert [k["published"] for k in kept] == sorted((k["published"] for k in kept), reverse=True)


def test_the_file_round_trips_one_item_per_line(tmp_path):
    data = {**news.empty(), "items": news.merge([], news.parse_rss(BBC_RSS, "bbc", "BBC"),
                                                 news.name_index(bootstrap()), NOW)}
    text = news.dumps(data)
    assert text.count("\n") == len(data["items"]) + 3          # the header, "items": [, each item, ]}
    (tmp_path / "news.json").write_text(text, encoding="utf-8")
    assert news.load(tmp_path / "news.json")["items"] == data["items"]


def test_a_missing_or_broken_file_loads_as_empty(tmp_path):
    assert news.load(tmp_path / "missing.json")["items"] == []
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    assert news.load(tmp_path / "bad.json")["items"] == []


# ── the job ──

def fake_fetch(fail=()):
    """Answers for every source the job asks; URLs containing any of `fail` raise as a failed request."""
    def fetch(url, headers=None, data=None):
        if any(f in url for f in fail):
            raise cn.urllib.error.URLError("blocked")
        if "bootstrap-static" in url:
            return json.dumps(bootstrap()).encode()
        if "news.google.com" in url:
            return GOOGLE_RSS
        if "espn.com" in url:
            return ESPN_JSON
        return BBC_RSS
    return fetch


@pytest.fixture(autouse=True)
def no_pause(monkeypatch):
    """The real job waits GOOGLE_PAUSE_S between the clubs' searches; the tests don't."""
    monkeypatch.setattr(cn, "GOOGLE_PAUSE_S", 0)


def test_the_clubs_searches_are_spaced_out():
    waits = []
    cn.collect(bootstrap(), NOW, {}, fake_fetch(), waits.append)
    assert len(waits) == len(bootstrap()["teams"]) - 1          # between searches, not before the first


@pytest.fixture
def files(tmp_path):
    meta = tmp_path / "pipeline_meta.json"
    meta.write_text(json.dumps({"generated_at": "2026-12-20T18:36:00+00:00", "status": "ready", "warnings": []}),
                    encoding="utf-8")
    return tmp_path / "news.json", meta


def test_a_run_writes_the_news_and_records_each_source(files):
    path, meta = files
    out = cn.run(NOW, False, {}, fake_fetch(fail=("theguardian",)), path, meta)
    assert out["written"]
    data = news.load(path)
    assert data["sources"]["guardian"] == "failed" and data["sources"]["bbc"] == "ok"
    assert data["sources"]["google_news"] == "ok" and data["sources"]["reddit"] == "skipped (no keys)"
    m = json.loads(meta.read_text(encoding="utf-8"))
    assert m["news_sources"] == data["sources"] and m["warnings"] == [] and m["status"] == "ready"
    assert m["generated_at"] == "2026-12-20T18:36:00+00:00"            # the projections' time is left alone
    assert m["news_facts"]["status"].startswith("skipped")             # no AI key in this run


def test_a_second_run_with_nothing_new_writes_nothing(files):
    path, meta = files
    cn.run(NOW, False, {}, fake_fetch(), path, meta)
    before = (path.read_bytes(), meta.read_bytes())
    out = cn.run(NOW + timedelta(hours=1), False, {}, fake_fetch(), path, meta)
    assert not out["written"] and not out["meta_written"]
    assert (path.read_bytes(), meta.read_bytes()) == before


def test_news_is_written_at_most_once_an_hour_unless_forced(files):
    path, meta = files
    cn.run(NOW, False, {}, fake_fetch(), path, meta)
    calls = []
    fetch = lambda url, headers=None, data=None: calls.append(url) or fake_fetch()(url)
    assert cn.run(NOW + timedelta(minutes=30), False, {}, fetch, path, meta)["skipped"] and not calls
    assert not cn.run(NOW + timedelta(minutes=30), True, {}, fetch, path, meta)["skipped"]   # a manual run


def test_fpl_down_writes_nothing(files):
    path, meta = files
    out = cn.run(NOW, False, {}, fake_fetch(fail=("bootstrap-static",)), path, meta)
    assert out["skipped"] and not path.exists()


def test_google_news_fails_only_when_most_clubs_dont_answer(files):
    path, meta = files
    cn.run(NOW, False, {}, fake_fetch(fail=("news.google.com",)), path, meta)
    assert news.load(path)["sources"]["google_news"] == "failed"


def test_reddit_only_with_both_keys():
    assert cn.reddit_items({"REDDIT_CLIENT_ID": "x"}) == ([], "skipped (no keys)")
    seen = []

    def fetch(url, headers=None, data=None):
        seen.append((url, headers, data))
        return b'{"access_token": "t"}' if "access_token" in url else REDDIT_JSON
    items, status = cn.reddit_items({"REDDIT_CLIENT_ID": "id", "REDDIT_CLIENT_SECRET": "s"}, fetch)
    assert status == "ok" and items[0]["source"] == "r/FantasyPL"
    assert seen[1][1] == {"Authorization": "Bearer t"}


def test_the_workflow_collects_news_on_every_run_and_commits_it():
    wf = (ROOT / ".github" / "workflows" / "precompute.yaml").read_text(encoding="utf-8")
    step = wf[wf.index("- name: Collect football news"):wf.index("- name: Commit updated artifacts")]
    assert "if:" not in step and "continue-on-error: true" in step and "jobs/collect_news.py" in step
    commit = wf[wf.index("- name: Commit updated artifacts"):]
    assert "if: steps.due" not in commit.split("run:")[0]                 # commits after a news-only run too
    adds = next(line for line in commit.splitlines() if line.strip().startswith("for f in data/"))
    assert "data/news.json" in adds
    assert 'git push origin "HEAD:${GITHUB_REF_NAME}"' in commit         # the branch it runs on, never main
    # one group per branch: a run on a test branch never cancels, blocks or queues behind main's runs
    assert "group: precompute-${{ github.ref }}" in wf and "cancel-in-progress: false" in wf
