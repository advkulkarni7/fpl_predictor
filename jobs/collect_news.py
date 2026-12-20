"""Collect football news into data/news.json (run by the precompute workflow on every trigger; stdlib only).

Sources, all free: FPL's own player news (bootstrap-static, the most trusted), the BBC Sport, Sky Sports and
Guardian Premier League RSS feeds, a Google News RSS search per club, ESPN's public Premier League news JSON
(unofficial: a failure is normal), and r/FantasyPL team-news threads when REDDIT_CLIENT_ID and
REDDIT_CLIENT_SECRET are set. A source that fails is skipped and recorded as "failed" in the file's
"sources" and in pipeline_meta.json's news_sources; it never fails the run or adds a warning.

The file is rewritten only when its contents change, and at most once an hour (MIN_GAP_MINUTES) unless the
run is forced (FORCE=true, a manual run). pipeline_meta.json gets news_sources and news_facts (only when they
change; its other keys, generated_at included, are left alone).

    python jobs/collect_news.py            # FORCE=true in the environment runs even within the hour
"""
from __future__ import annotations

import base64
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import news  # noqa: E402

DATA_DIR = ROOT / "data"
NEWS_PATH = DATA_DIR / news.NEWS_FILE
META_PATH = DATA_DIR / "pipeline_meta.json"
BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
TIMEOUT_S = 20                  # per request; a source slower than this counts as failed
USER_AGENT = "fpl-news-collector/1.0"
MIN_GAP_MINUTES = 55            # news is committed at most once an hour (a few minutes' slack for the cron)

# feed key -> (source name shown with each fact, URL, parser)
FEEDS = {
    "bbc": ("BBC", "https://feeds.bbci.co.uk/sport/football/premier-league/rss.xml", "rss"),
    "sky": ("Sky Sports", "https://www.skysports.com/rss/11661", "rss"),
    "guardian": ("Guardian", "https://www.theguardian.com/football/premierleague/rss", "rss"),
    "espn": ("ESPN", "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/news?limit=50", "espn"),
}
GOOGLE_NEWS_URL = "https://news.google.com/rss/search?"
# one search per club, the last day only, worded for team news (Google's OR and quotes)
GOOGLE_QUERY = ('"{club}" (injury OR "team news" OR "ruled out" OR fitness OR suspended OR doubt OR return '
                'OR "press conference") when:1d')
GOOGLE_PER_CLUB = 15            # the newest 15 results per club (the search gives up to 100)
GOOGLE_OK_SHARE = 0.5           # Google News counts as "ok" when at least half the clubs' searches answer
REDDIT_TOKEN_URL = "https://www.reddit.com/api/v1/access_token"
REDDIT_SEARCH_URL = "https://oauth.reddit.com/r/FantasyPL/search?"
REDDIT_QUERY = 'title:"team news" OR title:"press conference" OR title:"injury news"'
REDDIT_LIMIT = 50               # posts per search (Reddit's page size)
FETCH_ERRORS = (urllib.error.URLError, TimeoutError, OSError, ET.ParseError, ValueError, KeyError, TypeError)


def http_get(url: str, headers: dict | None = None, data: bytes | None = None) -> bytes:
    """One request's body (raises on a failed request or an HTTP error)."""
    req = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT, **(headers or {})})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        return resp.read()


def _failed(feed: str, exc: BaseException) -> str:
    print(f"News source {feed}: failed ({type(exc).__name__}: {str(exc)[:120]})")
    return "failed"


def reddit_items(env: dict, fetch=http_get) -> tuple[list[dict], str]:
    """r/FantasyPL team-news and press-conference posts from the last week (OAuth app-only token)."""
    cid, secret = env.get("REDDIT_CLIENT_ID", ""), env.get("REDDIT_CLIENT_SECRET", "")
    if not cid or not secret:
        return [], "skipped (no keys)"
    auth = base64.b64encode(f"{cid}:{secret}".encode()).decode()
    token = json.loads(fetch(REDDIT_TOKEN_URL, {"Authorization": f"Basic {auth}"},
                             b"grant_type=client_credentials"))["access_token"]
    q = urllib.parse.urlencode({"q": REDDIT_QUERY, "restrict_sr": 1, "sort": "new", "t": "week",
                                "limit": REDDIT_LIMIT})
    return news.parse_reddit(fetch(REDDIT_SEARCH_URL + q, {"Authorization": f"Bearer {token}"})), "ok"


def collect(bootstrap: dict, now: datetime, env: dict, fetch=http_get) -> tuple[list[dict], dict]:
    """(every source's items, {source: "ok" | "failed" | "skipped (no keys)"})."""
    items = news.fpl_items(bootstrap, now)
    sources = {"fpl": "ok"}
    for feed, (source, url, kind) in FEEDS.items():
        try:
            body = fetch(url)
            items += news.parse_rss(body, feed, source) if kind == "rss" else news.parse_espn(body, feed, source)
            sources[feed] = "ok"
        except FETCH_ERRORS as exc:
            sources[feed] = _failed(feed, exc)
    answered = 0
    for team in bootstrap.get("teams", []) or []:
        q = GOOGLE_QUERY.format(club=team["name"])
        url = GOOGLE_NEWS_URL + urllib.parse.urlencode({"q": q, "hl": "en-GB", "gl": "GB", "ceid": "GB:en"})
        try:
            found = news.parse_rss(fetch(url), "google_news", "Google News")
            items += sorted(found, key=lambda it: it["published"], reverse=True)[:GOOGLE_PER_CLUB]
            answered += 1
        except FETCH_ERRORS as exc:
            _failed(f"google_news {team['name']}", exc)
    n_teams = len(bootstrap.get("teams", []) or [])
    print(f"News source google_news: {answered} of {n_teams} club searches answered")
    sources["google_news"] = "ok" if n_teams and answered >= GOOGLE_OK_SHARE * n_teams else "failed"
    try:
        found, sources["reddit"] = reddit_items(env, fetch)
        items += found
    except FETCH_ERRORS as exc:
        sources["reddit"] = _failed("reddit", exc)
    return items, sources


def minutes_since(stamp: str | None, now: datetime) -> float | None:
    """Minutes since an ISO time, or None."""
    when = news.parse_time(stamp)
    return None if when is None else (now - when).total_seconds() / 60.0


def sync_meta(data: dict, meta_path: Path = META_PATH) -> bool:
    """Copy the news run's sources and facts into pipeline_meta.json when they differ; True if written."""
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"pipeline_meta.json not updated ({type(exc).__name__}): no projections run has written it yet")
        return False
    want = {"news_sources": data.get("sources") or {}, "news_facts": data.get("facts") or {"status": "skipped"}}
    if all(meta.get(k) == v for k, v in want.items()):
        return False
    meta.update(want)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
    return True


def write_if_changed(old: dict, new: dict, now: datetime, path: Path = NEWS_PATH) -> bool:
    """Write the file only when its items, sources, facts or AI usage changed; True if written."""
    keys = ("sources", "facts", "ai_usage")
    if news.same_items(old.get("items", []), new["items"]) and all(old.get(k) == new.get(k) for k in keys):
        return False
    new["updated"] = news.iso(now)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(news.dumps(new), encoding="utf-8", newline="\n")    # the same bytes on Windows and Linux
    tmp.replace(path)
    return True


def run(now: datetime, force: bool, env: dict, fetch=http_get, news_path: Path = NEWS_PATH,
        meta_path: Path = META_PATH) -> dict:
    """One news run: collect, merge, write if changed, sync pipeline_meta.json. Returns a summary."""
    old = news.load(news_path)
    gap = minutes_since(old.get("updated"), now)
    if not force and gap is not None and gap < MIN_GAP_MINUTES:
        print(f"News updated {gap:.0f} min ago: nothing to do until {MIN_GAP_MINUTES} min have passed")
        return {"skipped": True, "meta_written": sync_meta(old, meta_path)}
    try:
        bootstrap = json.loads(fetch(BOOTSTRAP_URL))
    except FETCH_ERRORS as exc:
        _failed("fpl", exc)          # FPL down or updating: nothing can be matched; the next run retries
        return {"skipped": True, "meta_written": False}
    index = news.name_index(bootstrap)
    collected, sources = collect(bootstrap, now, env, fetch)
    items = news.merge(old.get("items", []), collected, index, now)
    new = {**old, "sources": sources, "items": items}
    written = write_if_changed(old, new, now, news_path)
    summary = {"skipped": False, "written": written, "collected": len(collected), "items": len(items),
               "pending": sum(it.get("state") == "pending" for it in items), "sources": sources,
               "meta_written": sync_meta(new if written else old, meta_path)}
    print(f"News: {json.dumps(summary)}")
    return summary


def main() -> int:
    force = os.environ.get("FORCE", "").lower() == "true"
    run(datetime.now(timezone.utc), force, dict(os.environ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
