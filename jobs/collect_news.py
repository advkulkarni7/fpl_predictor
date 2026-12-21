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
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import ai_client  # noqa: E402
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
GOOGLE_PAUSE_S = 1.0            # between the clubs' searches (several runs in a row from one machine got 429s)
REDDIT_TOKEN_URL = "https://www.reddit.com/api/v1/access_token"
REDDIT_SEARCH_URL = "https://oauth.reddit.com/r/FantasyPL/search?"
REDDIT_QUERY = 'title:"team news" OR title:"press conference" OR title:"injury news"'
REDDIT_LIMIT = 50               # posts per search (Reddit's page size)
FETCH_ERRORS = (urllib.error.URLError, TimeoutError, OSError, ET.ParseError, ValueError, KeyError, TypeError)

# The AI's facts (Groq, ai_client.FACTS_MODEL). The data job keeps to half of the model's daily limits over
# any 24 hours, so the rest is there for anything else on the key; the analyst uses another model, whose
# limits are its own.
FACTS_BUDGET_TOKENS = ai_client.GROQ_DAY_TOKENS // 2       # 100,000 tokens in 24 hours
FACTS_BUDGET_REQUESTS = ai_client.GROQ_DAY_REQUESTS // 2   # 50 calls in 24 hours
MAX_CALLS_PER_RUN = 2           # 24 hourly runs x 2 = 48 calls a day at most, under the 50
BATCH_ITEMS = 20                # headlines per call
CALL_MAX_TOKENS = 3000          # a call's answer, the model's reasoning included
CALL_TOKENS_GUESS = 4500        # a call's tokens before it's made (prompt ~1,000-1,500 + the answer's cap)
REASONING = "low"               # gpt-oss reasons before answering; "low" keeps that short
RETRY_WAIT_MAX_S = 30           # after a 429 asking for a wait this short, wait and try once more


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


def collect(bootstrap: dict, now: datetime, env: dict, fetch=http_get, sleep=time.sleep) -> tuple[list[dict], dict]:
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
    for k, team in enumerate(bootstrap.get("teams", []) or []):
        if k:
            sleep(GOOGLE_PAUSE_S)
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


def _ask(key: str, batch: list[dict], call, sleep) -> ai_client.Reply:
    """One batch's answer; after a 429 that asks for a short wait, one more try."""
    args = (key, ai_client.FACTS_MODEL, news.facts_messages(batch), CALL_MAX_TOKENS)
    kwargs = {"json_schema": news.FACTS_SCHEMA, "reasoning_effort": REASONING}
    try:
        return call(*args, **kwargs)
    except ai_client.AIBusy as exc:
        if exc.retry_after is None or exc.retry_after > RETRY_WAIT_MAX_S:
            raise
        sleep(exc.retry_after)
        return call(*args, **kwargs)


def add_facts(items: list[dict], index: news.NameIndex, key: str, usage: dict, now: datetime,
              call=ai_client.chat, sleep=time.sleep) -> tuple[list[dict], dict | None, dict]:
    """(items with the AI's checked facts, this run's facts summary or None when there was nothing to send,
    the AI usage). New items only, newest first, in batches, within the 24-hour budget. Without a key or
    when Groq fails, the items wait for the next run and the summary says "skipped"."""
    items = news.expire_pending(items, now)
    waiting = news.to_send(items, now)
    if not waiting:
        return items, None, usage
    tokens_24h, requests_24h, runs = news.usage_24h(usage, now)
    info = {"status": "ok", "model": ai_client.FACTS_MODEL, "sent": 0, "tokens": 0, "requests": 0,
            "budget_tokens_24h": FACTS_BUDGET_TOKENS, "budget_requests_24h": FACTS_BUDGET_REQUESTS}
    if not key:
        info["status"] = "skipped (no GROQ_API_KEY)"
    for start in range(0, len(waiting), BATCH_ITEMS):
        if not key or info["requests"] >= MAX_CALLS_PER_RUN:
            break
        if (tokens_24h + info["tokens"] + CALL_TOKENS_GUESS > FACTS_BUDGET_TOKENS
                or requests_24h + info["requests"] + 1 > FACTS_BUDGET_REQUESTS):
            info["status"] = "ok (daily budget reached; the rest waits)"
            break
        batch = waiting[start:start + BATCH_ITEMS]
        try:
            reply = _ask(key, batch, call, sleep)
        except (ai_client.AIBusy, ai_client.AIError) as exc:
            print(f"News facts: Groq failed ({type(exc).__name__}: {str(exc)[:200]}); the items wait for the next run")
            info["status"] = f"skipped (Groq: {type(exc).__name__})"
            break
        info["requests"] += 1
        info["tokens"] += reply.tokens
        info["sent"] += len(batch)
        dropped: list[str] = []
        items = news.apply_answers(items, batch, news.read_answer(reply.text, batch, index, dropped))
        for why in dropped:
            print(f"News fact dropped: {why}")
    if not info["requests"]:
        # nothing asked: a summary that stays the same from run to run, so an unchanged file isn't rewritten
        info = {"status": info["status"], "model": info["model"], "pending": len(news.to_send(items, now))}
        print(f"News facts: {json.dumps(info)}")
        return items, info, usage
    runs = runs + [[news.iso(now), info["tokens"], info["requests"]]]
    sent_ids = {it["id"] for it in waiting[:info["sent"]]}
    states = [it["state"] for it in items if it["id"] in sent_ids]
    info.update({"facts": states.count("fact"), "no_fact": states.count("no_fact"),
                 "irrelevant": states.count("irrelevant"), "pending": len(news.to_send(items, now)),
                 "tokens_24h": tokens_24h + info["tokens"], "requests_24h": requests_24h + info["requests"],
                 "at": news.iso(now)})
    print(f"News facts: {json.dumps(info)}")
    return items, info, {"runs": runs}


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
        meta_path: Path = META_PATH, call=ai_client.chat, sleep=time.sleep) -> dict:
    """One news run: collect, merge, the AI's facts, write if changed, sync pipeline_meta.json. Returns a
    summary."""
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
    collected, sources = collect(bootstrap, now, env, fetch, sleep)
    items = news.merge(old.get("items", []), collected, index, now)
    items, facts_info, usage = add_facts(items, index, env.get("GROQ_API_KEY", ""), old.get("ai_usage") or {},
                                         now, call, sleep)
    new = {**old, "sources": sources, "items": items, "ai_usage": usage,
           "facts": facts_info if facts_info is not None else old.get("facts") or {}}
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
