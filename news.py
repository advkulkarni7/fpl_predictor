"""Football news for the app (Dec 2026): the data job collects headlines from free sources each hour, the AI
turns each into a short fact about one player or club, and the app shows the facts where decisions are made.

Standard library only: the news-only path of the GitHub workflow runs it without installing anything, and
the app will import it for its display helpers. News never changes a projection or a call.

data/news.json (written only by jobs/collect_news.py, one item per line so git diffs stay small):
    {"version", "updated", "sources": {feed: "ok" | "failed" | ...}, "facts": {last AI run},
     "ai_usage": {"runs": [[time, tokens, requests], ...]}, "items": [item, ...]}
an item: {"id", "feed", "source", "headline", "link", "published" (ISO, UTC),
          "player_id", "team_id", "type", "status", "expected_return", "fact", "state"}
state: "fact" (a checked fact), "no_fact" (the AI's answer failed a check, or named no one we know),
       "irrelevant" (the AI found nothing about a player or club), "pending" (not sent to the AI yet).
Only the headline, source, time, link and our own one-line fact are kept: never article text.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

NEWS_FILE = "news.json"
KEEP_DAYS = 7               # items older than a week are dropped (the brief: the last 7 days)
MAX_ITEMS = 600             # at most 600 items in the file (the brief)
PENDING_MAX_HOURS = 48      # an item not yet sent to the AI is retried for 2 days, then kept without a fact
FPL_FEED = "fpl"            # FPL's own news: the most trusted source, worded by FPL, no AI needed

TYPES = ("injury", "suspension", "return", "rotation", "transfer", "other")
STATUSES = ("out", "doubtful", "back in training", "fit")
FPL_NO_FLAG = 100                    # FPL's chance of playing for a player with no news

# Other names the press uses for each club, by FPL's name (FPL's own names are matched too). The odds
# sources name the clubs the same ways.
CLUB_ALIASES = {
    "Man City": ("Manchester City",),
    "Man Utd": ("Manchester United", "Man United"),
    "Spurs": ("Tottenham", "Tottenham Hotspur"),
    "Nott'm Forest": ("Nottingham Forest", "Forest"),
    "Newcastle": ("Newcastle United",),
    "Brighton": ("Brighton and Hove Albion", "Brighton & Hove Albion"),
    "Leeds": ("Leeds United",),
    "Wolves": ("Wolverhampton Wanderers", "Wolverhampton"),
    "West Ham": ("West Ham United",),
    "Bournemouth": ("AFC Bournemouth",),
    "Sunderland": ("Sunderland AFC",),
    "Coventry City": ("Coventry",),
    "Hull City": ("Hull",),
    "Ipswich Town": ("Ipswich",),
    "Crystal Palace": ("Palace",),
    "Aston Villa": ("Villa",),
}

# A headline worth sending to the AI names a player and one of these (the AI budget is small: see
# jobs/collect_news.py). Whole words or phrases, matched on the normalised headline.
NEWS_WORDS = (
    "injury", "injured", "injuries", "ruled out", "out for", "sidelined", "doubt", "doubtful", "fitness",
    "fit", "available", "unavailable", "return", "returns", "back", "boost", "blow", "setback", "knock",
    "scan", "surgery", "hamstring", "groin", "calf", "thigh", "ankle", "knee", "foot", "muscle", "illness",
    "ill", "suspended", "suspension", "ban", "banned", "red card", "miss", "misses", "missing", "absent",
    "rested", "rotation", "dropped", "benched", "starts", "start", "lineup", "line up", "xi", "team news",
    "press conference", "update", "latest", "limps", "limped", "withdrawn", "concussion", "training",
    "leaves", "joins", "signs", "loan", "transfer", "sold", "exit",
)


# ── Text ─────────────────────────────────────────────────────────────────────────────────────────

def norm(text: str | None) -> str:
    """Lower case, no accents, letters and digits only, single spaces: 'Ødegaard's' -> 'odegaard s'."""
    t = unicodedata.normalize("NFKD", str(text or "")).replace("ø", "o").replace("Ø", "O")
    t = "".join(ch for ch in t if not unicodedata.combining(ch)).lower()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", t).split())


def has_phrase(text_norm: str, phrase: str) -> bool:
    """A whole word or phrase in normalised text."""
    p = norm(phrase)
    return bool(p) and f" {p} " in f" {text_norm} "


def headline_key(headline: str) -> str:
    """The headline as compared for duplicates (the same story from several outlets)."""
    return norm(headline)


def item_id(feed: str, link: str, headline: str) -> str:
    """A stable id: the link when there is one, else the feed and headline."""
    return hashlib.sha1(f"{feed}|{link or headline}".encode("utf-8")).hexdigest()[:16]


def iso(dt: datetime) -> str:
    """UTC ISO time to the second."""
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat()


def parse_time(value) -> datetime | None:
    """An RSS date ('Sun, 20 Dec 2026 15:43:07 GMT') or ISO time ('2026-12-20T19:35:24Z') as UTC; None if
    unreadable."""
    s = str(value or "").strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        try:
            dt = parsedate_to_datetime(s)
        except (TypeError, ValueError, IndexError):
            return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


# ── Feed parsers (each returns items without facts: id, feed, source, headline, link, published) ──

def _item(feed: str, source: str, headline: str, link: str, published: datetime | None, **extra) -> dict | None:
    headline = " ".join(str(headline or "").split())
    if not headline or published is None:
        return None
    return {"id": item_id(feed, link, headline), "feed": feed, "source": source, "headline": headline,
            "link": str(link or ""), "published": iso(published), **extra}


def parse_rss(xml_bytes: bytes, feed: str, source: str) -> list[dict]:
    """An RSS 2.0 feed's items. Google News titles end ' - Outlet' and carry <source>: the outlet becomes the
    source and the suffix is cut."""
    root = ET.fromstring(xml_bytes)
    out = []
    for it in root.iter("item"):
        title = it.findtext("title") or ""
        outlet = (it.findtext("source") or "").strip()
        if outlet and title.endswith(f" - {outlet}"):
            title = title[: -len(f" - {outlet}")]
        row = _item(feed, outlet or source, title, it.findtext("link") or "", parse_time(it.findtext("pubDate")))
        if row:
            out.append(row)
    return out


def parse_espn(json_bytes: bytes, feed: str = "espn", source: str = "ESPN") -> list[dict]:
    """ESPN's public Premier League news JSON (unofficial): articles with headline, published, links.web."""
    out = []
    for a in (json.loads(json_bytes) or {}).get("articles", []) or []:
        link = ((a.get("links") or {}).get("web") or {}).get("href", "")
        row = _item(feed, source, a.get("headline", ""), link, parse_time(a.get("published")))
        if row:
            out.append(row)
    return out


def parse_reddit(json_bytes: bytes, feed: str = "reddit", source: str = "r/FantasyPL") -> list[dict]:
    """Reddit's listing JSON (r/FantasyPL search): each post's title, time and permalink."""
    out = []
    for child in ((json.loads(json_bytes) or {}).get("data") or {}).get("children", []) or []:
        d = child.get("data") or {}
        created = d.get("created_utc")
        when = datetime.fromtimestamp(float(created), tz=timezone.utc) if created else None
        link = f"https://www.reddit.com{d['permalink']}" if d.get("permalink") else d.get("url", "")
        row = _item(feed, source, d.get("title", ""), link, when)
        if row:
            out.append(row)
    return out


def fpl_status(element: dict) -> tuple[str, str | None]:
    """(type, status) from FPL's own flag: suspended, injured, doubtful, left the club, unavailable."""
    st, chance = element.get("status"), element.get("chance_of_playing_next_round")
    kind = {"s": "suspension", "i": "injury", "d": "injury", "u": "transfer"}.get(st, "other")
    if st in ("s", "i", "u", "n") or chance == 0:
        return kind, "out"
    if st == "d" or (chance is not None and chance < FPL_NO_FLAG):
        return kind, "doubtful"
    return kind, "fit"


def fpl_items(bootstrap: dict, now: datetime) -> list[dict]:
    """FPL's own news from bootstrap-static: one item per player whose news FPL set in the last KEEP_DAYS,
    already a fact (FPL's words), with FPL's flag as the status."""
    out = []
    since = now - timedelta(days=KEEP_DAYS)
    for e in bootstrap.get("elements", []) or []:
        added = parse_time(e.get("news_added"))
        text = " ".join(str(e.get("news") or "").split())
        if not text or added is None or added < since:
            continue
        kind, status = fpl_status(e)
        name = e.get("web_name") or str(e.get("id"))
        row = _item(FPL_FEED, "FPL", f"{name}: {text}", "", added,
                    player_id=int(e["id"]), team_id=int(e.get("team") or 0) or None, type=kind, status=status,
                    expected_return=None, fact=f"{name}: {text}", state="fact")
        row["id"] = item_id(FPL_FEED, f"{e['id']}|{e.get('news_added')}", text)
        out.append(row)
    return out


# ── Players and clubs ───────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Player:
    id: int
    team: int
    first: str            # normalised first name
    keys: frozenset       # normalised names that mean only this player: web name, full name, surname...


@dataclass(frozen=True)
class NameIndex:
    players: tuple
    clubs: dict           # team id -> normalised names (FPL's name and the aliases)
    words: frozenset      # every normalised name a headline can mention a player by (for the relevance check)


def name_index(bootstrap: dict) -> NameIndex:
    """Players' and clubs' names from bootstrap-static, normalised for matching headlines."""
    players = []
    for e in bootstrap.get("elements", []) or []:
        second = norm(e.get("second_name"))
        first = norm(e.get("first_name"))
        keys = {norm(e.get("web_name")), f"{first} {second}".strip(), second,
                second.split()[-1] if second else "", norm(e.get("known_name")),
                f"{first} {second.split()[-1]}" if first and second else ""}
        keys = {k for k in keys if len(k) >= 3}
        players.append(Player(int(e["id"]), int(e.get("team") or 0), first, frozenset(keys)))
    clubs = {}
    for t in bootstrap.get("teams", []) or []:
        names = {norm(t.get("name"))} | {norm(a) for a in CLUB_ALIASES.get(t.get("name"), ())}
        clubs[int(t["id"])] = frozenset(n for n in names if n)
    words = frozenset(k for p in players for k in p.keys)
    return NameIndex(tuple(players), clubs, words)


def clubs_named(text: str, index: NameIndex) -> list[int]:
    """The clubs a text names (by FPL's name or an alias), in team-id order."""
    t = norm(text)
    return [tid for tid, names in sorted(index.clubs.items()) if any(has_phrase(t, n) for n in names)]


def club_of(name: str | None, index: NameIndex) -> int | None:
    """The club a name means ('Man United' -> Man Utd's id), or None."""
    n = norm(name)
    return next((tid for tid, names in sorted(index.clubs.items()) if n in names), None) if n else None


def match_player(name: str | None, club_id: int | None, index: NameIndex) -> tuple[int | None, int | None]:
    """(player id, club id) for a name as a headline writes it. Within the club when it's known; across the
    league when the club has no one by that name. A name more than one player answers to (two players
    called Gabriel) gives the club only, never a guess."""
    n = norm(name)
    if not n:
        return None, club_id
    cands = _named(n, index)
    if not cands and " " in n:                  # 'Andy Robertson' for FPL's 'Andrew Robertson': the surname
        cands = _named(n.split()[-1], index)
    if club_id:
        mine = [p for p in cands if p.team == club_id]
        if len(mine) == 1:
            return mine[0].id, club_id
        if len(mine) > 1:
            return None, club_id
    if len(cands) == 1:
        return cands[0].id, cands[0].team
    # nobody by that name at the club the headline names (an opponent's story) and several elsewhere
    return None, (club_id if not cands else None)


def _named(n: str, index: NameIndex) -> list:
    """Players a normalised name can mean: any of his names, or his first name alone."""
    return [p for p in index.players if n in p.keys or (" " not in n and n == p.first)]


def mentions_player(headline: str, index: NameIndex) -> bool:
    """The headline names someone a player can be called (web name, surname, full name)."""
    t = f" {norm(headline)} "
    return any(f" {w} " in t for w in index.words)


def worth_sending(headline: str, index: NameIndex) -> bool:
    """A headline the AI should read: it names a player and says something about availability or team news."""
    t = norm(headline)
    return mentions_player(headline, index) and any(has_phrase(t, w) for w in NEWS_WORDS)


# ── The file ─────────────────────────────────────────────────────────────────────────────────────

def empty() -> dict:
    """A news file with nothing in it."""
    return {"version": 1, "updated": None, "sources": {}, "facts": {}, "ai_usage": {}, "items": []}


def load(path: Path | str) -> dict:
    """data/news.json, or an empty file's contents when it's missing or unreadable (the app shows nothing)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return empty()
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        return empty()
    return {**empty(), **data}


def dumps(data: dict) -> str:
    """The file's text: the header keys, then one item per line (small git diffs)."""
    head = {k: v for k, v in data.items() if k != "items"}
    lines = [json.dumps(it, ensure_ascii=False, sort_keys=True) for it in data.get("items", [])]
    body = ",\n".join(lines)
    return json.dumps(head, ensure_ascii=False, sort_keys=True)[:-1] + ',\n"items": [\n' + body + "\n]}\n"


def prune(items: list[dict], now: datetime) -> list[dict]:
    """Newest first, the last KEEP_DAYS only, at most MAX_ITEMS (items without a fact go first)."""
    since = now - timedelta(days=KEEP_DAYS)
    keep = [it for it in items if (parse_time(it.get("published")) or since) > since]
    keep.sort(key=lambda it: it["published"], reverse=True)
    if len(keep) > MAX_ITEMS:
        facts = [it for it in keep if it.get("state") == "fact"]
        rest = [it for it in keep if it.get("state") != "fact"]
        keep = sorted((facts + rest)[:MAX_ITEMS], key=lambda it: it["published"], reverse=True)
    return keep


def merge(old: list[dict], new: list[dict], index: NameIndex, now: datetime) -> list[dict]:
    """The stored items plus the new ones worth a fact: not seen before (by id, or the same headline from
    another outlet), naming a player and saying something about availability or team news; they wait for
    the AI as "pending". Other headlines aren't kept. FPL's own items are kept as they are."""
    items = {it["id"]: it for it in old}
    seen = {headline_key(it["headline"]) for it in old if it.get("feed") != FPL_FEED}
    for it in sorted(new, key=lambda x: x["published"], reverse=True):
        if it["id"] in items:
            continue
        if it["feed"] == FPL_FEED:
            items[it["id"]] = it
            continue
        key = headline_key(it["headline"])
        if key in seen or not worth_sending(it["headline"], index):
            continue
        seen.add(key)
        items[it["id"]] = {**it, "player_id": None, "team_id": None, "type": None, "status": None,
                           "expected_return": None, "fact": None, "state": "pending"}
    return prune(list(items.values()), now)


def to_send(items: list[dict], now: datetime) -> list[dict]:
    """Items waiting for the AI, newest first; older than PENDING_MAX_HOURS ones are left without a fact."""
    since = now - timedelta(hours=PENDING_MAX_HOURS)
    return sorted((it for it in items if it.get("state") == "pending"
                   and (parse_time(it.get("published")) or since) > since),
                  key=lambda it: it["published"], reverse=True)


def same_items(a: list[dict], b: list[dict]) -> bool:
    """Two item lists hold the same items (the file is rewritten only when they don't)."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
