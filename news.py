"""Football news for the app (Dec 2026): the data job collects headlines from free sources each hour, the AI
turns each into a short fact about one player or club, and the app shows the facts where decisions are made.

Standard library only: the news-only path of the GitHub workflow runs it without installing anything, and
the app imports it for the display helpers at the bottom. News never changes a projection or a call.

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

from fpl_season import counted_fixture_ids

NEWS_FILE = "news.json"
RUN_META_KEY = "news_run"   # pipeline_meta.json's note of the last news run: {"status": "ok"} or a crash's time and error
KEEP_DAYS = 7               # items older than a week are dropped (the brief: the last 7 days)
MAX_ITEMS = 600             # at most 600 items in the file (the brief)
PENDING_MAX_HOURS = 48      # an item not yet sent to the AI is retried for 2 days, then kept without a fact
RECENT_HOURS = 48           # Home's lines (Worth a look, the captain card) show news from the last 48 hours
PANEL_FACTS = 3             # a player's details show his latest 3 facts
FACT_MAX_CHARS = 120        # a fact is one short line (the prompt asks for under 90)
FPL_FEED = "fpl"            # FPL's own news: the most trusted source, worded by FPL, no AI needed
# The sources trusted on their own: FPL and the outlets' own feeds (jobs/collect_news.FEEDS). An item from
# any other feed (Reddit) shows only in the News view, unless one of these says the same.
DIRECT_FEEDS = (FPL_FEED, "bbc", "sky", "guardian", "espn")
# The feeds whose time is the item's own: the publisher's (BBC, Sky, Guardian, ESPN), the post's (Reddit) or FPL's
# news_added. Google News (no longer collected) gave the time Google listed the article, which can be weeks after it
# was written (21 Dec: an AFP report from 21 Nov showed as "27h ago"), and its links don't lead back to the article to
# check: no date to trust, so its items still in a file are left out (dated).
DATED_FEEDS = (FPL_FEED, "bbc", "sky", "guardian", "espn", "reddit")
OUTDATED_TYPES = ("injury",)        # with WORRYING: the items a match played since makes outdated (outdated)

TYPES = ("injury", "suspension", "return", "rotation", "transfer", "other")
STATUSES = ("out", "doubtful", "back in training", "fit")
WORRYING = ("out", "doubtful")       # a status FPL should be flagging
FPL_NO_FLAG = 100                   # FPL's chance of playing for a player with no news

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

MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
          "january", "february", "march", "april", "june", "july", "august", "september", "october",
          "november", "december")
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
# capitalised words a fact may use without the headline having them (not names of anyone)
PLAIN_CAPS = {"fpl", "gw", "premier", "league", "i"}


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


def says(text_norm: str, phrase: str) -> bool:
    """The phrase is in normalised text and not negated: 'concern' in 'not a big concern' or 'no injury
    concern', 'out' in 'not ruled out' don't count (NEGATIONS, NEGATION_FILLERS)."""
    words, p = text_norm.split(), norm(phrase).split()
    for k in range(len(words) - len(p) + 1) if p else ():
        if words[k:k + len(p)] != p:
            continue
        j = k - 1
        while j >= 0 and k - 1 - j < NEGATION_GAP and words[j] in NEGATION_FILLERS:
            j -= 1
        if not (j >= 0 and words[j] in NEGATIONS):
            return True
    return False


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
    """An RSS 2.0 feed's items."""
    root = ET.fromstring(xml_bytes)
    out = []
    for it in root.iter("item"):
        row = _item(feed, source, it.findtext("title") or "", it.findtext("link") or "",
                    parse_time(it.findtext("pubDate")))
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


# ── Asking the AI ────────────────────────────────────────────────────────────────────────────────

FACTS_PROMPT = """You turn football news headlines into facts for Fantasy Premier League managers.
For each numbered headline return one entry, using only what that headline says:
- i: the headline's number.
- about: "player" when it is about a named Premier League player's fitness, availability, suspension, return or place in the team; "club" for a club's team news without one clear player; "none" for anything else (results, opinion, other leagues, rumours).
- player: the player's name exactly as the headline writes it, else null.
- club: the Premier League club exactly as the headline writes it, else null.
- type: injury, suspension, return, rotation, transfer or other.
- status: only what the headline says about the next game: out (will miss it), doubtful (may miss it), back in training, or fit (available); else null. A player named to start or dropped is type rotation with status null.
- expected_return: when he is due back, copied word for word from the headline (e.g. "three weeks", "27 Dec"); null if the headline gives none. Never work out a date.
- fact: one plain line under 90 characters that starts with the player's or club's name as the headline writes it, e.g. "Saka: hamstring injury, out for three weeks". Name nobody the headline doesn't name and add no number or date it doesn't give. Use the words out, fit, doubtful or back in training only if the headline uses them. null when about is "none"."""

FACTS_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["items"],
    "properties": {"items": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["i", "about", "player", "club", "type", "status", "expected_return", "fact"],
        "properties": {
            "i": {"type": "integer"},
            "about": {"type": "string", "enum": ["player", "club", "none"]},
            "player": {"type": ["string", "null"]},
            "club": {"type": ["string", "null"]},
            "type": {"type": "string", "enum": list(TYPES)},
            "status": {"type": ["string", "null"], "enum": [*STATUSES, None]},
            "expected_return": {"type": ["string", "null"]},
            "fact": {"type": ["string", "null"]},
        }}}},
}


def facts_messages(batch: list[dict]) -> list[dict]:
    """The chat messages for one batch: the rules, then the headlines numbered from 1 (nothing else is sent)."""
    lines = "\n".join(f"{k}. {it['headline']}" for k, it in enumerate(batch, 1))
    return [{"role": "system", "content": FACTS_PROMPT}, {"role": "user", "content": lines}]


def usage_24h(usage: dict, now: datetime) -> tuple[int, int, list]:
    """(tokens, requests, runs) the data job used in the 24 hours to now, from the file's ai_usage
    {"runs": [[time, tokens, requests], ...]}; older runs are dropped."""
    since = now - timedelta(hours=24)
    runs = [r for r in (usage or {}).get("runs", []) or []
            if isinstance(r, list) and len(r) == 3 and (parse_time(r[0]) or since) > since]
    return sum(int(r[1]) for r in runs), sum(int(r[2]) for r in runs), runs


def apply_answers(items: list[dict], batch: list[dict], answers: list[dict]) -> list[dict]:
    """The items with each batch item's checked fields set."""
    by_id = {it["id"]: ans for it, ans in zip(batch, answers)}
    return [{**it, **by_id[it["id"]]} if it["id"] in by_id else it for it in items]


def expire_pending(items: list[dict], now: datetime) -> list[dict]:
    """Items that waited longer than PENDING_MAX_HOURS for the AI are kept without a fact."""
    since = now - timedelta(hours=PENDING_MAX_HOURS)
    return [{**it, "state": "no_fact"} if it.get("state") == "pending"
            and (parse_time(it.get("published")) or since) <= since else it for it in items]


# ── Checking the AI's answer ─────────────────────────────────────────────────────────────────────

def _caps_tokens(text: str) -> list[str]:
    """Capitalised words in a fact, except a sentence's first word ('Out for...', 'Saka: Hamstring...')."""
    out = []
    for m in re.finditer(r"[A-Za-zÀ-ÿ][\w'’.-]*", text):
        word = m.group(0)
        before = text[: m.start()].rstrip()
        sentence_start = not before or before[-1] in ":.;!?-–—"
        if word[0].isupper() and not sentence_start:
            out.append(word)
    return out


def _dates_and_numbers(text: str) -> list[str]:
    """The digits, months and weekdays a text uses (a date must come from the headline)."""
    words = norm(text).split()
    return [w for w in words if any(ch.isdigit() for ch in w) or w in MONTHS or w in WEEKDAYS]


# words that say when (an expected return without one, 'when he is expected to return', isn't kept)
TIME_WORDS = {"day", "days", "week", "weeks", "month", "months", "season", "fortnight", "christmas", "boxing",
              "new", "year", "january", "weekend", "midweek", "next", "one", "two", "three", "four", "five",
              "six", "seven", "eight", "ten", "few", "couple"}
NO_FACT = {"player_id": None, "team_id": None, "type": None, "status": None, "expected_return": None,
           "fact": None, "state": "no_fact"}
# A status is kept only when the headline says it in one of these words ("worrying injury" says neither
# out nor doubtful); else it's cleared and the fact kept. "out" and "doubtful" raise the app's
# "News may not be in FPL's flag yet", so they must come from the headline.
STATUS_WORDS = {
    "out": ("out", "ruled out", "miss", "misses", "missing", "sidelined", "banned", "suspended", "absent",
            "unavailable", "surgery", "will not play", "won t play", "set to miss"),
    "doubtful": ("doubt", "doubts", "doubtful", "fear", "fears", "concern", "worry", "late test", "fitness test",
                 "race against time", "touch and go", "assessed", "struggling", "struggle"),
    "back in training": ("training",),
    "fit": ("fit", "available", "return", "returns", "returned", "back", "boost", "recovered", "cleared",
            "starts", "start", "fully fit"),
}
# A fact may use these words only when its headline does ('Raya: injury, out' from 'Arsenal ... lose Raya to
# injury', 'Shaw: fit' from 'Shaw and Maguire fitness update'): else it's dropped, even with the status cleared.
FACT_STATUS_WORDS = ("out", "fit", "doubtful", "back in training")
# A status word after one of these says the opposite ('not a big concern', 'no injury fears', 'not ruled out',
# "isn't fit": n't is "t" once normalised) ...
NEGATIONS = {"not", "no", "never", "t"}
# ... with at most NEGATION_GAP of these words between them.
NEGATION_FILLERS = {"a", "an", "the", "any", "big", "major", "serious", "real", "huge", "great", "significant",
                    "immediate", "fresh", "new", "further", "long", "term", "injury", "fitness", "cause", "for",
                    "much", "too", "of", "be", "been", "being", "ruled", "considered", "seen", "as"}
NEGATION_GAP = 3
# Besides a status, a suspension the headline names shows where decisions are made (backs_status)
SUSPENSION_WORDS = ("suspended", "suspension", "ban", "banned", "red card", "sent off")


def check_answer(entry: dict, item: dict, index: NameIndex) -> dict:
    """The fields an item gets from one AI entry, after the checks: the player must be named in the
    headline, the fact may name no one the headline doesn't and use no date, number or status word
    (FACT_STATUS_WORDS) it doesn't, the expected return must be the headline's own words. A failed check keeps
    the headline without a fact."""
    return _check(entry, item, index)[0]


def _check(entry: dict, item: dict, index: NameIndex) -> tuple[dict, str]:
    """check_answer's fields and, for a dropped fact, why (for the data job's log)."""
    if not isinstance(entry, dict):
        return NO_FACT, "no entry for it"
    if entry.get("about") == "none":
        return {**NO_FACT, "state": "irrelevant"}, ""
    head = norm(item.get("headline"))
    kind, status = entry.get("type"), entry.get("status")
    fact = " ".join(str(entry.get("fact") or "").split())
    ret = entry.get("expected_return")
    ret = " ".join(str(ret).split()) if ret not in (None, "") else None
    if kind not in TYPES or (status is not None and status not in STATUSES):
        return NO_FACT, f"type {kind!r} or status {status!r} not allowed"
    if not fact or len(fact) > FACT_MAX_CHARS:
        return NO_FACT, "no fact, or too long"
    player = entry.get("player") or None
    if player and not has_phrase(head, player):
        return NO_FACT, f"player {player!r} not in the headline"
    if player and not has_phrase(norm(fact.split(":")[0]), player.split()[-1]):
        return NO_FACT, f"fact isn't about {player!r}"    # 'Burn: updates on Botman & Dedic' as Dedic's
    if status and not any(says(head, w) for w in STATUS_WORDS[status]):
        status = None                                    # the headline doesn't say it, or says the opposite
    for w in FACT_STATUS_WORDS:
        if says(norm(fact), w) and not says(head, w):
            return NO_FACT, f"fact says {w!r}, the headline doesn't"
    club = entry.get("club") or None
    # the club field is only used to match the player, and only when the headline names it
    club_id = club_of(club, index) if club and has_phrase(head, club) else None
    for word in _caps_tokens(fact):                       # every name in the fact is in the headline
        if norm(word) not in PLAIN_CAPS and not has_phrase(head, word):
            return NO_FACT, f"fact names {word!r}"
    for named in clubs_named(fact, index):                # a club named in lower case too ('man city')
        if not any(has_phrase(head, n) for n in index.clubs[named]):
            return NO_FACT, "fact names a club not in the headline"
    for w in _dates_and_numbers(fact):
        if not has_phrase(head, w):
            return NO_FACT, f"fact gives {w!r}"
    if ret and any(not has_phrase(head, w) for w in norm(ret).split()):
        return NO_FACT, f"expected return {ret!r} not in the headline"
    if ret and not (_dates_and_numbers(ret) or TIME_WORDS & set(norm(ret).split())):
        ret = None                                       # words from the headline, but no time in them
    if club_id is None:
        named = clubs_named(item.get("headline", ""), index)
        club_id = named[0] if len(named) == 1 else None
    pid, tid = match_player(player, club_id, index) if player else (None, club_id)
    if pid is None and tid is None:
        return NO_FACT, f"no player or club matched for {player!r}"
    return {"player_id": pid, "team_id": tid, "type": kind, "status": status, "expected_return": ret,
            "fact": fact, "state": "fact"}, ""


def read_answer(text: str, batch: list[dict], index: NameIndex, reasons: list | None = None) -> list[dict]:
    """The checked fields for each item of a batch from the AI's JSON ({"items": [{"i": 1, ...}]}, numbered
    from 1). Bad JSON, or an item the answer leaves out, keeps its headline without a fact. Why each fact
    was dropped is added to `reasons` when given."""
    try:
        data = json.loads(text)
        entries = {int(e["i"]): e for e in data["items"] if isinstance(e, dict) and "i" in e}
    except (ValueError, TypeError, KeyError, AttributeError):
        entries = {}
    out = []
    for k, item in enumerate(batch, 1):
        fields, why = _check(entries.get(k), item, index)
        out.append(fields)
        if why and reasons is not None:
            reasons.append(f"{item['headline'][:80]!r}: {why}")
    return out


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


def dated(item: dict) -> bool:
    """The item's time is its own (DATED_FEEDS: the article's, the post's or FPL's), so its age can be trusted."""
    return item.get("feed") in DATED_FEEDS and parse_time(item.get("published")) is not None


def prune(items: list[dict], now: datetime) -> list[dict]:
    """Newest first, dated items (dated) from the last KEEP_DAYS only, at most MAX_ITEMS (items without a fact go
    first)."""
    since = now - timedelta(days=KEEP_DAYS)
    keep = [it for it in items if dated(it) and parse_time(it["published"]) > since]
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
    """Items waiting for the AI: the direct sources' first (only they can show outside the News view on their
    own), each newest first; older than PENDING_MAX_HOURS ones are left without a fact."""
    since = now - timedelta(hours=PENDING_MAX_HOURS)
    return sorted((it for it in items if it.get("state") == "pending"
                   and (parse_time(it.get("published")) or since) > since),
                  key=lambda it: (it.get("feed") in DIRECT_FEEDS, it["published"]), reverse=True)


def same_items(a: list[dict], b: list[dict]) -> bool:
    """Two item lists hold the same items (the file is rewritten only when they don't)."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


# ── What the app shows ──────────────────────────────────────────────────────────────────────────

def ago_text(published: str | None, now: datetime) -> str:
    """How long ago: 'just now', '45m ago', '2h ago', '3d ago'."""
    when = parse_time(published)
    if when is None:
        return ""
    mins = max(0, int((now - when).total_seconds() // 60))
    if mins < 5:
        return "just now"
    if mins < 60:
        return f"{mins}m ago"
    return f"{mins // 60}h ago" if mins < 48 * 60 else f"{mins // (24 * 60)}d ago"


def status_line(data: dict, run: dict | None, now: datetime) -> str:
    """The News view's first line: when the news last changed ('News updated 2h ago, checked every hour'), or, when
    the last news run crashed (pipeline_meta.json's RUN_META_KEY), that these are the facts from before it."""
    updated = ago_text(data.get("updated"), now)
    if (run or {}).get("status") == "failed":
        failed = ago_text(run.get("at"), now)
        return (f"The news couldn't be updated{' ' + failed if failed else ''}: these are the facts from "
                f"{updated or 'the last update'}.")
    return f"News updated {updated}, checked every hour." if updated else ""


def fpl_flags(chance) -> bool:
    """FPL flags the player: a chance of playing under 100%."""
    try:
        return float(chance) < FPL_NO_FLAG
    except (TypeError, ValueError):
        return False


def disagrees(item: dict, fpl_chance) -> bool:
    """The news says out or doubtful, but FPL shows no flag for him."""
    return item.get("status") in WORRYING and not fpl_flags(fpl_chance)


def appearances(fixtures) -> dict[int, list[datetime]]:
    """{player id: kick-off times of the matches he played}, from FPL's fixtures (records or a DataFrame): the
    played ones (fpl_season.counted_fixture_ids) whose stats name him (every list: bps, saves, defensive
    contribution...; on 21 Dec they named 4,895 of 4,906 appearances and nobody who didn't play)."""
    rows = fixtures.to_dict("records") if hasattr(fixtures, "to_dict") else (fixtures or [])
    counted = counted_fixture_ids(rows)
    out: dict[int, set] = {}
    for f in rows:
        ko = parse_time(f.get("kickoff_time"))
        if ko is None or int(f.get("id", -1)) not in counted:
            continue
        for stat in f.get("stats") or []:
            for side in ("h", "a"):
                for r in stat.get(side) or []:
                    out.setdefault(int(r["element"]), set()).add(ko)
    return {pid: sorted(kos) for pid, kos in out.items()}


def outdated(item: dict, played: dict, fpl_chance) -> bool:
    """An out, injury or doubtful item the player has played past: a match he played kicked off after the item's
    own time, and FPL shows no flag on him now. (An injury in his latest match is reported after its kick-off, so
    it stays until FPL flags him or he plays again.)"""
    if item.get("status") not in WORRYING and item.get("type") not in OUTDATED_TYPES:
        return False
    when, pid = parse_time(item.get("published")), item.get("player_id")
    if when is None or pid is None or fpl_flags(fpl_chance):
        return False
    return any(ko > when for ko in played.get(int(pid), ()))


def current(data: dict, now: datetime, fixtures, elements: list[dict]) -> dict:
    """The news file as the pages show it: dated items (dated) from the last KEEP_DAYS, less the out, injury and
    doubtful items the players have played past (outdated). The app applies it when it loads the file, so items
    already in it go at once, not when they expire."""
    played = appearances(fixtures)
    chance = {int(e["id"]): e.get("chance_of_playing_next_round") for e in elements or []}
    since = now - timedelta(days=KEEP_DAYS)
    keep = [it for it in data.get("items", []) or []
            if dated(it) and parse_time(it["published"]) > since
            and not (it.get("player_id") is not None
                     and outdated(it, played, chance.get(int(it["player_id"]))))]
    return {**data, "items": keep}


def _says(item: dict) -> tuple:
    """What a fact says, to compare sources: (the player, or the club for club news; type; status)."""
    pid = item.get("player_id")
    who = ("player", int(pid)) if pid is not None else ("club", item.get("team_id"))
    return who, item.get("type"), item.get("status")


def direct_claims(data: dict) -> set:
    """What FPL and the direct sources (DIRECT_FEEDS) say, over every fact in the file."""
    return {_says(it) for it in data.get("items", []) or []
            if it.get("state") == "fact" and it.get("feed") in DIRECT_FEEDS}


def confirmed(item: dict, claims: set) -> bool:
    """FPL or a direct source said it, or says the same (the same player or club, type and status)."""
    return item.get("feed") in DIRECT_FEEDS or _says(item) in claims


def backs_status(item: dict) -> bool:
    """The fact's headline backs its status (out, doubtful, back in training or fit, in STATUS_WORDS, not
    negated: checked again here, so older facts follow today's rules) or names a suspension. 'Gakpo: comes
    back' and 'Rashford: starts' don't."""
    head = norm(item.get("headline"))
    if any(says(head, w) for w in STATUS_WORDS.get(item.get("status"), ())):
        return True
    return item.get("type") == "suspension" and any(says(head, w) for w in SUSPENSION_WORDS)


def facts(data: dict, now: datetime, hours: float = KEEP_DAYS * 24, with_fpl: bool = False,
          decisions: bool = False) -> list[dict]:
    """Checked facts from the last `hours`, newest first (FPL's own items only when asked for). With
    decisions, only what may show where decisions are made (Home, a player's details, the captain card, the AI
    Analyst): FPL or a direct source backs it (confirmed) and its headline backs a status (backs_status);
    everything else shows in the News view only."""
    since = now - timedelta(hours=hours)
    claims = direct_claims(data) if decisions else None
    return sorted((it for it in data.get("items", []) or []
                   if it.get("state") == "fact" and (with_fpl or it.get("feed") != FPL_FEED)
                   and dated(it) and parse_time(it["published"]) > since
                   and (claims is None or (confirmed(it, claims) and backs_status(it)))),
                  key=lambda it: str(it.get("published")), reverse=True)


def news_row(item: dict, now: datetime, fpl_chance=None, backed: bool = True) -> dict:
    """One fact as a line: {fact, source, ago, flag}; flag is the line for news FPL hasn't caught up with,
    only for a fact FPL or a direct source backs (backed)."""
    flag = (f"News may not be in FPL's flag yet ({item.get('source', '')})"
            if backed and disagrees(item, fpl_chance) else "")
    return {"player_id": item.get("player_id"), "fact": item.get("fact") or "", "source": item.get("source") or "",
            "ago": ago_text(item.get("published"), now), "flag": flag}


def player_news(data: dict, player_id: int, now: datetime, fpl_chance=None, limit: int = PANEL_FACTS) -> list[dict]:
    """A player's latest facts for decisions (last KEEP_DAYS, FPL's own news aside: the panel shows it already)."""
    rows = [it for it in facts(data, now, decisions=True) if it.get("player_id") == int(player_id)]
    return [news_row(it, now, fpl_chance) for it in rows[:limit]]


def unconfirmed_only(data: dict, player_id: int, now: datetime) -> bool:
    """The player has facts in the News view (last KEEP_DAYS) but none for decisions (facts(decisions=True)):
    only unconfirmed reports, which the AI Analyst points to without repeating."""
    pid = int(player_id)
    return (any(it.get("player_id") == pid for it in facts(data, now))
            and not any(it.get("player_id") == pid for it in facts(data, now, decisions=True)))


def ahead_of_fpl(data: dict, squad_ids, elements: list[dict], now: datetime) -> list[dict]:
    """For Worth a look: each squad player's latest fact for decisions (facts) from the last RECENT_HOURS that
    is newer than FPL's last update for him (bootstrap's news_added), most recent first."""
    by_id = {int(e["id"]): e for e in elements or []}
    mine = {int(x) for x in squad_ids}
    out, done = [], set()
    for it in facts(data, now, RECENT_HOURS, decisions=True):
        pid = it.get("player_id")
        if pid is None or pid in done or int(pid) not in mine:
            continue
        e = by_id.get(int(pid), {})
        fpl_time = parse_time(e.get("news_added"))
        if fpl_time is not None and parse_time(it["published"]) <= fpl_time:
            continue
        done.add(pid)
        out.append(news_row(it, now, e.get("chance_of_playing_next_round")))
    return out


def view_rows(data: dict, now: datetime, elements: list[dict], teams: list[dict], squad_ids=None,
              club_id: int | None = None) -> list[dict]:
    """The News view's rows, newest first: every fact from the last KEEP_DAYS (FPL's own news aside: it shows
    with each player already), only the squad's players when squad_ids is given, one club's when club_id is.
    Each row: player (or the club, for club news), club, fact, FPL's flag now, source, how long ago, link and
    the line for news FPL's flag doesn't show yet (only for a fact FPL or a direct source backs: the view is
    the one place an unconfirmed (Reddit) fact shows on its own)."""
    by_id = {int(e["id"]): e for e in elements or []}
    club_name = {int(t["id"]): t.get("name", "") for t in teams or []}
    mine = {int(x) for x in squad_ids} if squad_ids is not None else None
    claims = direct_claims(data)
    rows = []
    for it in facts(data, now):
        pid, tid = it.get("player_id"), it.get("team_id")
        if mine is not None and (pid is None or int(pid) not in mine):
            continue
        if club_id is not None and tid != int(club_id):
            continue
        e = by_id.get(int(pid)) if pid is not None else None
        chance = e.get("chance_of_playing_next_round") if e else None
        row = news_row(it, now, chance, confirmed(it, claims))
        row.update({"player": e.get("web_name", "") if e else club_name.get(tid, ""),
                    "club": club_name.get(tid, "") if e else "Club news", "link": it.get("link") or "",
                    "fpl": (f"{round(float(chance)):.0f}% chance" if fpl_flags(chance) else "No flag") if e else "\u2014"})
        rows.append(row)
    return rows


def captain_news(data: dict, captain_id, vice_id, elements: list[dict], now: datetime) -> str:
    """One line for the captain card: the latest fact for decisions (facts) on the captain or vice-captain from
    the last RECENT_HOURS ('Saka: hamstring, out 2-3 weeks · BBC · 2h ago'), or ''."""
    ids = {int(x) for x in (captain_id, vice_id) if x is not None}
    chance = {int(e["id"]): e.get("chance_of_playing_next_round") for e in elements or []}
    for it in facts(data, now, RECENT_HOURS, decisions=True):
        if it.get("player_id") in ids:
            row = news_row(it, now, chance.get(int(it["player_id"])))
            return " \u00b7 ".join(x for x in (row["fact"], row["source"], row["ago"]) if x) + (
                f". {row['flag']}" if row["flag"] else "")
    return ""
