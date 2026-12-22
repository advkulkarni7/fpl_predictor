"""Player photos and club logos from FPL's own image server (overnight 21 Dec, step 2b).

The data job checks which images load and saves the answer in data/photos.json; pages show a player's photo only
when it loaded there (else his club's shirt) and a club's logo only when it loaded, so nothing ever shows as a
broken image. Every player is checked once a day; runs in between check only players not seen yet.
"""
from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import requests

log = logging.getLogger(__name__)

PHOTO_URL = "https://resources.premierleague.com/premierleague25/photos/players/110x140/{code}.png"   # FPL's photos
BADGE_URL = "https://resources.premierleague.com/premierleague/badges/70/t{code}.png"   # the clubs' logos, 70 px
CHECK_TIMEOUT_S = 6.0      # one image's check; an image that takes longer counts as not loading
CHECK_THREADS = 8          # checks at once: ~800 players in well under a minute, without hammering the server
FULL_CHECK_HOURS = 24      # every player's photo once a day; runs in between check only players not checked yet
USER_AGENT = "fpl-analytics-data-job"   # a plain client name (no personal details)


def photo_url(code) -> str:
    """FPL's photo of a player, by his bootstrap 'code' (the same every season)."""
    return PHOTO_URL.format(code=int(code))


def badge_url(code) -> str:
    """FPL's logo of a club, by its bootstrap 'code'."""
    return BADGE_URL.format(code=int(code))


def load_status(path: Path) -> tuple[frozenset, frozenset]:
    """(player codes whose photo loads, club codes whose logo loads) from data/photos.json; both empty when the file
    is missing or unreadable, so pages fall back to shirts and plain club names."""
    try:
        saved = json.loads(Path(path).read_text(encoding="utf-8"))
        return frozenset(int(c) for c in saved.get("photos_ok", [])), frozenset(int(c) for c in saved.get("badges_ok", []))
    except FileNotFoundError:
        return frozenset(), frozenset()
    except (OSError, ValueError, TypeError) as exc:
        log.warning("photos.json unreadable (%s): shirts and plain club names", exc)
        return frozenset(), frozenset()


def codes_to_check(player_codes: list[int], saved: dict | None, now: datetime) -> tuple[list[int], bool]:
    """(player codes to check on this run, whether it's the day's full check): every player once a day (no check
    yet, or the last full one FULL_CHECK_HOURS ago), else only the players neither list has."""
    codes = sorted({int(c) for c in player_codes})
    last = (saved or {}).get("full_check")
    try:
        full = last is None or (now - datetime.fromisoformat(last)).total_seconds() >= FULL_CHECK_HOURS * 3600
    except (TypeError, ValueError):
        full = True
    if full:
        return codes, True
    known = set((saved or {}).get("photos_ok", [])) | set((saved or {}).get("photos_missing", []))
    return [c for c in codes if c not in known], False


def merge_status(saved: dict | None, checked: dict[int, bool], full: bool, badges: dict[int, bool] | None,
                 now: datetime) -> dict:
    """The new data/photos.json: a full check replaces the lists, a partial one adds the players it checked;
    the logos are replaced when they were checked (on the full check)."""
    saved = saved or {}
    ok = set() if full else set(saved.get("photos_ok", []))
    missing = set() if full else set(saved.get("photos_missing", []))
    for code, loads in checked.items():
        (ok if loads else missing).add(int(code))
        (missing if loads else ok).discard(int(code))
    out = {"full_check": now.isoformat() if full else saved.get("full_check"), "checked": now.isoformat(),
           "photos_ok": sorted(ok), "photos_missing": sorted(missing),
           "badges_ok": sorted(int(c) for c, v in badges.items() if v) if badges is not None
           else sorted(saved.get("badges_ok", []))}
    return out


def _loads(url: str, session: requests.Session) -> bool:
    """Whether the image answers 200 with an image type (it's only fetched until its headers arrive)."""
    try:
        with session.get(url, timeout=CHECK_TIMEOUT_S, stream=True) as r:
            return r.status_code == 200 and r.headers.get("content-type", "").startswith("image/")
    except requests.RequestException as exc:
        log.info("Image check failed for %s: %s", url, exc)
        return False


def check_urls(urls: dict[int, str]) -> dict[int, bool]:
    """{code: whether its image loads}, CHECK_THREADS at a time."""
    if not urls:
        return {}
    with requests.Session() as session:
        session.headers["User-Agent"] = USER_AGENT
        with ThreadPoolExecutor(CHECK_THREADS) as pool:
            results = pool.map(lambda kv: (kv[0], _loads(kv[1], session)), urls.items())
            return dict(results)


def refresh(bootstrap: dict, path: Path, now: datetime) -> dict:
    """The data job's step: check the photos due (all once a day, else the new players) and, on the full check, the
    clubs' logos; write data/photos.json and return it, with this run's "checked_now" (photos checked) and
    "full_now" (the full daily check or not) added for pipeline_meta.json (not written to the file, whose "checked"
    and "full_check" are the times of the last checks)."""
    try:
        saved = json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        saved = None
    codes = [e["code"] for e in bootstrap.get("elements", []) if e.get("code")]
    due, full = codes_to_check(codes, saved, now)
    checked = check_urls({c: photo_url(c) for c in due})
    badges = check_urls({int(t["code"]): badge_url(t["code"]) for t in bootstrap.get("teams", []) if t.get("code")}) \
        if full else None
    out = merge_status(saved, checked, full, badges, now)
    Path(path).write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    log.info("Photos: %d checked (%s), %d load, %d don't; logos: %d load", len(checked), "full" if full else "new only",
             len(out["photos_ok"]), len(out["photos_missing"]), len(out["badges_ok"]))
    return {**out, "checked_now": len(checked), "full_now": bool(full)}
