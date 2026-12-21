"""Once a gameweek, after its deadline: what the top 1,000 managers own, start and captain, into data/top1k.json
(run by the precompute workflow on every trigger, after the projections are committed; stdlib only). Display only.

It reads FPL's overall league standings (top1k.OVERALL_LEAGUE_ID, 20 pages of 50) and each of those managers'
picks for the gameweek, with a short pause between requests and retries with backoff on errors and 429s. When
the file already holds the last deadline's gameweek it only reads bootstrap. If the fetch fails (FPL down or
still updating after the deadline, too many managers missing, too slow), the last file is kept, the failure is
noted in pipeline_meta.json's "top1k", and the next run tries again. precompute.py carries that note over when it
rewrites pipeline_meta.json.

    python jobs/collect_top1k.py
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import top1k  # noqa: E402

DATA_DIR = ROOT / "data"
TOP1K_PATH = DATA_DIR / top1k.TOP1K_FILE
META_PATH = DATA_DIR / "pipeline_meta.json"
META_KEY = "top1k"
API = "https://fantasy.premierleague.com/api"
USER_AGENT = "fpl-top1k-collector/1.0"
TIMEOUT_S = 20             # per request
PAUSE_S = 0.15             # between requests (about 1,020 of them: 20 standings pages and 1,000 managers' picks)
RETRIES = 4                # per request, after the first try: waits of 2, 4, 8 and 16 s
BACKOFF_S = 2.0
MAX_WAIT_S = 60            # the longest wait a 429's Retry-After may ask for
MAX_MISSING = 20           # managers whose picks still fail after the retries: more than this and the fetch fails
MAX_SECONDS = 900          # the whole fetch; slower than this and it fails (the next run tries again)
RETRY_STATUS = {429, 500, 502, 503, 504}   # FPL's "the game is being updated" is a 503


class FetchFailed(Exception):
    """The top 1,000 couldn't be read this run: the last file stays."""


def http_get(url: str) -> bytes:
    """One request's body (raises on a failed request or an HTTP error)."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        return resp.read()


def get_json(url: str, fetch=http_get, sleep=time.sleep, stats: dict | None = None):
    """A JSON answer, retrying with backoff on network errors, 429s and 5xx (a 429's Retry-After, capped, when it
    gives one); FetchFailed when every try fails or FPL answers another error."""
    stats = stats if stats is not None else {}
    for attempt in range(RETRIES + 1):
        stats["requests"] = stats.get("requests", 0) + 1
        try:
            return json.loads(fetch(url))
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRY_STATUS:
                raise FetchFailed(f"HTTP {exc.code} for {url}") from exc
            stats[f"http_{exc.code}"] = stats.get(f"http_{exc.code}", 0) + 1
            wait = BACKOFF_S * 2 ** attempt
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            if exc.code == 429 and retry_after and str(retry_after).isdigit():
                wait = min(float(retry_after), MAX_WAIT_S)
            last = f"HTTP {exc.code}"
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            stats["errors"] = stats.get("errors", 0) + 1
            wait, last = BACKOFF_S * 2 ** attempt, type(exc).__name__
        if attempt < RETRIES:
            stats["retries"] = stats.get("retries", 0) + 1
            sleep(wait)
    raise FetchFailed(f"{last} for {url} after {RETRIES + 1} tries")


def top_entries(fetch=http_get, sleep=time.sleep, stats: dict | None = None) -> list[int]:
    """The top TOP_N managers' entry ids, best first (the league's standings pages)."""
    entries: list[int] = []
    for page in range(1, top1k.TOP_N // top1k.PAGE_SIZE + 1):
        data = get_json(f"{API}/leagues-classic/{top1k.OVERALL_LEAGUE_ID}/standings/?page_standings={page}",
                        fetch, sleep, stats)
        rows = (data.get("standings") or {}).get("results") or []
        entries += [int(r["entry"]) for r in rows]
        sleep(PAUSE_S)
        if not (data.get("standings") or {}).get("has_next"):
            break
    if len(entries) < top1k.TOP_N:
        raise FetchFailed(f"the standings gave {len(entries)} managers, not {top1k.TOP_N}")
    return entries[:top1k.TOP_N]


def collect(gw: int, now_fn=lambda: datetime.now(timezone.utc), fetch=http_get, sleep=time.sleep,
            clock=time.monotonic) -> tuple[dict, dict]:
    """(the new file's contents, stats) for gameweek gw; FetchFailed when it can't be read well enough."""
    start, stats = clock(), {}
    picks, missing = [], 0
    for entry in top_entries(fetch, sleep, stats):
        if clock() - start > MAX_SECONDS:
            raise FetchFailed(f"slower than {MAX_SECONDS} s ({len(picks)} managers read)")
        try:
            picks.append(get_json(f"{API}/entry/{entry}/event/{gw}/picks/", fetch, sleep, stats).get("picks") or [])
        except FetchFailed:
            missing += 1
            if missing > MAX_MISSING:
                raise
        sleep(PAUSE_S)
    stats.update(missing=missing, seconds=round(clock() - start, 1))
    data = {"gw": int(gw), "fetched_at": now_fn().strftime("%Y-%m-%dT%H:%M:%SZ"), "league": top1k.OVERALL_LEAGUE_ID,
            "managers": len(picks), "players": {str(k): v for k, v in sorted(top1k.count(picks).items())}}
    return data, stats


def note(info: dict, meta_path: Path = META_PATH) -> bool:
    """Put the run's note in pipeline_meta.json's "top1k" (its other keys left alone); True if written."""
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"pipeline_meta.json not updated ({type(exc).__name__})")
        return False
    if meta.get(META_KEY) == info:
        return False
    meta[META_KEY] = info
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
    return True


def write(data: dict, path: Path = TOP1K_PATH) -> None:
    """The new file, all at once (a reader never sees half of it)."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


def run(now: datetime, fetch=http_get, sleep=time.sleep, clock=time.monotonic, path: Path = TOP1K_PATH,
        meta_path: Path = META_PATH) -> dict:
    """One run: fetch when due (top1k.due), write the file and note it; on a failure keep the last file and note
    that. Never raises. Returns the note (or {"skipped": ...})."""
    stamp = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    saved = top1k.load(path)
    try:
        bootstrap = get_json(f"{API}/bootstrap-static/", fetch, sleep)
    except FetchFailed as exc:
        info = {"status": "failed", "at": stamp, "error": str(exc), "kept_gw": saved.get("gw")}
        note(info, meta_path)
        print(f"Top 1,000: {json.dumps(info)}")
        return info
    gw = top1k.due(bootstrap, saved, now)
    if gw is None:
        print(f"Top 1,000: GW{saved.get('gw')} already saved; nothing to do until the next deadline")
        return {"skipped": True, "gw": saved.get("gw")}
    try:
        data, stats = collect(gw, lambda: now, fetch, sleep, clock)
    except FetchFailed as exc:
        info = {"status": "failed", "gw": gw, "at": stamp, "error": str(exc), "kept_gw": saved.get("gw")}
    else:
        write(data, path)
        info = {"status": "ok", "gw": gw, "at": stamp, "managers": data["managers"], "players": len(data["players"]),
                **stats}
    note(info, meta_path)
    print(f"Top 1,000: {json.dumps(info)}")
    return info


def main() -> int:
    run(datetime.now(timezone.utc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
