"""Cached, throttled, retrying client for the public FPL API (analysis only).

Responses are stored as JSON under analysis/cache/ (gitignored). A cached file is reused
unless it is older than max_age_hours. Requests are spaced by `delay` seconds and retried
with backoff on errors and HTTP 429/5xx.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import requests

BASE = "https://fantasy.premierleague.com/api"
CACHE = Path(__file__).resolve().parent / "cache"
CACHE.mkdir(exist_ok=True)

_session = requests.Session()
_session.headers["User-Agent"] = "fpl-analysis-script"
_last_call = [0.0]


def _path(key: str) -> Path:
    return CACHE / (key.strip("/").replace("/", "__") + ".json")


def get(endpoint: str, max_age_hours: float = 12.0, delay: float = 0.35, retries: int = 4):
    """GET BASE/endpoint (e.g. 'bootstrap-static/'), cached on disk."""
    p = _path(endpoint)
    if p.exists() and (time.time() - p.stat().st_mtime) < max_age_hours * 3600:
        return json.loads(p.read_text(encoding="utf-8"))
    for attempt in range(retries):
        wait = delay - (time.time() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.time()
        try:
            r = _session.get(f"{BASE}/{endpoint.lstrip('/')}", timeout=20)
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            data = r.json()
            p.write_text(json.dumps(data), encoding="utf-8")
            return data
        except Exception:
            if attempt == retries - 1:
                if p.exists():  # stale cache beats nothing
                    return json.loads(p.read_text(encoding="utf-8"))
                raise
            time.sleep(2 ** attempt * 2)


def get_url(url: str, key: str, max_age_hours: float = 24 * 30, retries: int = 4) -> bytes:
    """Fetch any URL (e.g. a GitHub raw CSV) into the cache, keyed by `key`."""
    p = CACHE / key
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists() and (time.time() - p.stat().st_mtime) < max_age_hours * 3600:
        return p.read_bytes()
    for attempt in range(retries):
        try:
            r = _session.get(url, timeout=60)
            r.raise_for_status()
            p.write_bytes(r.content)
            return r.content
        except Exception:
            if attempt == retries - 1:
                if p.exists():
                    return p.read_bytes()
                raise
            time.sleep(2 ** attempt * 2)
