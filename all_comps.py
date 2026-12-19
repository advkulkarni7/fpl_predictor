"""Every competition's fixture dates for Premier League clubs (Phase 2 item 8: congestion).

FPL's data only has Premier League matches, so midweek European and cup games are invisible to the
minutes model. ESPN's public site API (no key) lists each competition's fixtures by month:

  https://site.api.espn.com/apis/site/v2/sports/soccer/<competition>/scoreboard?dates=YYYYMM

Competitions: Champions League, Europa League, Conference League, FA Cup, League Cup. Finished
months are cached for good, the current and future months for CACHE_HOURS (cup draws and kick-off
times change). Fixtures whose opponent isn't known yet (draw not made) simply aren't listed, and
nothing here raises: on any failure the month is skipped and the minutes features fall back to
Premier League matches only.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer/{lg}/scoreboard?dates={ym}"
COMPS = {"uefa.champions": "UCL", "uefa.europa": "UEL", "uefa.europa.conf": "UECL",
         "eng.fa": "FAC", "eng.league_cup": "EFL"}
EUROPE = {"UCL", "UEL", "UECL"}
CACHE_HOURS = 12
DELAY = 0.3
# ESPN display names that don't start with FPL's short name
ALIASES = {"manchester city": "Man City", "manchester united": "Man Utd", "tottenham hotspur": "Spurs",
           "nottingham forest": "Nott'm Forest", "brighton & hove albion": "Brighton",
           "wolverhampton wanderers": "Wolves", "afc bournemouth": "Bournemouth", "sheffield united": "Sheffield Utd"}


def season_months(season: str) -> list[str]:
    """'2025-26' -> ['202507', ..., '202606'] (European qualifiers start in July)."""
    y = int(season[:4])
    return [f"{y}{m:02d}" for m in range(7, 13)] + [f"{y + 1}{m:02d}" for m in range(1, 7)]


def _fetch(lg: str, ym: str, cache_dir: Path, now: datetime) -> list[dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"espn__{lg}__{ym}.json"
    month_over = pd.Timestamp(f"{ym[:4]}-{ym[4:]}-01", tz="UTC") + pd.offsets.MonthBegin(1) + pd.Timedelta(days=2) \
        < pd.Timestamp(now)
    if path.exists():
        age_h = (now.timestamp() - path.stat().st_mtime) / 3600
        if month_over or age_h < CACHE_HOURS:
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                print(f"Fixture cache {path.name} unreadable, fetching again: {exc}")
    import requests
    for attempt in range(3):
        try:
            time.sleep(DELAY)
            r = requests.get(BASE.format(lg=lg, ym=ym), headers={"User-Agent": "fpl-predictor (fixture dates)"}, timeout=20)
            if r.status_code == 200:
                events = []
                for e in r.json().get("events", []) or []:
                    comp = (e.get("competitions") or [{}])[0]
                    teams = [c.get("team", {}).get("displayName", "") for c in comp.get("competitors", [])]
                    events.append({"date": e.get("date"), "teams": teams,
                                   "status": (e.get("status") or {}).get("type", {}).get("name", "")})
                path.write_text(json.dumps(events), encoding="utf-8")
                return events
        except (requests.RequestException, OSError, ValueError, KeyError, AttributeError) as exc:
            print(f"ESPN fixtures {lg} {ym} (try {attempt + 1}): {exc}")
        time.sleep(1.5 * (attempt + 1))
    if path.exists():   # stale copy beats nothing
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"Fixture cache {path.name} unreadable: {exc}")
    return []


def map_name(espn_name: str, fpl_names: list[str]) -> str | None:
    """ESPN's club name -> the FPL team name, or None for a club outside the Premier League."""
    n = (espn_name or "").strip().lower()
    if n in ALIASES and ALIASES[n] in fpl_names:
        return ALIASES[n]
    for f in fpl_names:
        fl = f.lower()
        if n == fl or n.startswith(fl + " ") or n == fl.replace("'", ""):
            return f
    return None


def club_fixtures(seasons: list[str], fpl_names: list[str], cache_dir: Path, now: datetime | None = None) -> pd.DataFrame:
    """Non-Premier-League fixtures of Premier League clubs: team (FPL name), kickoff (UTC), comp,
    europe (bool), status. Empty frame on failure."""
    now = now or datetime.now(timezone.utc)
    rows = []
    for season in seasons:
        for ym in season_months(season):
            for lg, code in COMPS.items():
                for e in _fetch(lg, ym, Path(cache_dir), now):
                    ko = pd.to_datetime(e.get("date"), utc=True, errors="coerce")
                    if pd.isna(ko):
                        continue
                    for t in e.get("teams", []):
                        f = map_name(t, fpl_names)
                        if f:
                            rows.append({"team": f, "kickoff": ko, "comp": code, "europe": code in EUROPE,
                                         "status": e.get("status", "")})
    if not rows:
        return pd.DataFrame(columns=["team", "kickoff", "comp", "europe", "status"])
    return pd.DataFrame(rows).drop_duplicates(["team", "kickoff", "comp"]).sort_values(["team", "kickoff"]).reset_index(drop=True)
