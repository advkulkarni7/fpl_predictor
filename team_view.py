"""Home's "My team" (step C, 20 Dec 2026): the pitch's lines, a player's next fixtures with FPL's difficulty,
and the players worth a look. Pure functions: the page only calls them and renders."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

POSITIONS = ("Goalkeeper", "Defender", "Midfielder", "Forward")   # the pitch's lines, back to front
FDR_WORDS = {1: "very easy", 2: "easy", 3: "medium", 4: "hard", 5: "very hard"}   # FPL's fixture difficulty 1-5
FIXTURES_SHOWN = 3       # a player's details: his next 3 GWs
FULL_CHANCE = 100        # FPL's chance of playing with no news


def fdr_text(difficulty) -> str:
    """FPL's 1-5 difficulty as a number and a word ('2 easy'); '' when unknown."""
    try:
        d = int(difficulty)
    except (TypeError, ValueError):
        return ""
    return f"{d} {FDR_WORDS[d]}" if d in FDR_WORDS else str(d)


@dataclass(frozen=True)
class Fixture:
    gw: int
    opponent: str      # FPL's short name, e.g. 'ARS'
    home: bool
    difficulty: int    # FPL's 1-5 difficulty for this team


def next_fixtures(fixtures: list[dict], team_id: int, gws: list[int], short_names: dict) -> dict[int, list[Fixture]]:
    """{gw: [fixtures]} for a team in the given GWs (an empty list is a blank GW, two a double), from FPL's
    fixtures (event, team_h, team_a, team_h_difficulty, team_a_difficulty)."""
    out: dict[int, list[Fixture]] = {int(g): [] for g in gws}
    for f in fixtures:
        try:
            gw, h, a = int(f.get("event") or 0), int(f.get("team_h") or 0), int(f.get("team_a") or 0)
        except (TypeError, ValueError):
            continue
        if gw not in out or int(team_id) not in (h, a):
            continue
        home = h == int(team_id)
        out[gw].append(Fixture(gw, str(short_names.get(a if home else h, "?")), home,
                               int(f.get("team_h_difficulty" if home else "team_a_difficulty") or 0)))
    return out


def fixture_text(fx: list[Fixture]) -> str:
    """'ARS (H)', 'ARS (H) + CHE (A)' for a double, 'No game' for a blank."""
    return " + ".join(f"{f.opponent} ({'H' if f.home else 'A'})" for f in fx) if fx else "No game"


def pitch_lines(xi: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """The XI by line, goalkeeper first, each line in the XI's own order."""
    if xi is None or xi.empty or "position" not in xi.columns:
        return []
    return [(p, xi[xi["position"] == p]) for p in POSITIONS if (xi["position"] == p).any()]


def worth_a_look(squad: pd.DataFrame, start: dict, fpl_chance: dict, min_start: float) -> list[tuple[str, str]]:
    """(name, plain reason) for each player under the likely-starter line (start chance below min_start) or
    flagged by FPL (chance of playing under 100%), the lowest chance first; [] when there are none."""
    rows = []
    for r in squad.itertuples(index=False):
        pid = int(r.player_id)
        s, c = start.get(pid), fpl_chance.get(pid)
        reasons, key = [], 2.0
        if s is not None and s == s and float(s) < min_start:
            reasons.append(f"{round(float(s) * 100):.0f}% to start (under the likely-starter line of "
                           f"{round(min_start * 100):.0f}%)")
            key = min(key, float(s))
        if c is not None and c == c and float(c) < FULL_CHANCE:
            reasons.append(f"FPL gives {round(float(c)):.0f}% chance of playing")
            key = min(key, float(c) / 100.0)
        if reasons:
            rows.append((key, str(r.player_name), "; ".join(reasons)))
    return [(n, why) for _, n, why in sorted(rows, key=lambda t: (t[0], t[1]))]


def header_figures(entry: dict, events: list) -> dict:
    """The header's figures from FPL's entry/{id}/ and its events: {"gw": the latest GW (the entry's current_event),
    "gw_points": FPL's own points for it (summary_event_points: the live total while it's played), "live": its
    matches still being played (the event isn't finished), "next_gw": the next deadline's GW, "rank": the overall
    rank}. None where FPL gave nothing (a team that hasn't played a GW has no current_event)."""
    gw = entry.get("current_event")
    latest = next((e for e in events or [] if e.get("id") == gw), None)
    nxt = next((e for e in events or [] if e.get("is_next")), None)
    return {"gw": gw, "gw_points": entry.get("summary_event_points"),
            "live": latest is not None and not latest.get("finished", False),
            "next_gw": (nxt or {}).get("id"), "rank": entry.get("summary_overall_rank")}
