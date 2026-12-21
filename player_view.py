"""The player page (overnight 21 Dec, step 6): a player's season so far, his next 8 GWs and the model's parts of
next GW's number (data/fixture_details.csv: fpl_model_v2.fixture_details). Pure: the page calls these and renders.
Display only: no call uses them."""
from __future__ import annotations

import pandas as pd

PLAYER_WEEKS = 8            # the data job projects 8 GWs ahead (fpl_model_v2.N_WEEKS): the page shows them all
PER90_MIN_MINUTES = 90      # per-90 figures only after a full game's minutes (one cameo would read as a rate)
SEASON_STATS = (("minutes", "Minutes"), ("goals_scored", "Goals"), ("assists", "Assists"),
                ("expected_goals", "xG"), ("expected_assists", "xA"),
                ("defensive_contribution", "Defensive contributions"), ("bonus", "Bonus"))   # FPL's season fields
PART_LABELS = {"pts_app": "Playing", "pts_goals": "Goals", "pts_assists": "Assists", "pts_cs": "Clean sheet",
               "pts_gc": "Goals conceded", "pts_saves": "Saves", "pts_dc": "Defensive contributions",
               "pts_bonus": "Bonus", "pts_cards": "Cards"}      # fpl_model_v2.POINT_PARTS in plain words
PART_SHOWN = 0.05           # a part under 0.05 points either way rounds to 0.0: left out of the list


def _num(v) -> float | None:
    """A number from FPL's field (xG comes as text, '1.23'); None when it isn't one."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if x != x else x


def season_stats(element: dict) -> list[dict]:
    """FPL's season totals for the player ({"stat", "total", "per90"}, in SEASON_STATS' order), each also per 90
    minutes (None for minutes themselves, and before PER90_MIN_MINUTES)."""
    minutes = _num(element.get("minutes")) or 0.0
    rows = []
    for key, label in SEASON_STATS:
        total = _num(element.get(key))
        per90 = (None if key == "minutes" or total is None or minutes < PER90_MIN_MINUTES
                 else total * 90.0 / minutes)
        rows.append({"stat": label, "total": total, "per90": per90})
    return rows


def shown_gap(parts_total: float, shown: float) -> float:
    """What takes the model's parts to the xPts the page shows (that model rescaled to actual points and blended with
    recent form): the difference of the two figures as the page rounds them, so its line adds up as written."""
    return round(float(shown), 1) - round(float(parts_total), 1)


def why_number(details: pd.DataFrame, pid: int, gw: int, shown: float) -> dict | None:
    """The model's parts of the player's number for GW gw: {"fixtures": [{"opp" (team id), "home", "p_start",
    "p_score", "p_assist", "team_cs", "exp_saves"}] (two in a double), "parts": [(label, points)] summed over his
    fixtures, biggest first, parts under PART_SHOWN left out, "total": the model's figure (the parts' sum), "shown":
    the xPts the page shows, "gap": shown_gap from one to the other}.
    None when the details don't have him that GW (a blank, or the file not written yet)."""
    if details is None or details.empty or not {"player_id", "gw"} <= set(details.columns):
        return None
    rows = details[(details["player_id"] == pid) & (details["gw"] == gw)]
    if rows.empty:
        return None
    fixtures = [{"opp": int(r.opp) if pd.notna(r.opp) else None, "home": bool(r.home), "p_start": float(r.p_start),
                 "p_score": float(r.p_score), "p_assist": float(r.p_assist), "team_cs": float(r.team_cs),
                 "exp_saves": float(r.exp_saves)} for r in rows.itertuples(index=False)]
    sums = {label: float(rows[col].sum()) for col, label in PART_LABELS.items() if col in rows.columns}
    parts = sorted(((k, v) for k, v in sums.items() if abs(v) >= PART_SHOWN), key=lambda kv: -abs(kv[1]))
    total = float(rows["xpts"].sum())
    return {"fixtures": fixtures, "parts": parts, "total": total, "shown": float(shown),
            "gap": shown_gap(total, shown)}
