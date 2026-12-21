"""Why this captain (overnight 21 Dec, step 5): the top captain options' numbers, from the data job's fixture details
(data/fixture_details.csv: fpl_model_v2.fixture_details). Pure: pages call these and render. Display only: the
captain is still picked on tm.captain_score."""
from __future__ import annotations

from pathlib import Path

import logging

import pandas as pd

import transfer_maths as tm

log = logging.getLogger(__name__)

CAPTAIN_OPTIONS = 3        # the options the card explains: the pick and the next two on the same score
DETAIL_COLUMNS = ("gw", "player_id", "opp", "home", "team_xg", "team_cs", "p_start", "p_score", "p_assist",
                  "exp_saves", "xpts", "opp_gc6", "opp_xgc6", "opp_games6", "last5")   # what this card and the
                                                                                     # player page read


def captain_options(xi: pd.DataFrame, col: str = "expected_pts", n: int = CAPTAIN_OPTIONS) -> list[int]:
    """The XI's top n players on the score the captain is picked on (tm.captain_score), best first."""
    if xi is None or xi.empty:
        return []
    score = tm.captain_score(xi, col).fillna(-1e9)
    return [int(xi.loc[i, "player_id"]) for i in score.nlargest(n).index]


def load_details(path: Path) -> pd.DataFrame:
    """The data job's fixture details; empty when the file is missing, unreadable or lacks a column the pages read
    (DETAIL_COLUMNS): the cards then say the numbers come with the next data update."""
    try:
        details = pd.read_csv(path)
    except FileNotFoundError:
        return pd.DataFrame()
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        log.warning("fixture_details.csv unreadable (%s)", exc)
        return pd.DataFrame()
    missing = [c for c in DETAIL_COLUMNS if c not in details.columns]
    if missing:
        log.warning("fixture_details.csv lacks %s: not shown", ", ".join(missing))
        return pd.DataFrame()
    return details


def why_rows(details: pd.DataFrame, pids: list[int], gw: int, short: dict) -> list[dict]:
    """Per player, in the order given: {"pid", "fixtures": [{"opp": FPL's short name, "home", "team_xg" (his team's
    expected goals in the match), "p_score" (his chance to score), "opp_gc", "opp_xgc", "opp_games" (the
    opponent's goals and expected goals conceded over its last games)}] for GW gw (two in a double, none in a
    blank or without details), "last5": his last scores, oldest first}."""
    out = []
    have = details is not None and not details.empty
    for pid in pids:
        rows = details[(details["player_id"] == pid) & (details["gw"] == gw)] if have else pd.DataFrame()
        fixtures = [{"opp": short.get(int(r.opp), str(r.opp)) if pd.notna(r.opp) else "",
                     "home": bool(r.home), "team_xg": float(r.team_xg), "p_score": float(r.p_score),
                     "opp_gc": None if pd.isna(r.opp_gc6) else int(r.opp_gc6),
                     "opp_xgc": None if pd.isna(r.opp_xgc6) else float(r.opp_xgc6),
                     "opp_games": None if pd.isna(r.opp_games6) else int(r.opp_games6)}
                    for r in rows.itertuples(index=False)]
        last = details.loc[details["player_id"] == pid, "last5"].dropna() if have else pd.Series(dtype=str)
        out.append({"pid": int(pid), "fixtures": fixtures, "last5": str(last.iloc[0]) if len(last) else ""})
    return out
