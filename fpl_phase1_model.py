"""
FPL Analytics: FPL API access, the per-player history cache and the old XGBoost model.

  API        fetch_bootstrap / fixtures / current GW / my team / transfers / GW points, the
             free-transfer estimate, selling prices (the Season page's records: season_record.py)
  History    build_player_history_df: per-player match history with rolling and EWMA form
             features, cached in player_history_cache.csv and refetched only for clubs that played
  Old model  train_models: one XGBoost model per position (predicted_pts), 3-fold time-series CV;
             a position whose CV R^2 is negative is blended 60/40 with recent form
             (build_current_features). compute_expected_pts weights it by the chance of playing.
             In production it is the midfielders' 40% share of the next-GW mix (fpl_model_v2) and
             the backup model when v2 fails.
"""

import os
import sys
import json
import http.cookiejar
import logging
import requests
import pandas as pd
import numpy as np
import time
import hashlib
from datetime import datetime, timedelta

from collections.abc import Iterable

from fpl_season import counted_fixture_ids, finished_fixture_ids, match_clubs
import transfer_maths as tm
# sklearn and xgboost are only for training (precompute); the app never trains, so they are imported
# where they're used (~1.5 s off every app start).
_XGB = None


def _xgboost():
    """The xgboost module, or None if it isn't installed (sklearn's GBDT is the fallback)."""
    global _XGB
    if _XGB is None:
        try:
            import xgboost
            _XGB = xgboost
        except Exception as exc:                    # missing, or its native library won't load
            log.info("xgboost unavailable, using the fallback model: %s", exc)
            _XGB = False
    return _XGB or None

# ─────────────────────────────────────────
# 0. CONFIG + LOGGING
# ─────────────────────────────────────────

# Settings live in the code, the same everywhere: config.py (git-ignored, local only) holds keys only (audit A14-11:
# a local config.py changed constants on the local copy alone)
CACHE_FILE             = "player_history_cache.csv"
CACHE_MAX_AGE_DAYS     = 7
ROLLING_TRAIN_WINDOW   = 10
RANDOM_STATE           = 42
MIN_CHANCE_OF_PLAYING  = 75

log = logging.getLogger(__name__)


def configure_logging() -> None:
    """Log INFO and above to stdout (UTF-8). Called by the entry points (precompute, the app), not at
    import: importing a module shouldn't set up logging or write a log file."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(open(sys.stdout.fileno(), mode="w", encoding="utf-8", closefd=False))],
    )

BASE_URL = "https://fantasy.premierleague.com/api"
API_TIMEOUT_SECONDS = 15
API_REQUEST_RETRIES = 2
API_RETRY_BACKOFF_SECONDS = 1.5
# A team's own calls (entry, history, transfers, picks: _team_json), which a visitor waits on: 8 s and one retry, so
# "FPL isn't answering" comes within ~17.5 s, not ~50 s (audit A8-03). The shared ones (bootstrap, fixtures: cached for
# everyone) and the data job keep the longer limits.
TEAM_TIMEOUT_SECONDS = 8
TEAM_REQUEST_RETRIES = 1

# One pool of connections for every FPL call (_http_get): a new connection to FPL costs ~0.4 s, a reused one ~0.05 s,
# and a page's first load makes 6 (Home) to 30+ (Season) calls. Stateless as requests.get was: it keeps no cookies.
_SESSION = requests.Session()
_SESSION.mount("https://", requests.adapters.HTTPAdapter(pool_connections=2, pool_maxsize=16))
_SESSION.cookies.set_policy(http.cookiejar.DefaultCookiePolicy(allowed_domains=[]))


def _http_get(url: str, timeout: float) -> requests.Response:
    """GET url on the shared connections (tests count FPL calls here)."""
    return _SESSION.get(url, timeout=timeout)

# ─────────────────────────────────────────
# 1. API HELPERS
# ─────────────────────────────────────────


def _is_retryable_request_error(exc: Exception) -> bool:
    if isinstance(exc, (requests.exceptions.Timeout, requests.exceptions.ConnectionError)):
        return True
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            status = int(response.status_code)
        except (TypeError, ValueError):
            status = 0
        return status == 429 or status >= 500
    return isinstance(exc, requests.exceptions.RequestException)


def _request_json(
    url: str,
    *,
    label: str,
    timeout: int = API_TIMEOUT_SECONDS,
    retries: int = API_REQUEST_RETRIES,
):
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            response = _http_get(url, timeout)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as exc:
            last_exc = exc
            if attempt < retries and _is_retryable_request_error(exc):
                wait_seconds = API_RETRY_BACKOFF_SECONDS * (attempt + 1)
                log.warning(
                    f"{label} request failed ({exc}); retrying in {wait_seconds:.1f}s..."
                )
                time.sleep(wait_seconds)
                continue
            raise

    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"{label} request failed without an exception")


def _team_json(path: str):
    """One of a team's own FPL calls (entry/{id}/...): _request_json with TEAM_TIMEOUT_SECONDS and TEAM_REQUEST_RETRIES."""
    return _request_json(f"{BASE_URL}/{path}", label=path.strip("/"), timeout=TEAM_TIMEOUT_SECONDS,
                         retries=TEAM_REQUEST_RETRIES)


def _new_regressor(kind: str = "mean"):
    """
    Unified regressor factory.
    Uses XGBoost when available; otherwise falls back to sklearn GBDT variants. "q10"/"q90"
    (quantile models) are only used by analysis/walk_forward.py; production trains "mean".
    """
    xgb = _xgboost()
    if xgb is not None:
        if kind == "q10":
            return xgb.XGBRegressor(
                n_estimators=200, learning_rate=0.05, max_depth=4,
                subsample=0.8, colsample_bytree=0.8,
                objective="reg:quantileerror", quantile_alpha=0.10,
                random_state=RANDOM_STATE, verbosity=0,
                early_stopping_rounds=20,
            )
        if kind == "q90":
            return xgb.XGBRegressor(
                n_estimators=200, learning_rate=0.05, max_depth=4,
                subsample=0.8, colsample_bytree=0.8,
                objective="reg:quantileerror", quantile_alpha=0.90,
                random_state=RANDOM_STATE, verbosity=0,
                early_stopping_rounds=20,
            )
        return xgb.XGBRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=4,
            subsample=0.8, colsample_bytree=0.8,
            random_state=RANDOM_STATE, verbosity=0,
            early_stopping_rounds=20,
        )

    from sklearn.ensemble import GradientBoostingRegressor
    if kind == "q10":
        return GradientBoostingRegressor(
            loss="quantile", alpha=0.10, n_estimators=220,
            learning_rate=0.05, max_depth=3, random_state=RANDOM_STATE,
        )
    if kind == "q90":
        return GradientBoostingRegressor(
            loss="quantile", alpha=0.90, n_estimators=220,
            learning_rate=0.05, max_depth=3, random_state=RANDOM_STATE,
        )
    return GradientBoostingRegressor(
        loss="squared_error", n_estimators=260,
        learning_rate=0.05, max_depth=3, random_state=RANDOM_STATE,
    )


def _fit_regressor(model, X_train, y_train, X_test=None, y_test=None):
    """Fit helper: uses eval_set only for XGBoost-compatible estimators."""
    has_valid_eval = (
        X_test is not None
        and y_test is not None
        and len(X_test) > 0
        and len(y_test) > 0
    )
    if _xgboost() is not None:
        # XGBoost raises if early stopping is enabled without a validation set.
        # Fallback: disable early stopping and fit on train only.
        if has_valid_eval:
            model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
        else:
            try:
                model.set_params(early_stopping_rounds=None)
            except (TypeError, ValueError) as exc:
                log.debug("early_stopping_rounds not settable: %s", exc)
            model.fit(X_train, y_train)
    else:
        model.fit(X_train, y_train)
    return model

def fetch_bootstrap() -> dict:
    """Master FPL data - players, teams, positions, events."""
    return _request_json(
        f"{BASE_URL}/bootstrap-static/",
        label="bootstrap-static",
    )

def fetch_player_history(player_id: int, retries: int = 1) -> list | None:
    """Per-gameweek history for a single player ([] if he has no matches). Retries once on an
    error or an answer without a history; None if that fails too, so a failed fetch isn't mistaken for no matches."""
    for attempt in range(retries + 1):
        try:
            payload = _request_json(
                f"{BASE_URL}/element-summary/{player_id}/",
                label=f"element-summary/{player_id}",
                timeout=API_TIMEOUT_SECONDS,
                retries=0,
            )
            if not isinstance(payload["history"], list):
                raise ValueError("FPL's answer has no list of matches")
            return payload["history"]
        except Exception as e:
            if attempt < retries:
                log.warning(f"Retrying player {player_id} history after error: {e}")
                time.sleep(1)
                continue
            log.warning(f"Error fetching player {player_id}: {e}")
            return None


def fetch_fixtures() -> pd.DataFrame:
    """All fixtures with difficulty ratings."""
    return pd.DataFrame(
        _request_json(
            f"{BASE_URL}/fixtures/",
            label="fixtures",
        )
    )


def fetch_current_gw(bootstrap: dict) -> int:
    """
    Returns the true current/live gameweek.
      1. is_current == True
      2. is_next == True  → current = next - 1
      3. Fallback         → last finished GW
    """
    events = bootstrap["events"]
    for event in events:
        if event.get("is_current"):
            return event["id"]
    for event in events:
        if event.get("is_next"):
            return event["id"] - 1
    finished = [e for e in events if e.get("finished")]
    if finished:
        return finished[-1]["id"]
    return 1


def fetch_my_team(team_id: int, current_gw: int) -> dict:
    """Picks for your FPL team in the given gameweek. Raises FPLIncompleteAnswer without a picks list."""
    answer = _team_json(f"entry/{team_id}/event/{current_gw}/picks/")
    if not isinstance(answer, dict) or not isinstance(answer.get("picks"), list):
        raise FPLIncompleteAnswer(f"entry/{team_id}/event/{current_gw}/picks/ has no picks list")
    return answer


def fetch_entry(team_id: int) -> dict:
    """entry/{id}/: the team's name ("name"), manager and overall details. Raises on failure."""
    return _team_json(f"entry/{team_id}/")


MAX_FREE_TRANSFERS, HIT = tm.MAX_FREE_TRANSFERS, tm.HIT     # FPL's rules (transfer_maths)


def estimate_free_transfers(history_json: dict) -> int:
    """
    Estimate free transfers available for the next deadline from
    entry/{id}/history/. Rules (2024/25 onwards): +1 FT per gameweek, banked
    up to MAX_FREE_TRANSFERS; transfers beyond the bank are hits (bank -> 0).
    Wildcard / Free Hit weeks keep the bank exactly as it was: the transfers
    are free, but no +1 is added for that week. (Checked against the FPL app:
    team 5558831, Wildcard in GW6, shows 1 FT for GW16; adding +1 on the
    Wildcard week gave 2.) Transfers already made
    for the upcoming GW (before its deadline) and one-off FT top-ups are not
    visible here, which is why the dashboard lets the user override this.
    """
    rows = sorted((history_json or {}).get("current", []) or [], key=lambda r: r.get("event", 0))
    if not rows:
        return 1
    reset_chip_gws = {
        int(c.get("event") or 0)
        for c in (history_json or {}).get("chips", []) or []
        if c.get("name") in ("wildcard", "freehit")
    }
    ft = None
    for row in rows:
        gw = int(row.get("event") or 0)
        if ft is None:
            ft = 1  # first GW played: squad picked for free, 1 FT for next GW
            continue
        if gw in reset_chip_gws:
            continue                      # Wildcard / Free Hit: bank kept, no +1
        ft = max(0, ft - int(row.get("event_transfers") or 0))
        ft = min(MAX_FREE_TRANSFERS, ft + 1)
    return int(ft)


def fetch_entry_history(team_id: int) -> dict:
    """entry/{id}/history/: per-GW points, value, bank, transfers and hits, and chips played.
    Raises on failure."""
    return _team_json(f"entry/{team_id}/history/")


class FPLIncompleteAnswer(requests.exceptions.RequestException):
    """FPL answered, but without a part the advice needs (a missing or malformed list): handled like a
    failed call, never filled with a default. An empty list is a real answer, not this."""


class TeamNotStarted(Exception):
    """FPL answered and the team exists, but it hasn't played a GW yet (an empty "current" history: it
    joined after the last deadline). Its squad is only public after its first deadline. Not a failure."""

    def __init__(self, team_id: int, first_gw: int):
        super().__init__(f"Team {team_id} plays its first gameweek in GW{first_gw}")
        self.team_id, self.first_gw = int(team_id), int(first_gw)


def fetch_transfer_info(team_id: int, current_gw: int, history: dict | None = None) -> dict:
    """Bank balance and transfer status from entry/{id}/history/ (fetched unless `history` is given).
    Bank is a deadline snapshot. Raises if the history can't be fetched or lacks its GW or chips list: a
    default bank of 0 and no chips would look real (I-DL-1, 19 Dec 2026), so the caller shows "FPL isn't
    answering". Empty lists are real answers (no chips played yet); no GW rows raises TeamNotStarted."""
    payload_json = history if history is not None else fetch_entry_history(team_id)
    if not isinstance(payload_json, dict) or not isinstance(payload_json.get("current"), list) \
            or not isinstance(payload_json.get("chips"), list):
        raise FPLIncompleteAnswer(f"entry/{team_id}/history/ has no GW list or no chips list")
    if not payload_json["current"]:
        raise TeamNotStarted(team_id, int(current_gw) + 1)
    last           = payload_json["current"][-1]
    bank_balance   = last["bank"] / 10
    transfers_made = last["event_transfers"]
    transfer_cost  = last["event_transfers_cost"]

    if transfers_made == 0:
        status = "1 free transfer available"
    elif transfer_cost == 0:
        status = "Free transfer already used this GW"
    else:
        status = f"{transfers_made} transfers made — {transfer_cost} pt hit taken"

    return {
        "bank_balance":       bank_balance,
        "transfers_made":     transfers_made,
        "transfer_status":    status,
        "free_transfers_est": estimate_free_transfers(payload_json),
        # Per-GW team value (squad + bank) and bank, in £M, from GW1 or the
        # GW the team joined. Drives the Season Tracker value trend.
        "value_history": [
            {"gw": int(r["event"]), "value": r["value"] / 10, "bank": r["bank"] / 10}
            for r in payload_json.get("current", []) or []
            if r.get("event") is not None and r.get("value") is not None
        ],
        "chips_played": payload_json["chips"],
        "first_event": int(payload_json["current"][0]["event"]),
        "hit_costs": {int(r["event"]): int(r.get("event_transfers_cost") or 0)
                      for r in payload_json.get("current", []) or [] if r.get("event") is not None},
        "gw_rows": payload_json["current"],   # FPL's own per-GW rows (points, bench, rank): Season Tracker
    }

def selling_price(purchase: int, now: int) -> int:
    """FPL's selling price in tenths of £m: the purchase price plus half of any rise, rounded down;
    the current price if it fell."""
    return now if now <= purchase else purchase + (now - purchase) // 2


def compute_selling_prices(transfers: list, chips_played: list, squad_ids: list,
                           elements: dict, first_event: int = 1) -> dict:
    """
    Selling price per squad player (in £m), FPL's rule: purchase price plus half of any rise,
    rounded down to £0.1m; the full current price if it fell.

    Purchase price = cost at the player's most recent transfer in, ignoring transfers made in a
    Free Hit GW (Free Hit squads revert). Players with no such transfer were in the initial
    squad and cost their price when the team was created: the season start price for teams
    created in GW1 (start = now_cost - cost_change_start). For teams created later that start
    price is only an approximation.

    transfers: entry/{id}/transfers/   chips_played: entry/{id}/history/ "chips"
    elements:  {id: bootstrap element}  (needs now_cost, cost_change_start; tenths of £m)
    Returns {player_id: {"purchase": £m, "now": £m, "sell": £m, "exact": bool}}.
    """
    fh_events = {int(c.get("event") or 0) for c in chips_played or [] if c.get("name") == "freehit"}
    last_buy: dict = {}
    for t in sorted(transfers or [], key=lambda t: (int(t.get("event") or 0), str(t.get("time", "")))):
        if int(t.get("event") or 0) in fh_events:
            continue
        last_buy[int(t["element_in"])] = int(t["element_in_cost"])
    out = {}
    for pid in squad_ids:
        e = elements.get(int(pid))
        if e is None:
            continue
        now = int(e["now_cost"])
        exact = True
        if int(pid) in last_buy:
            buy = last_buy[int(pid)]
        else:
            buy = now - int(e.get("cost_change_start", 0) or 0)
            exact = int(first_event) <= 1
        sell = selling_price(buy, now)
        out[int(pid)] = {"purchase": buy / 10, "now": now / 10, "sell": sell / 10, "exact": exact}
    return out


def fetch_transfers(team_id: int) -> list:
    """All of the team's transfers this season (entry/{id}/transfers/; [] when it has made none).
    Raises FPLIncompleteAnswer when the answer isn't a list."""
    answer = _team_json(f"entry/{team_id}/transfers/")
    if not isinstance(answer, list):
        raise FPLIncompleteAnswer(f"entry/{team_id}/transfers/ isn't a list")
    return answer


def apply_pending_transfers(squad_ids: list, bank: float, free_transfers: int, transfers: list,
                            next_gw: int) -> dict:
    """Transfers already made for the next GW (entry/{id}/transfers/ rows with event = next_gw) aren't
    in the current GW's picks or the history's bank yet. Applies them in the order made:
      squad_ids       the squad after them
      bank            bank + money from players sold (their selling price) - cost of players bought
      free_transfers  free transfers left for the next GW
      hit             points hit already taken (4 per transfer beyond the free ones)
      pending         [(player_out, player_in), ...]
    A transfer whose player out isn't in the squad is skipped in the squad; the free transfers and the hit count every
    transfer made (free_transfers_left), as FPL does."""
    squad = [int(p) for p in squad_ids]
    rows = made_for(transfers, next_gw)
    pending, money = [], 0
    for t in rows:
        out_id, in_id = int(t["element_out"]), int(t["element_in"])
        if out_id not in squad or in_id in squad:
            continue
        squad[squad.index(out_id)] = in_id
        money += int(t.get("element_out_cost") or 0) - int(t.get("element_in_cost") or 0)
        pending.append((out_id, in_id))
    return {"squad_ids": squad, "bank": round(float(bank) + money / 10, 1),
            "free_transfers": free_transfers_left(free_transfers, transfers, next_gw),
            "hit": HIT * max(0, len(rows) - int(free_transfers)), "pending": pending}


def made_for(transfers: list, gw: int) -> list:
    """The transfers already made for a GW (entry/{id}/transfers/ rows with that event), in the order made."""
    return sorted((t for t in transfers or [] if int(t.get("event") or 0) == int(gw)), key=lambda t: str(t.get("time", "")))


def free_transfers_left(estimate: int, transfers: list, next_gw: int) -> int:
    """Free transfers left for next_gw: the history's estimate (estimate_free_transfers) less every transfer FPL has
    already counted for it. The one calculation for the pending-transfers notice, the money card and the plan (audit
    A14-05: two paths worked it out apart)."""
    return max(0, min(MAX_FREE_TRANSFERS, int(estimate)) - len(made_for(transfers, next_gw)))


def fetch_gw_live(gw: int) -> dict:
    """Every player's points and minutes in one GW (event/{gw}/live/): {player_id: {"points", "minutes"}}."""
    data = _request_json(f"{BASE_URL}/event/{gw}/live/", label=f"event/{gw}/live")
    return {int(e["id"]): {"points": int(e["stats"]["total_points"]), "minutes": int(e["stats"].get("minutes", 0) or 0)}
            for e in data.get("elements", [])}


def free_hit_played_in(chips_played: list, gw: int) -> bool:
    return any(c.get("name") == "freehit" and int(c.get("event") or 0) == int(gw) for c in chips_played or [])


# ─────────────────────────────────────────
# 2. OPPONENT ENCODING (HASH-BASED)
# ─────────────────────────────────────────

def encode_opponent(team_id) -> int:
    """Hash-based encoding — never breaks on new/unknown teams."""
    return int(hashlib.md5(str(team_id).encode()).hexdigest(), 16) % 1000

# ─────────────────────────────────────────
# 3. OPPONENT STRENGTH MAP
# ─────────────────────────────────────────

def build_opponent_strength_map(history_df: pd.DataFrame) -> dict:
    """Map: opponent_team_id -> avg goals conceded per game."""
    if "goals_scored" not in history_df.columns or \
       "opponent_team" not in history_df.columns:
        return {}
    return (
        history_df.groupby("opponent_team")["goals_scored"]
        .mean()
        .to_dict()
    )

# ─────────────────────────────────────────
# 4. FPL SCORING CONSTANTS
# ─────────────────────────────────────────
# Used by the multi-output component model to convert
# predicted goals/assists/clean/bonus → FPL points.


# New-column sentinel for incremental cache check
_V5_REQUIRED_COLS = ["ewm3_pts", "ewm5_pts", "selected_pct"]

# ─────────────────────────────────────────
# 5. BUILD HISTORICAL DATASET
# ─────────────────────────────────────────

def rolling_avg(series: pd.Series, window: int) -> pd.Series:
    """Shift-then-roll — prevents leaking current GW into features."""
    return series.shift(1).rolling(window, min_periods=1).mean()


def ewm_avg(series: pd.Series, span: int) -> pd.Series:
    """
    Shift-then-EWMA — exponentially weighted moving average.
    More recent GWs carry higher weight than older ones.
    shift(1) prevents the current row from leaking into its own feature.
    """
    return series.shift(1).ewm(span=span, adjust=False).mean()


MAX_FAILED_FETCHES = 10        # a run stops if more player fetches fail than this ...
MAX_FAILED_SHARE = 0.03        # ... or than this share of the players asked for
REGULAR_STARTS = 5             # ... or if a player with this many starts this season has no matches left at all


class HistoryFetchError(RuntimeError):
    """Too many per-player history fetches failed, or a regular's with nothing saved: stop rather than publish data with
    gaps."""


# FPL's element-summary sends these numbers as text ("0.45"); the cache file holds them as numbers.
FPL_TEXT_NUMBERS = ("influence", "creativity", "threat", "ict_index", "expected_goals", "expected_assists",
                    "expected_goal_involvements", "expected_goals_conceded")


def _numbers_from_text(df: pd.DataFrame, player_id) -> pd.DataFrame:
    """A player's fetched rows with FPL's text numbers as numbers, as the cached rows hold them, so a club's
    fetched and cached rows compare (30 Dec: a new player's text next to his club's cached numbers stopped
    every data run). FPL_TEXT_NUMBERS, and any other text column whose values are mostly numbers (a field FPL
    may add); real text (kickoff_time) stays text. A value that isn't a number is left missing (never 0) and
    logged; it never stops the run."""
    for col in df.columns:
        if df[col].dtype != object:
            continue
        nums = pd.to_numeric(df[col], errors="coerce")
        given = df[col].notna()
        if col not in FPL_TEXT_NUMBERS and nums[given].notna().sum() * 2 <= given.sum():
            continue
        bad = given & nums.isna()
        if bad.any():
            log.warning(f"FPL history of player {player_id}: {int(bad.sum())} value(s) in {col} aren't numbers, "
                        f"left missing: {', '.join(sorted({repr(v) for v in df.loc[bad, col]})[:3])}")
        df[col] = nums.astype(float)
    return df


def _checked_rows(df: pd.DataFrame, player: dict, fixtures_df: pd.DataFrame,
                  counted: set[int]) -> tuple[pd.DataFrame, list[str]]:
    """A player's rows straight from FPL, each checked once. Home or away and the opponent come from the match's two
    sides in the fixture list, never from the row's was_home: his is the side he wasn't up against (his club today when
    the row names no opponent). A row without minutes, or whose match or side isn't known, is left out; so is a match
    still in play (not in counted), which needs no word. Returns (the rows, what was left out: ['GW18 (no minutes)'])."""
    num = lambda c: (pd.to_numeric(df[c], errors="coerce") if c in df.columns     # noqa: E731
                     else pd.Series(np.nan, index=df.index))
    fx = fixtures_df.set_index("id")
    fixture, opponent, today = num("fixture"), num("opponent_team"), player["team"]
    home, away = fixture.map(fx["team_h"]), fixture.map(fx["team_a"])
    club = (home.where(opponent == away).fillna(away.where(opponent == home))
            .fillna(home.where(home == today)).fillna(away.where(away == today)))
    why = pd.Series("", index=df.index)
    why[club.isna()] = "his side isn't known"
    why[home.isna()] = "not in FPL's fixtures"
    why[num("minutes").isna()] = "no minutes"
    why[home.notna() & ~fixture.isin(counted)] = "in play"
    out = df[why == ""].copy()
    at_home = (club == home)[why == ""]
    out["was_home"] = at_home
    out["opponent_team"] = away[why == ""].where(at_home, home).astype(int)
    left_out = [f"GW{int(r)} ({w})" if pd.notna(r) else f"a match ({w})"
                for r, w in zip(num("round"), why) if w not in ("", "in play")]
    if out.empty and left_out:
        raise ValueError(f"none of his matches can be used: {', '.join(left_out[:3])}")
    return out, left_out


def _player_rows(player: dict, history: list, team_map: dict, pos_map: dict, fixtures_df: pd.DataFrame | None,
                 counted: set[int]) -> tuple[pd.DataFrame, list[str]]:
    """One player's fetched matches with the features the older model trains on (every row checked first:
    _checked_rows, when there's a fixture list), and what was left out."""
    df_h, left_out = _numbers_from_text(pd.DataFrame(history), player["id"]), []
    if fixtures_df is not None:
        df_h, left_out = _checked_rows(df_h, player, fixtures_df, counted)
    df_h = df_h.sort_values("round").reset_index(drop=True)

    # ── Rolling form features (equal weight) ──────────────────
    df_h["roll3_pts"]        = rolling_avg(df_h["total_points"],             3)
    df_h["roll5_pts"]        = rolling_avg(df_h["total_points"],             5)
    df_h["roll3_mins"]       = rolling_avg(df_h["minutes"],                  3)
    df_h["roll3_goals"]      = rolling_avg(df_h["goals_scored"],             3)
    df_h["roll3_assists"]    = rolling_avg(df_h["assists"],                  3)
    df_h["roll3_clean"]      = rolling_avg(df_h["clean_sheets"],             3)
    df_h["roll3_bonus"]      = rolling_avg(df_h["bonus"],                    3)
    df_h["roll3_threat"]     = rolling_avg(df_h["threat"].astype(float),     3)
    df_h["roll3_creativity"] = rolling_avg(df_h["creativity"].astype(float), 3)
    df_h["roll3_influence"]  = rolling_avg(df_h["influence"].astype(float),  3)

    df_h["roll3_saves"] = rolling_avg(
        df_h["saves"].astype(float) if "saves" in df_h.columns
        else pd.Series(0.0, index=df_h.index), 3
    )
    df_h["roll3_yellows"] = rolling_avg(
        df_h["yellow_cards"].astype(float) if "yellow_cards" in df_h.columns
        else pd.Series(0.0, index=df_h.index), 3
    )

    # ── EWMA form features (recency-weighted) ─────────────────
    # More predictive of short-term form — last week matters most.
    df_h["ewm3_pts"]        = ewm_avg(df_h["total_points"],             3)
    df_h["ewm5_pts"]        = ewm_avg(df_h["total_points"],             5)
    df_h["ewm3_mins"]       = ewm_avg(df_h["minutes"],                  3)
    df_h["ewm3_goals"]      = ewm_avg(df_h["goals_scored"],             3)
    df_h["ewm3_assists"]    = ewm_avg(df_h["assists"],                  3)
    df_h["ewm3_threat"]     = ewm_avg(df_h["threat"].astype(float),     3)
    df_h["ewm3_creativity"] = ewm_avg(df_h["creativity"].astype(float), 3)

    # ── Derived features ──────────────────────────────────────
    df_h["games_played"] = (
        (df_h["minutes"] > 0).astype(int)
        .shift(1).rolling(5, min_periods=1).sum()
    )
    df_h["home_ratio"] = (
        df_h["was_home"].shift(1).rolling(5, min_periods=1).mean()
    )
    if "value" in df_h.columns:
        df_h["price_change"] = df_h["value"].diff().fillna(0)
    else:
        df_h["price_change"] = 0.0

    mins_rolled = df_h["minutes"].shift(1).rolling(3, min_periods=1).mean()
    pts_rolled  = df_h["total_points"].shift(1).rolling(3, min_periods=1).mean()
    df_h["pts_per_90"] = np.where(
        mins_rolled > 0,
        (pts_rolled / mins_rolled) * 90,
        0.0
    )

    df_h["opp_strength"]     = 1.0  # placeholder, backfilled by the callers
    df_h["opponent_encoded"] = df_h["opponent_team"].apply(encode_opponent)
    df_h["gw_number"]        = df_h["round"]

    # ── Static features ───────────────────────────────────────
    df_h["player_id"]     = player["id"]
    df_h["player_name"]   = f"{player['first_name']} {player['second_name']}"
    df_h["position"]      = pos_map.get(player["element_type"], "Unknown")
    # the club he played each match for, not today's: what a club did stays with that club when a player moves
    df_h["team_name"]     = (team_map.get(player["team"], "Unknown") if fixtures_df is None
                             else match_clubs(df_h, fixtures_df).map(team_map))
    df_h["price"]         = player["now_cost"] / 10
    df_h["player_status"] = player.get("status", "a")
    df_h["is_home"]       = df_h["was_home"].astype(int)
    df_h["target"]        = df_h["total_points"].astype(float)      # a value that isn't a number stops here, his alone
    # ownership % (current snapshot)
    df_h["selected_pct"]  = float(str(player.get("selected_by_percent", "0") or "0").replace(",", ""))
    return df_h, left_out


def _fetch_fresh_history(bootstrap: dict,
                          max_players: int = None, only_ids: set | None = None,
                          backfill: bool = True, failed: list | None = None,
                          fixtures_df: pd.DataFrame | None = None, left_out: dict | None = None) -> pd.DataFrame:
    """
    Fetches GW-by-GW history for ALL players, every row checked against fixtures_df (_checked_rows).

    Players whose fetch fails, or whose history can't be processed, are left out and their ids appended
    to `failed` (the callers keep their cached rows); more than MAX_FAILED_FETCHES / MAX_FAILED_SHARE
    failures raise HistoryFetchError. A player with single matches left out goes into `left_out`:
    {player id: what and why}.

    v5 additions vs v4:
    - EWMA features (ewm3_*, ewm5_*) alongside rolling features
    - selected_pct (ownership %) as static feature per player
    """
    players_raw = bootstrap["elements"]
    teams_df    = pd.DataFrame(bootstrap["teams"])
    pos_df      = pd.DataFrame(bootstrap["element_types"])

    team_map = teams_df.set_index("id")["name"].to_dict()
    pos_map  = pos_df.set_index("id")["singular_name"].to_dict()
    fixtures_df = fixtures_df if _has_fixtures(fixtures_df) else None
    counted = counted_fixture_ids(fixtures_df)

    all_players = players_raw[:max_players] if max_players else players_raw
    if only_ids is not None:
        all_players = [p for p in all_players if p["id"] in only_ids]

    all_rows = []
    failed_ids: list = []
    log.info(f"Fetching history for {len(all_players)} players...")

    for i, player in enumerate(all_players):
        if i % 50 == 0:
            log.info(f"  {i}/{len(all_players)}")

        pid = player["id"]
        history = fetch_player_history(pid, retries=1)
        # no answer, or no matches for a player whose minutes say he has played: a failed fetch
        if history is None or not history and int(player.get("minutes") or 0) > 0:
            failed_ids.append(pid)
            continue
        if not history:
            continue
        try:
            df_h, gaps = _player_rows(player, history, team_map, pos_map, fixtures_df, counted)
        except Exception as exc:     # one player's bad answer never stops the run: as a failed fetch
            log.warning(f"FPL's history of player {pid} can't be used ({type(exc).__name__}: {exc})")
            failed_ids.append(pid)
            continue
        if gaps and left_out is not None:
            left_out[pid] = gaps
        if not df_h.empty:
            all_rows.append(df_h)
        time.sleep(0.05)

    log.info(f"Done. {len(all_rows)} players processed, {len(failed_ids)} fetches failed.")
    if failed is not None:
        failed.extend(failed_ids)
    if len(failed_ids) > max(MAX_FAILED_FETCHES, MAX_FAILED_SHARE * len(all_players)):
        raise HistoryFetchError(f"{len(failed_ids)} of {len(all_players)} player history fetches failed")
    if not all_rows:
        return pd.DataFrame()
    full_df = pd.concat(all_rows, ignore_index=True)
    if not backfill:
        return full_df

    # Backfill opp_strength using the complete dataset
    opp_strength_map = build_opponent_strength_map(full_df)
    full_df["opp_strength"] = full_df["opponent_team"].map(
        opp_strength_map
    ).fillna(1.0)

    return full_df


FULL_REFRESH_DAYS = 7   # refetch everyone if the last full fetch is older than this


def _meta_path() -> str:
    return os.path.splitext(CACHE_FILE)[0] + ".meta.json"


# The meta's record {fixture id: state}: the state each counted fixture was in when its two clubs' histories
# were last fetched. A club is fetched when its fixture first counts and once more when FPL finishes it.
META_FETCHED = "fetched_fixtures"
PROVISIONAL, FINISHED = "provisional", "finished"
# The meta's record of the players whose last fetch failed or left a match out: the next run that redoes the
# projections fetches them again (their fixture is already marked as fetched, so nothing else would before the full
# fetch).
META_AGAIN = "fetch_again"


def _read_meta() -> dict:
    """The history cache's notes (its .meta.json); empty when there are none or they can't be read."""
    try:
        with open(_meta_path(), encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return {}
    return meta if isinstance(meta, dict) else {}


def _write_meta(**fields) -> None:
    """Change some of the history cache's notes and keep the rest."""
    meta = {**_read_meta(), **fields}   # read before opening for writing, which empties the file
    with open(_meta_path(), "w", encoding="utf-8") as f:
        json.dump(meta, f)


def _last_full_fetch():
    try:
        return pd.Timestamp(_read_meta()["full_fetch_at"])
    except (KeyError, ValueError, TypeError):
        return None   # no cache yet, or an unreadable one: the next run fetches everything


def _mark_full_fetch(now=None):
    _write_meta(full_fetch_at=pd.Timestamp(now or pd.Timestamp.now(tz="UTC")).isoformat())


def _cached_fixtures(df: pd.DataFrame) -> set[int]:
    """The fixture ids the history rows hold."""
    return set(pd.to_numeric(df.get("fixture", pd.Series(dtype=float)), errors="coerce").dropna().astype(int))


def _has_fixtures(fixtures_df: pd.DataFrame | None) -> bool:
    """A fixture list to judge the history by."""
    return fixtures_df is not None and not fixtures_df.empty and "id" in fixtures_df.columns


def _fixture_states(fixtures_df: pd.DataFrame, ids: Iterable[int]) -> dict[int, str]:
    """Each fixture's state now: FINISHED once FPL has marked it finished, else PROVISIONAL."""
    done = finished_fixture_ids(fixtures_df)
    return {int(f): FINISHED if int(f) in done else PROVISIONAL for f in ids}


def _fetched_fixtures(record, cached_df: pd.DataFrame, fixtures_df: pd.DataFrame | None) -> dict[int, str]:
    """{fixture id: state when its clubs were last fetched}, from the meta's record. Without a record (a cache
    from the earlier rule, which fetched a club once FPL had finished its fixture): the cache's finished
    fixtures. A fixture only some rows hold (a new player fetched mid-gameweek) doesn't count as fetched."""
    if isinstance(record, dict):
        return {int(f): s for f, s in record.items()}
    if not _has_fixtures(fixtures_df):
        return {}
    return _fixture_states(fixtures_df, _cached_fixtures(cached_df) & finished_fixture_ids(fixtures_df))


def _fixtures_due(fixtures_df: pd.DataFrame | None, fetched: dict[int, str]) -> set[int]:
    """Counted fixtures (fpl_season.counted_fixture_ids) whose clubs must be fetched: not fetched since the
    fixture started to count, or fetched while provisional and now finished. Not on the runs in between, nor
    after: a correction FPL makes later arrives with the weekly full fetch."""
    if not _has_fixtures(fixtures_df):
        return set()
    now = _fixture_states(fixtures_df, counted_fixture_ids(fixtures_df))
    return {f for f, state in now.items()
            if f not in fetched or (fetched[f] == PROVISIONAL and state == FINISHED)}


def _clubs_of(fixtures_df: pd.DataFrame | None, ids: set[int]) -> set[int]:
    """The clubs playing in these fixtures."""
    if not ids:
        return set()
    fx = fixtures_df[fixtures_df["id"].astype(int).isin(ids)]
    return {int(t) for t in set(fx["team_h"]) | set(fx["team_a"])}


def _note_fetched(fixtures_df: pd.DataFrame | None, fetched: dict[int, str], ids: set[int]) -> None:
    """Record that these fixtures' clubs were just fetched, with each fixture's state now."""
    if _has_fixtures(fixtures_df):
        rec = {**fetched, **_fixture_states(fixtures_df, ids)}
        _write_meta(**{META_FETCHED: {str(f): s for f, s in sorted(rec.items())}})


def _refresh_static(df: pd.DataFrame, bootstrap: dict, fixtures_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Today's name, position, price, status and ownership on cached rows (from bootstrap), and the club each match was
    played for (match_clubs; today's club without a fixture list)."""
    teams = {t["id"]: t["name"] for t in bootstrap["teams"]}
    pos = {t["id"]: t["singular_name"] for t in bootstrap["element_types"]}
    el = {p["id"]: p for p in bootstrap["elements"]}
    out = df[df["player_id"].isin(el)].copy()
    pid = out["player_id"]
    clubs = match_clubs(out, fixtures_df) if _has_fixtures(fixtures_df) else pid.map(lambda i: el[i]["team"])
    out["player_name"] = pid.map(lambda i: f"{el[i]['first_name']} {el[i]['second_name']}")
    out["position"] = pid.map(lambda i: pos.get(el[i]["element_type"], "Unknown"))
    out["team_name"] = clubs.map(teams).fillna("Unknown")
    out["price"] = pid.map(lambda i: el[i]["now_cost"] / 10)
    out["player_status"] = pid.map(lambda i: el[i].get("status", "a"))
    out["selected_pct"] = pid.map(lambda i: float(str(el[i].get("selected_by_percent", "0") or "0").replace(",", "")))
    return out


def _counted_rows(df: pd.DataFrame, fixtures_df: pd.DataFrame | None) -> pd.DataFrame:
    """Only the history rows of counted fixtures (fpl_season.counted_fixture_ids), so a match still in play
    never reaches the cache or the models; unchanged when there's no fixture list to judge by."""
    if not _has_fixtures(fixtures_df) or "fixture" not in df.columns:
        return df
    return df[pd.to_numeric(df["fixture"], errors="coerce").isin(counted_fixture_ids(fixtures_df))]


def _with_saved_rows(fresh: pd.DataFrame, cached_df: pd.DataFrame, bootstrap: dict, fixtures_df: pd.DataFrame | None,
                     refetched: set, failed: Iterable[int], left_out: Iterable[int]) -> pd.DataFrame:
    """The fetched rows and the saved ones that stay: everyone not fetched, a player whose fetch failed (so he doesn't
    drop out of the data), and a match just left out that an earlier fetch had whole."""
    replaced = set(refetched) - set(failed) - set(left_out)
    saved = _refresh_static(cached_df[~cached_df["player_id"].isin(replaced)], bootstrap, fixtures_df)
    full = pd.concat([saved, fresh], ignore_index=True)
    return full.drop_duplicates(["player_id", "fixture"], keep="last") if left_out else full


def update_history_incremental(cached_df: pd.DataFrame, bootstrap: dict, fixtures_df: pd.DataFrame | None,
                               fetched: dict[int, str] | None = None, again: Iterable[int] = (),
                               failed: list | None = None, left_out: dict | None = None) -> tuple[pd.DataFrame, int]:
    """Refetch the players of the clubs with a fixture due (_fixtures_due; fetched: _fetched_fixtures, by
    default from the cache alone), players new to the cache and those in `again` (META_AGAIN); keep everyone
    else's cached rows with today's static fields. failed, left_out: filled as _fetch_fresh_history fills
    them. Returns (history, players fetched)."""
    if fetched is None:
        fetched = _fetched_fixtures(None, cached_df, fixtures_df)
    failed, left_out = [] if failed is None else failed, {} if left_out is None else left_out
    teams = _clubs_of(fixtures_df, _fixtures_due(fixtures_df, fetched))
    cached_ids, again = set(cached_df["player_id"].unique()), set(again)
    refetch = {p["id"] for p in bootstrap["elements"]
               if p["team"] in teams or p["id"] not in cached_ids or p["id"] in again}
    fresh = (_fetch_fresh_history(bootstrap, only_ids=refetch, backfill=False, failed=failed, fixtures_df=fixtures_df,
                                  left_out=left_out) if refetch else pd.DataFrame())
    full = _counted_rows(_with_saved_rows(fresh, cached_df, bootstrap, fixtures_df, refetch, failed, left_out),
                         fixtures_df)
    opp = build_opponent_strength_map(full)
    full["opp_strength"] = full["opponent_team"].map(opp).fillna(1.0)
    return full.sort_values(["player_id", "round"]).reset_index(drop=True), len(refetch)


def _cache_from_this_season(cached_df: pd.DataFrame, bootstrap: dict) -> bool:
    """False for a cache left over from an earlier season (its newest match is before this season)."""
    latest = _latest_history_kickoff(cached_df)
    start = pd.Timestamp(bootstrap["events"][0]["deadline_time"]) - pd.Timedelta(days=30)
    return latest is not None and latest >= start


def check_cache_staleness(cache_file: str, max_age_days: int) -> bool:
    """Warn if cache is older than max_age_days."""
    if not os.path.exists(cache_file):
        return False
    age = datetime.now() - datetime.fromtimestamp(os.path.getmtime(cache_file))
    if age > timedelta(days=max_age_days):
        log.warning(
            f"⚠️  Cache is {age.days} days old (max {max_age_days}). "
            f"Run with --refresh to update."
        )
        return True
    return False



def _latest_history_kickoff(df: pd.DataFrame):
    """Newest kickoff timestamp represented in a history dataframe."""
    if df.empty or "kickoff_time" not in df.columns:
        return None
    kickoff = pd.to_datetime(df["kickoff_time"], errors="coerce", utc=True).dropna()
    if kickoff.empty:
        return None
    return kickoff.max()



HISTORY_NAMES_SHOWN = 5   # a warning about players' histories names this many, then "and N more"


def _history_warnings(bootstrap: dict, failed: list, left_out: dict) -> list[str]:
    """What a history fetch couldn't use, in plain words for the run's warnings: one line for the matches left out, one
    for the players whose history couldn't be fetched or used."""
    names = {p["id"]: p.get("web_name") or p["second_name"] for p in bootstrap["elements"]}

    def some(items: list[str]) -> str:
        more = len(items) - HISTORY_NAMES_SHOWN
        return ", ".join(items[:HISTORY_NAMES_SHOWN]) + (f" and {more} more" if more > 0 else "")
    out = []
    gaps = [f"{names[p]} {g}" for p, gs in left_out.items() for g in gs]
    if gaps:
        out.append(f"FPL's data has gaps, so {len(gaps)} match{'es are' if len(gaps) != 1 else ' is'} left out: "
                   f"{some(gaps)}. Fetched again next time.")
    if failed:
        out.append(f"FPL gave no usable match history for {len(failed)} player{'s' if len(failed) != 1 else ''}: "
                   f"{some([names[p] for p in failed])}. The matches saved before are used, and they're fetched again "
                   "next time.")
    return out


def _check_regulars(bootstrap: dict, df: pd.DataFrame, failed: list) -> None:
    """Stops the run, so the last projections stay, when a regular's fetch failed and none of his matches were saved
    before: he'd be projected as if he had never played."""
    gone = set(failed) - set(df["player_id"] if len(df) else ())
    lost = [p.get("web_name") or p["second_name"] for p in bootstrap["elements"]
            if p["id"] in gone and int(p.get("starts") or 0) >= REGULAR_STARTS]
    if lost:
        raise HistoryFetchError(f"no matches from FPL, and none saved, for {', '.join(lost)}")


def build_player_history_df(bootstrap: dict,
                              max_players: int = None,
                              refresh: bool = False,
                              fixtures_df: pd.DataFrame | None = None,
                              warnings: list | None = None) -> pd.DataFrame:
    """
    Returns player history DataFrame with all engineered features. warnings: what FPL's answers lacked is
    appended to it, in plain words (_history_warnings).

    Cache logic:
      1. --refresh, no cache, missing v5 columns, a cache from an earlier season, or a last full
         fetch older than FULL_REFRESH_DAYS: fetch everyone
      2. Otherwise refetch only the clubs with a newly counted fixture (finished_provisional or
         finished: fpl_season.counted_fixture_ids), once more when FPL marks a fixture fetched while
         provisional finished (the meta's record, META_FETCHED), new players, and players whose last
         fetch failed or left a match out (META_AGAIN), see update_history_incremental; the rest keeps
         its cached rows with today's static fields. Either way only the rows of counted fixtures are
         kept (never a match still in play).
    """
    check_cache_staleness(CACHE_FILE, CACHE_MAX_AGE_DAYS)
    current_gw = fetch_current_gw(bootstrap)
    failed: list = []
    left_out: dict = {}
    warnings = [] if warnings is None else warnings

    if not refresh and os.path.exists(CACHE_FILE):
        cached_df = pd.read_csv(CACHE_FILE)
        last_full = _last_full_fetch()
        missing_v5 = [c for c in _V5_REQUIRED_COLS if c not in cached_df.columns]
        if missing_v5:
            log.info(f"♻️  Cache missing v5 columns {missing_v5} — refreshing...")
        elif not _cache_from_this_season(cached_df, bootstrap):
            log.info("♻️  Cache is from an earlier season — refreshing...")
        elif last_full is None or pd.Timestamp.now(tz="UTC") - last_full > pd.Timedelta(days=FULL_REFRESH_DAYS):
            log.info(f"♻️  Last full fetch {last_full} is over {FULL_REFRESH_DAYS} days old — refreshing everyone...")
        else:
            meta = _read_meta()
            fetched = _fetched_fixtures(meta.get(META_FETCHED), cached_df, fixtures_df)
            df, n = update_history_incremental(cached_df, bootstrap, fixtures_df, fetched,
                                               meta.get(META_AGAIN) or (), failed, left_out)
            if n:
                df.to_csv(CACHE_FILE, index=False)
                _note_fetched(fixtures_df, fetched, _fixtures_due(fixtures_df, fetched))
                _write_meta(**{META_AGAIN: sorted({*failed, *left_out})})
            warnings += _history_warnings(bootstrap, failed, left_out)
            log.info(f"💾 Incremental update (GW{current_gw}): fetched {n} players, {len(df)} rows")
            return df
    else:
        log.info(
            "🔄 --refresh flag set." if refresh
            else "📡 No cache found — fetching from API..."
        )

    df = _fetch_fresh_history(bootstrap, max_players, failed=failed, fixtures_df=fixtures_df, left_out=left_out)
    if (failed or left_out) and os.path.exists(CACHE_FILE):
        # keep the cached rows that weren't fetched whole (same season only)
        try:
            cached_df = pd.read_csv(CACHE_FILE)
            if _cache_from_this_season(cached_df, bootstrap):
                everyone = {p["id"] for p in bootstrap["elements"]}
                df = _with_saved_rows(df, cached_df, bootstrap, fixtures_df, everyone, failed, left_out)
                df = df.sort_values(["player_id", "round"]).reset_index(drop=True)
                log.info(f"Kept cached rows for {len({*failed, *left_out})} players not fetched whole")
        except Exception as exc:
            log.warning(f"Could not keep cached rows for failed fetches: {exc}")
    _check_regulars(bootstrap, df, failed)
    warnings += _history_warnings(bootstrap, failed, left_out)
    df = _counted_rows(df, fixtures_df)
    df.to_csv(CACHE_FILE, index=False)
    _mark_full_fetch()
    _write_meta(**{META_AGAIN: sorted({*failed, *left_out})})
    if _has_fixtures(fixtures_df):
        _note_fetched(fixtures_df, {}, counted_fixture_ids(fixtures_df))   # everyone fetched: a fresh record
    log.info(f"💾 Cached → {CACHE_FILE}")
    return df

# ─────────────────────────────────────────
# 6. POSITION-SPECIFIC FEATURE SETS
# ─────────────────────────────────────────

def next_gw_form_features(p_hist: pd.DataFrame, now_cost: float | None = None) -> dict:
    """
    Form features for the player's NEXT gameweek, computed with exactly the
    training formulas (shift-then-roll) as if a new row were appended after the
    last played GW. So they include the latest match.

    The previous inference read the last row's own features, which are shifted
    and therefore stop one GW short: GW16 projections ignored GW15. A walk-forward
    check over GW4-15 (docs/MODEL_CHECK.md) found the corrected features better
    for every position.
    """
    h = p_hist.sort_values("round")
    num = lambda c: pd.to_numeric(h[c], errors="coerce").fillna(0.0) if c in h.columns \
        else pd.Series(0.0, index=h.index)
    tail_mean = lambda c, w: float(num(c).tail(w).mean()) if len(h) else 0.0
    ewm_last = lambda c, span: float(num(c).ewm(span=span, adjust=False).mean().iloc[-1]) if len(h) else 0.0
    mins3, pts3 = tail_mean("minutes", 3), tail_mean("total_points", 3)
    last_value = float(num("value").iloc[-1]) if "value" in h.columns and len(h) else None
    return {
        "roll3_pts": tail_mean("total_points", 3), "roll5_pts": tail_mean("total_points", 5),
        "roll3_mins": mins3,
        "roll3_goals": tail_mean("goals_scored", 3), "roll3_assists": tail_mean("assists", 3),
        "roll3_clean": tail_mean("clean_sheets", 3), "roll3_bonus": tail_mean("bonus", 3),
        "roll3_threat": tail_mean("threat", 3), "roll3_creativity": tail_mean("creativity", 3),
        "roll3_influence": tail_mean("influence", 3), "roll3_saves": tail_mean("saves", 3),
        "roll3_yellows": tail_mean("yellow_cards", 3),
        "ewm3_pts": ewm_last("total_points", 3), "ewm5_pts": ewm_last("total_points", 5),
        "ewm3_mins": ewm_last("minutes", 3), "ewm3_goals": ewm_last("goals_scored", 3),
        "ewm3_assists": ewm_last("assists", 3), "ewm3_threat": ewm_last("threat", 3),
        "ewm3_creativity": ewm_last("creativity", 3),
        "games_played": float((num("minutes") > 0).astype(int).tail(5).sum()),
        "home_ratio": float(num("was_home").tail(5).mean()) if len(h) else 0.5,
        "pts_per_90": (pts3 / mins3 * 90) if mins3 > 0 else 0.0,
        # Training uses value.diff() (price change into that GW, in £0.1m units).
        "price_change": (float(now_cost) - last_value) if (now_cost is not None and last_value is not None) else 0.0,
    }


FEATURES_COMMON = [
    # ── Rolling (equal-weight) form ───────────────────────────────
    "roll3_pts",
    "roll5_pts",
    "roll3_mins",
    # ── EWMA (recency-weighted) form ──────────────────────────────
    "ewm3_pts",
    "ewm5_pts",
    "ewm3_mins",
    # ── Derived / efficiency ─────────────────────────────────────
    "pts_per_90",
    "roll3_bonus",
    "roll3_influence",
    # ── Fixture context ───────────────────────────────────────────
    "is_home",
    "opponent_encoded",
    "opp_strength",
    "difficulty",
    # ── Player meta ──────────────────────────────────────────────
    "price",
    "games_played",
    "home_ratio",
    "price_change",
    "gw_number",
    # NOTE: selected_pct (ownership %) intentionally excluded from training
    # features. FPL API only exposes current-week ownership — using it during
    # training would assign today's value to all historical GW rows, leaking
    # future data into the past. It IS used at inference time in
    # build_current_features because at that point "current" is correct.
]

FEATURES_GK = FEATURES_COMMON + [
    "roll3_saves",
    "roll3_clean",
]

FEATURES_DEF = FEATURES_COMMON + [
    "roll3_clean",
    "roll3_goals",
    "roll3_assists",
    "roll3_yellows",
]

FEATURES_MID = FEATURES_COMMON + [
    "roll3_goals",     "ewm3_goals",
    "roll3_assists",   "ewm3_assists",
    "roll3_threat",    "ewm3_threat",
    "roll3_creativity","ewm3_creativity",
    "roll3_clean",
]

FEATURES_FWD = FEATURES_COMMON + [
    "roll3_goals",     "ewm3_goals",
    "roll3_assists",   "ewm3_assists",
    "roll3_threat",    "ewm3_threat",
    "roll3_creativity","ewm3_creativity",
]

POSITION_FEATURE_MAP = {
    "Goalkeeper": FEATURES_GK,
    "Defender":   FEATURES_DEF,
    "Midfielder": FEATURES_MID,
    "Forward":    FEATURES_FWD,
}

# Stable ordered union — downstream phases use this for pkl compatibility
_seen = set()
FEATURE_COLS = []
for _f in (FEATURES_GK + FEATURES_DEF + FEATURES_MID + FEATURES_FWD):
    if _f not in _seen:
        FEATURE_COLS.append(_f)
        _seen.add(_f)

# ─────────────────────────────────────────
# 7. PREPARE FEATURES (TEMPORAL + CV)
# ─────────────────────────────────────────

def prepare_features_for_position(df: pd.DataFrame, position: str) -> tuple | None:
    """
    Prepare features for a specific position with:
      - Temporal train/test split (no data leakage)
      - 3-fold TimeSeriesSplit CV for reliable metric estimation

    Returns:
      X_train, X_test, y_train, y_test, feature_cols, cv_rmse, cv_r2
    """
    feature_cols = POSITION_FEATURE_MAP[position]
    pos_df       = df[df["position"] == position].copy()

    for col in feature_cols:
        if col not in pos_df.columns:
            pos_df[col] = 0.0

    pos_df[feature_cols] = pos_df[feature_cols].fillna(0)
    pos_df = pos_df.dropna(subset=["target", "gw_number"]).copy()
    pos_df = pos_df[pos_df["roll3_pts"].notna()].copy()
    pos_df = pos_df.sort_values("gw_number").reset_index(drop=True)

    max_gw   = int(pos_df["gw_number"].max())
    train_df = pos_df[
        (pos_df["gw_number"] >= max_gw - ROLLING_TRAIN_WINDOW)
        & (pos_df["gw_number"] <= max_gw - 1)
    ]
    test_df  = pos_df[pos_df["gw_number"] == max_gw]

    if len(train_df) < 50 or len(test_df) < 10:
        log.warning(
            f"Not enough data for temporal split ({position}); skipping this position "
            f"(train={len(train_df)}, test={len(test_df)})."
        )
        return None

    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import mean_squared_error, r2_score

    # 3-fold TimeSeriesSplit CV on training window only
    cv_rmse_scores, cv_r2_scores = [], []
    tscv  = TimeSeriesSplit(n_splits=3)
    X_cv  = train_df[feature_cols].values
    y_cv  = train_df["target"].values

    for tr_idx, va_idx in tscv.split(X_cv):
        if len(tr_idx) < 10 or len(va_idx) < 5:
            continue
        _m = _new_regressor("mean")
        _fit_regressor(_m, X_cv[tr_idx], y_cv[tr_idx], X_cv[va_idx], y_cv[va_idx])
        _preds = np.clip(_m.predict(X_cv[va_idx]), 0, None)
        cv_rmse_scores.append(np.sqrt(mean_squared_error(y_cv[va_idx], _preds)))
        cv_r2_scores.append(r2_score(y_cv[va_idx], _preds))

    cv_rmse = float(np.mean(cv_rmse_scores)) if cv_rmse_scores else None
    cv_r2   = float(np.mean(cv_r2_scores))   if cv_r2_scores   else None

    return (
        train_df[feature_cols],
        test_df[feature_cols],
        train_df["target"],
        test_df["target"],
        feature_cols,
        cv_rmse,
        cv_r2,
    )

# ─────────────────────────────────────────
# 8. MULTI-OUTPUT COMPONENT MODELS
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# 9. PRICE RISE/FALL PREDICTION MODEL
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# 10. TRAIN POSITION MODELS
#     XGBoost + Quantile Regression + SHAP
# ─────────────────────────────────────────

def train_models(df: pd.DataFrame) -> dict:
    """
    One XGBoost model per position for predicted_pts, with a held-out last GW (rmse, r2, a naive
    roll3_pts baseline) and 3-fold time-series CV (cv_rmse, cv_r2; cv_degraded when CV R^2 < 0).
    Returns {position: {"model", "features", "rmse", "r2", "cv_rmse", "cv_r2",
    "naive_baseline_rmse", "beats_baseline", "cv_degraded"}}.
    """
    from sklearn.metrics import mean_squared_error, r2_score

    models: dict     = {}
    all_metrics: dict = {}
    if df is None or df.empty or not {"position", "target", "gw_number"} <= set(df.columns):
        log.warning("No match history yet (season start): the old model isn't trained; v2's priors cover it.")
        return models

    for position in ["Goalkeeper", "Defender", "Midfielder", "Forward"]:
        log.info(f"  Training {position} model...")

        split = prepare_features_for_position(df, position)
        if split is None:
            log.warning(f"  Not enough temporal data for {position}, skipping.")
            continue
        X_train, X_test, y_train, y_test, feature_cols, cv_rmse, cv_r2 = split

        if len(X_train) < 10:
            log.warning(f"  Not enough data for {position}, skipping.")
            continue

        # ── Median model (primary prediction) ─────────────────────
        # early_stopping_rounds guards against overfitting on small
        # position datasets (especially GK/FWD with ~100-150 rows).
        model = _new_regressor("mean")
        _fit_regressor(model, X_train, y_train, X_test, y_test)

        y_pred = np.clip(model.predict(X_test), 0, None)
        rmse   = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        r2     = float(r2_score(y_test, y_pred))
        # Naive baseline: rolling 3-game average points (already shifted, no leakage).
        naive_pred = np.clip(
            pd.to_numeric(X_test.get("roll3_pts", 0.0), errors="coerce").fillna(0.0).values,
            0,
            None,
        )
        naive_baseline_rmse = float(np.sqrt(mean_squared_error(y_test, naive_pred)))
        beats_baseline = bool(rmse < naive_baseline_rmse)

        cv_str = (f"  CV-RMSE={cv_rmse:.3f}  CV-R\xc2\xb2={cv_r2:.3f}"
                  if cv_rmse is not None else "")
        log.info(
            f"  {position}: RMSE={rmse:.3f}  R\xc2\xb2={r2:.3f}{cv_str}  "
            f"(train={len(X_train)}, test={len(X_test)})"
        )

        # cv_degraded: model performs worse than predicting the mean on CV folds.
        # A negative CV R² means the model has not learned a reliable generalised
        # signal — its cross-validated performance is worse than a flat mean
        # predictor. This does NOT automatically discard the model (it may still
        # beat the naive roll3_pts baseline on the single held-out test split),
        # but it flags that predictions for this position are structurally weak
        # and will be blended 60/40 with the naive roll3_pts baseline inside
        # build_current_features to suppress overconfident outputs.
        cv_degraded = bool(cv_r2 is not None and cv_r2 < 0.0)
        if cv_degraded:
            log.warning(
                f"  *** CV DEGRADED — {position} CV R2 = {cv_r2:.3f} (NEGATIVE). "
                f"Model generalises worse than a mean predictor in cross-validation. "
                f"Predictions will be blended 60%% model / 40%% naive roll3_pts "
                f"in build_current_features. Consider reviewing features or "
                f"expanding training data for this position. ***"
            )

        models[position] = {
            "model":             model,
            "features":          feature_cols,
            "rmse":              rmse,
            "r2":                r2,
            "cv_rmse":           cv_rmse,
            "cv_r2":             cv_r2,
            "naive_baseline_rmse": naive_baseline_rmse,
            "beats_baseline":    beats_baseline,
            # cv_degraded=True when CV R² < 0: model generalises worse than
            # a mean predictor. Predictions will be blended with roll3_pts
            # baseline in build_current_features when this flag is set.
            "cv_degraded":       cv_degraded,
        }

        all_metrics[position] = {
            "rmse":              rmse,
            "r2":                r2,
            "cv_rmse":           cv_rmse,
            "cv_r2":             cv_r2,
            "naive_baseline_rmse": naive_baseline_rmse,
            "beats_baseline":    beats_baseline,
            "cv_degraded":       cv_degraded,
            "train_size":        len(X_train),
            "test_size":         len(X_test),
        }

    return models



# ─────────────────────────────────────────
# 11. xMINS PROBABILITY WEIGHTING
# ─────────────────────────────────────────

def compute_expected_pts(pred_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute expected_pts = predicted_pts × P(player plays meaningfully).

    This addresses rotation risk — the single biggest gap in naive FPL models.
    A player predicted 8pts but who only plays 60min half the time is worth
    less than a player predicted 7pts who always starts.

    P(plays effectively) = P(fit) × P(plays substantial minutes | fit)
    where:
      P(fit)                = chance_of_playing / 100
      P(substantial mins)   = smoothly mapped from roll3_mins
                              (90 min avg → 1.0, 45 min avg → 0.55, 0 → 0)

    Also adds p_plays_full (raw minutes probability) for display.
    """
    chance_norm = pred_df["chance_of_playing"].clip(0, 100) / 100.0

    # Smooth sigmoid-like mapping from recent avg minutes to probability
    # roll3_mins=90 → p_full≈1.0 | =60 → ≈0.72 | =30 → ≈0.22 | =0 → 0.0
    roll_mins   = pred_df["roll3_mins"].clip(0, 90)
    p_full      = (roll_mins / 90.0) ** 0.7   # slight concave — penalises low mins hard

    # Combined: must be fit AND play meaningfully
    p_effective = chance_norm * (0.30 + 0.70 * p_full)

    pred_df = pred_df.copy()
    pred_df["p_plays_full"] = p_full.round(3)
    pred_df["expected_pts"] = (pred_df["predicted_pts"] * p_effective).round(2)

    return pred_df

# ─────────────────────────────────────────
# 12. BUILD NEXT-GW FEATURE VECTORS
# ─────────────────────────────────────────

def build_current_features(bootstrap: dict,
                             fixtures_df: pd.DataFrame,
                             history_df: pd.DataFrame,
                             models,
                             current_gw: int,
                             my_player_ids: list = None,
                             pos_enc=None,       # legacy — ignored
                             opp_enc=None) -> pd.DataFrame:
    """
    Build feature vectors for all players for the NEXT gameweek.

    v5 additions:
    - EWMA features populated from history
    - selected_pct (ownership) from bootstrap snapshot
    - transfers_in_event / transfers_out_event as info columns
    - expected_pts via xMins weighting
    - Backward compatible with old pkl/phase call signatures
    """
    if my_player_ids is None:
        my_player_ids = []

    if not isinstance(models, dict):
        models = {}

    players_raw = bootstrap["elements"]
    teams_df    = pd.DataFrame(bootstrap["teams"])
    pos_df_raw  = pd.DataFrame(bootstrap["element_types"])
    team_map    = teams_df.set_index("id")["name"].to_dict()
    pos_map     = pos_df_raw.set_index("id")["singular_name"].to_dict()

    next_gw = current_gw + 1

    # Build fixture map: team_id -> list of fixture dicts for next GW
    next_fixture_map: dict = {}
    for _, row in fixtures_df[fixtures_df["event"] == next_gw].iterrows():
        for team, opp, diff, home in [
            (row["team_h"], row["team_a"], row["team_h_difficulty"], True),
            (row["team_a"], row["team_h"], row["team_a_difficulty"], False),
        ]:
            if team not in next_fixture_map:
                next_fixture_map[team] = []
            next_fixture_map[team].append({
                "difficulty":    diff,
                "is_home":       int(home),
                "opponent_team": opp,
            })

    opp_strength_map = build_opponent_strength_map(history_df)
    has_hist_cols = {"player_id", "round"} <= set(history_df.columns)

    rows = []
    for player in players_raw:
        pid    = player["id"]
        status = player.get("status", "a")
        chance = player.get("chance_of_playing_next_round")

        in_squad = pid in my_player_ids

        # Transfer candidates filtered by injury/chance; own squad always included
        if not in_squad:
            if status not in ("a", "d"):
                continue
            if chance is not None and chance < MIN_CHANCE_OF_PLAYING:
                continue

        # A player with no history yet (pre-season, a January signing) stays in: v2's priors cover
        # him; the old model has nothing to go on (has_history False, predicted_pts 0 below).
        p_hist = (history_df[history_df["player_id"] == pid].sort_values("round")
                  if has_hist_cols else history_df.head(0))
        nf = next_gw_form_features(p_hist, now_cost=player.get("now_cost")) if not p_hist.empty else {}

        pos_name  = pos_map.get(player["element_type"], "Unknown")
        team_name = team_map.get(player["team"], "Unknown")
        price     = player["now_cost"] / 10

        # Current-GW ownership and transfer momentum
        selected_pct        = float(
            str(player.get("selected_by_percent", "0") or "0").replace(",", "")
        )
        transfers_in_event  = int(player.get("transfers_in_event",  0) or 0)
        transfers_out_event = int(player.get("transfers_out_event", 0) or 0)

        fixtures_next = next_fixture_map.get(player["team"], [])
        is_blank      = len(fixtures_next) == 0
        is_double     = len(fixtures_next) >= 2

        if is_blank:
            fixture = {"difficulty": 5, "is_home": 0, "opponent_team": -1}
        elif is_double:
            avg_diff = np.mean([f["difficulty"] for f in fixtures_next])
            fixture  = {
                "difficulty":    round(avg_diff, 1),
                "is_home":       fixtures_next[0]["is_home"],
                "opponent_team": fixtures_next[0]["opponent_team"],
            }
        else:
            fixture = fixtures_next[0]

        # Map keys are ints (opponent_team ids); the old str() lookup always missed -> 1.0.
        opp_strength = opp_strength_map.get(int(fixture["opponent_team"]), 1.0)
        opp_encoded  = encode_opponent(fixture["opponent_team"])

        rows.append({
            # ── Identity ──────────────────────────────────────────
            "player_id":           pid,
            "player_name":         f"{player['first_name']} {player['second_name']}",
            "position":            pos_name,
            "team_name":           team_name,
            "price":               price,
            "team_id":             player["team"],
            "player_status":       status,
            "chance_of_playing":   chance if chance is not None else 100,
            "has_history":         not p_hist.empty,
            # ── Fixture ───────────────────────────────────────────
            "is_blank":            is_blank,
            "is_double":           is_double,
            "n_fixtures":          len(fixtures_next),
            "is_home":             fixture["is_home"],
            "opponent_encoded":    opp_encoded,
            "opp_strength":        opp_strength,
            "difficulty":          fixture["difficulty"],
            # ── Rolling form features ─────────────────────────────
            "roll3_pts":           nf.get("roll3_pts",        0) or 0,
            "roll5_pts":           nf.get("roll5_pts",        0) or 0,
            "roll3_mins":          nf.get("roll3_mins",       0) or 0,
            "pts_per_90":          nf.get("pts_per_90",       0) or 0,
            "roll3_goals":         nf.get("roll3_goals",      0) or 0,
            "roll3_assists":       nf.get("roll3_assists",     0) or 0,
            "roll3_clean":         nf.get("roll3_clean",       0) or 0,
            "roll3_bonus":         nf.get("roll3_bonus",       0) or 0,
            "roll3_threat":        nf.get("roll3_threat",      0) or 0,
            "roll3_creativity":    nf.get("roll3_creativity",  0) or 0,
            "roll3_influence":     nf.get("roll3_influence",   0) or 0,
            "roll3_saves":         nf.get("roll3_saves",       0) or 0,
            "roll3_yellows":       nf.get("roll3_yellows",     0) or 0,
            # ── EWMA form features ────────────────────────────────
            "ewm3_pts":            nf.get("ewm3_pts",         0) or 0,
            "ewm5_pts":            nf.get("ewm5_pts",         0) or 0,
            "ewm3_mins":           nf.get("ewm3_mins",        0) or 0,
            "ewm3_goals":          nf.get("ewm3_goals",       0) or 0,
            "ewm3_assists":        nf.get("ewm3_assists",      0) or 0,
            "ewm3_threat":         nf.get("ewm3_threat",       0) or 0,
            "ewm3_creativity":     nf.get("ewm3_creativity",   0) or 0,
            # ── Derived / meta ────────────────────────────────────
            "games_played":        nf.get("games_played",      0) or 0,
            "home_ratio":          nf.get("home_ratio",       0.5) or 0.5,
            "price_change":        nf.get("price_change",      0) or 0,
            "gw_number":           current_gw + 1,
            "selected_pct":        selected_pct,
            # ── Transfer momentum (info columns, not model features)
            "transfers_in_event":  transfers_in_event,
            "transfers_out_event": transfers_out_event,
        })

    pred_df = pd.DataFrame(rows)
    if pred_df.empty:
        return pred_df

    # ── Main predictions (median model) ───────────────────────────
    # NOTE: compute_expected_pts is intentionally NOT called here.
    # It is called once in run_pipeline after the 60/40 blend so that
    # expected_pts reflects the final blended predicted_pts, not the
    # raw direct-model output. Calling it here would be wasted compute
    # and would be immediately overwritten.
    pred_df["predicted_pts"] = 0.0

    for position, model_info in models.items():
        median_model = model_info["model"]
        feature_cols = model_info["features"]
        mask         = pred_df["position"] == position
        # cv_degraded=True: model CV R² < 0 — generalises worse than a mean
        # predictor. We blend 60% model / 40% naive roll3_pts to temper
        # overconfident outputs while still allowing the model to contribute.
        cv_degraded  = bool(model_info.get("cv_degraded", False))

        if mask.sum() == 0:
            continue

        pos_rows = pred_df[mask].copy()
        for col in feature_cols:
            if col not in pos_rows.columns:
                pos_rows[col] = 0.0
        X = pos_rows[feature_cols].fillna(0)

        blank_mask  = pos_rows["is_blank"].values
        double_mask = pos_rows["is_double"].values

        # Median
        preds = np.clip(median_model.predict(X), 0, None)

        # If this position's model has poor CV generalisation, blend with the
        # naive roll3_pts baseline. The naive baseline is already shift(1) in
        # the training data so it carries no leakage. Blending at 40% suppresses
        # the model's worst overestimates without discarding its signal entirely.
        if cv_degraded:
            naive_pts = np.clip(
                pos_rows["roll3_pts"].fillna(0).values, 0, None
            )
            preds = 0.60 * preds + 0.40 * naive_pts
            log.info(
                f"  [{position}] cv_degraded blend applied: "
                f"60%% model + 40%% roll3_pts naive baseline."
            )

        preds[blank_mask]  = 0.0
        preds[double_mask] *= 2.0
        pred_df.loc[mask, "predicted_pts"] = preds.round(2)

    pred_df.loc[~pred_df["has_history"].astype(bool), "predicted_pts"] = 0.0   # nothing to go on
    return pred_df

# ─────────────────────────────────────────
# 13. TRANSFER SUGGESTIONS
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# 14. FULL PIPELINE
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────

