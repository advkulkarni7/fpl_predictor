"""
FPL AI Assistant -- Phase 1: Deep ML Model (v5)
===============================================
Improvements over v4:

  HIGH IMPACT -- ALGORITHMIC:
  1. EWMA Form Features -- shift(1).ewm(span=N) replaces equal-weight rolling.
     Recent GWs carry more predictive weight. Added for pts, mins, goals,
     assists, threat, creativity. Both EWMA and rolling kept so the model
     can choose which carries more signal.
  2. Expected Minutes (xMins) Probability Weighting -- predicted_pts is now
     adjusted by P(player plays meaningfully), combining chance_of_playing
     and rolling average minutes to penalise rotation risks. Stored as
     expected_pts alongside raw predicted_pts.
  3. XGBoost Quantile Regression -- each position now trains THREE models:
       - Median model  (objective=squarederror)   -> predicted_pts
       - Q10 floor     (quantile_alpha=0.10)       -> pts_low
       - Q90 ceiling   (quantile_alpha=0.90)       -> pts_high
     This gives confidence intervals: "Salah: 6.2 pts | range 2.8-13.1"

  MEDIUM IMPACT -- FEATURE ENGINEERING:
  4. Transfer Momentum -- transfers_in_event / transfers_out_event added as
     info columns to pred_df (crowd-intelligence context). Not model features
     since per-GW historical data isn't available from FPL element-summary.
  5. Ownership -- selected_by_percent (selected_pct) used as inference column
     in build_current_features only. NOT a training feature anywhere:
       - Main models: excluded from FEATURE_COLS (always was).
       - Price model: excluded from PRICE_FEATURES (fix v5.1 -- previously
         included, causing data leakage: all historical GW rows for a player
         were stamped with today's ownership, training the price model to
         predict past price changes from future ownership data).
     At inference time selected_pct is valid because pred_df is built from
     today's bootstrap snapshot.

  ROBUSTNESS:
  6. Incremental Cache -- checks if cache already covers current_gw before
     hitting the API. Also detects missing v5 columns and forces refresh.
  7. Model Versioning -- saves fpl_model_gw{N}.pkl alongside fpl_model.pkl
     so you can compare week-over-week model quality without overwriting.
  8. CV Degradation Detection + Naive Blend (fix v5.1) -- train_models() now
     computes cv_degraded=True when a position's CV R^2 < 0, meaning the
     model generalises worse than a mean predictor on cross-validation folds.
     When cv_degraded=True, build_current_features blends predictions at
     60% model / 40% naive roll3_pts baseline to suppress overconfident
     outputs. A WARNING is emitted at training time. The model is NOT
     discarded (it may still beat roll3_pts on the single test split),
     but its outputs are conservatively tempered.

  EXTENDED MODELLING:
  9. Multi-Output Component Models -- separate XGBoost models predict each
     FPL scoring component (goals, assists, clean_sheets, bonus) per position.
     Components converted to FPL pts using official scoring rules. Stored as
     pred_goals, pred_assists, pred_clean, pred_bonus, pts_from_components.
     Final predicted_pts = blend of direct model (60%) + components (40%).
  10. Price Rise/Fall Prediction -- standalone XGBoost model trained to predict
     next-GW price change from form, transfers, current price.
     Output: predicted_price_change column in pred_df.
     NOTE: selected_pct removed from PRICE_FEATURES in v5.1 (data leakage fix).

  BACKWARD COMPATIBILITY:
  - Model dict keys rmse, r2, model, features all preserved
  - cv_degraded key added to model dict (new in v5.1; False if absent = safe default)
  - train_model() wrapper untouched -- Phases 2/3/4 unaffected
  - build_current_features() signature unchanged

Run normally (uses cache):
  python fpl_phase1_model.py

Force fresh API fetch:
  python fpl_phase1_model.py --refresh
"""

import os
import sys
import json
import logging
import requests
import pandas as pd
import numpy as np
import pickle
import time
import hashlib
from datetime import datetime, timedelta
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import GradientBoostingRegressor

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except Exception:
    xgb = None
    HAS_XGBOOST = False

try:
    import shap
    HAS_SHAP = True
except Exception:
    shap = None
    HAS_SHAP = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except Exception:
    matplotlib = None
    plt = None
    HAS_MATPLOTLIB = False

# ─────────────────────────────────────────
# 0. CONFIG + LOGGING
# ─────────────────────────────────────────

try:
    from config import (
        TEAM_ID, CACHE_FILE, CACHE_MAX_AGE_DAYS,
        ROLLING_TRAIN_WINDOW, RANDOM_STATE,
        MIN_CHANCE_OF_PLAYING, LOG_FILE
    )
except ImportError:
    TEAM_ID                = 9179961
    CACHE_FILE             = "player_history_cache.csv"
    CACHE_MAX_AGE_DAYS     = 7
    ROLLING_TRAIN_WINDOW   = 10
    RANDOM_STATE           = 42
    MIN_CHANCE_OF_PLAYING  = 75
    LOG_FILE               = "fpl_assistant.log"

# Blend weight for component model vs direct model predictions.
# 0.40 = 60% direct XGBoost, 40% component (goals+assists+clean+bonus) model.
# Increase toward 1.0 if component model RMSE improves relative to direct model.
try:
    from config import COMPONENT_BLEND_WEIGHT
except ImportError:
    COMPONENT_BLEND_WEIGHT = 0.40

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(
            open(sys.stdout.fileno(), mode='w', encoding='utf-8', closefd=False)
        ),
        logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8"),
    ]
)
log = logging.getLogger(__name__)

BASE_URL = "https://fantasy.premierleague.com/api"
API_TIMEOUT_SECONDS = 15
API_REQUEST_RETRIES = 2
API_RETRY_BACKOFF_SECONDS = 1.5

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
        except Exception:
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
            response = requests.get(url, timeout=timeout)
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

def _new_regressor(kind: str = "mean"):
    """
    Unified regressor factory.
    Uses XGBoost when available; otherwise falls back to sklearn GBDT variants.
    """
    if HAS_XGBOOST:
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
    if HAS_XGBOOST:
        # XGBoost raises if early stopping is enabled without a validation set.
        # Fallback: disable early stopping and fit on train only.
        if has_valid_eval:
            model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
        else:
            try:
                model.set_params(early_stopping_rounds=None)
            except Exception:
                pass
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
    error; None if the request still fails, so a failed fetch isn't mistaken for no matches."""
    for attempt in range(retries + 1):
        try:
            payload = _request_json(
                f"{BASE_URL}/element-summary/{player_id}/",
                label=f"element-summary/{player_id}",
                timeout=API_TIMEOUT_SECONDS,
                retries=0,
            )
            return payload.get("history", [])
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
    """Picks for your FPL team in the given gameweek."""
    return _request_json(
        f"{BASE_URL}/entry/{team_id}/event/{current_gw}/picks/",
        label=f"entry/{team_id}/event/{current_gw}/picks",
    )


MAX_FREE_TRANSFERS = 5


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


def fetch_transfer_info(team_id: int, current_gw: int) -> dict:
    """Bank balance and transfer status. Bank is a deadline snapshot."""
    try:
        payload_json = _request_json(
            f"{BASE_URL}/entry/{team_id}/history/",
            label=f"entry/{team_id}/history",
        )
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

        payload = {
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
            "chips_played": payload_json.get("chips", []) or [],
            "first_event": int((payload_json.get("current") or [{"event": 1}])[0]["event"]),
            "hit_costs": {int(r["event"]): int(r.get("event_transfers_cost") or 0)
                          for r in payload_json.get("current", []) or [] if r.get("event") is not None},
        }
        return payload
    except Exception as e:
        log.warning(f"Could not fetch transfer info: {e}")
        return {
            "bank_balance":    0.0,
            "transfers_made":  0,
            "transfer_status": "Unknown (defaulting to 1 free transfer)",
            "free_transfers_est": 1,
            "value_history":   [],
            "chips_played":    [],
            "first_event":     1,
            "hit_costs":       {},
        }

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
        sell = now if now <= buy else buy + (now - buy) // 2
        out[int(pid)] = {"purchase": buy / 10, "now": now / 10, "sell": sell / 10, "exact": exact}
    return out


def fetch_transfers(team_id: int) -> list:
    """All of the team's transfers this season (entry/{id}/transfers/)."""
    return _request_json(f"{BASE_URL}/entry/{team_id}/transfers/", label=f"entry/{team_id}/transfers")


def fetch_gw_points(gw: int) -> dict:
    """Points of every player in one GW (event/{gw}/live/): {player_id: total_points}."""
    data = _request_json(f"{BASE_URL}/event/{gw}/live/", label=f"event/{gw}/live")
    return {int(e["id"]): int(e["stats"]["total_points"]) for e in data.get("elements", [])}


def score_transfers(transfers: list, chips_played: list, gw_points: dict, last_finished_gw: int) -> list:
    """
    How each real transfer turned out: points of the player in minus the player out, in the GW of
    the transfer and over that GW plus the next two. Free Hit transfers are skipped (that squad
    reverts); Wildcard transfers count and are marked.

    gw_points: {gw: {player_id: points}} for finished GWs.
    Returns rows {event, player_in, player_out, gain_1gw, gain_3gw (None until GW+2 has finished),
    wildcard}.
    """
    chip_by_gw = {int(c.get("event") or 0): c.get("name") for c in chips_played or []}
    rows = []
    for t in sorted(transfers or [], key=lambda t: (int(t.get("event") or 0), str(t.get("time", "")))):
        gw = int(t.get("event") or 0)
        if gw < 1 or gw > last_finished_gw or chip_by_gw.get(gw) == "freehit":
            continue
        pin, pout = int(t["element_in"]), int(t["element_out"])
        diff = lambda g: gw_points.get(g, {}).get(pin, 0) - gw_points.get(g, {}).get(pout, 0)
        rows.append({
            "event": gw, "player_in": pin, "player_out": pout,
            "gain_1gw": diff(gw),
            "gain_3gw": sum(diff(g) for g in range(gw, gw + 3)) if gw + 2 <= last_finished_gw else None,
            "wildcard": chip_by_gw.get(gw) == "wildcard",
        })
    return rows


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

GOAL_PTS = {
    "Goalkeeper": 6,
    "Defender":   6,
    "Midfielder": 5,
    "Forward":    4,
}
ASSIST_PTS       = 3    # same for all positions
CLEAN_PTS = {
    "Goalkeeper": 4,
    "Defender":   4,
    "Midfielder": 1,
    "Forward":    0,
}
MINS_PTS_FULL    = 2    # 60+ minutes played
MINS_PTS_PART    = 1    # 1–59 minutes played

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


class HistoryFetchError(RuntimeError):
    """Too many per-player history fetches failed: stop rather than publish data with gaps."""


def _fetch_fresh_history(bootstrap: dict,
                          max_players: int = None, only_ids: set | None = None,
                          backfill: bool = True, failed: list | None = None) -> pd.DataFrame:
    """
    Fetches GW-by-GW history for ALL players.

    Players whose fetch fails are left out and their ids appended to `failed` (the callers keep
    their cached rows); more than MAX_FAILED_FETCHES / MAX_FAILED_SHARE failures raise
    HistoryFetchError.

    v5 additions vs v4:
    - EWMA features (ewm3_*, ewm5_*) alongside rolling features
    - selected_pct (ownership %) as static feature per player
    """
    players_raw = bootstrap["elements"]
    teams_df    = pd.DataFrame(bootstrap["teams"])
    pos_df      = pd.DataFrame(bootstrap["element_types"])

    team_map = teams_df.set_index("id")["name"].to_dict()
    pos_map  = pos_df.set_index("id")["singular_name"].to_dict()

    all_players = players_raw[:max_players] if max_players else players_raw
    if only_ids is not None:
        all_players = [p for p in all_players if p["id"] in only_ids]

    all_rows = []
    failed_ids: list = []
    log.info(f"Fetching history for {len(all_players)} players...")

    for i, player in enumerate(all_players):
        if i % 50 == 0:
            log.info(f"  {i}/{len(all_players)}")

        pid          = player["id"]
        pos_name     = pos_map.get(player["element_type"], "Unknown")
        team_name    = team_map.get(player["team"], "Unknown")
        price        = player["now_cost"] / 10
        status       = player.get("status", "a")
        selected_pct = float(
            str(player.get("selected_by_percent", "0") or "0").replace(",", "")
        )

        history = fetch_player_history(pid, retries=1)
        if history is None:
            failed_ids.append(pid)
            continue
        if not history:
            continue

        df_h = pd.DataFrame(history)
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

        df_h["opp_strength"]     = 1.0  # placeholder, backfilled below
        df_h["opponent_encoded"] = df_h["opponent_team"].apply(encode_opponent)
        df_h["gw_number"]        = df_h["round"]

        # ── Static features ───────────────────────────────────────
        df_h["player_id"]     = pid
        df_h["player_name"]   = f"{player['first_name']} {player['second_name']}"
        df_h["position"]      = pos_name
        df_h["team_name"]     = team_name
        df_h["price"]         = price
        df_h["player_status"] = status
        df_h["is_home"]       = df_h["was_home"].astype(int)
        df_h["target"]        = df_h["total_points"]
        df_h["selected_pct"]  = selected_pct  # ownership % (current snapshot)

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


STATIC_COLS = ("player_name", "position", "team_name", "price", "player_status", "selected_pct")
FULL_REFRESH_DAYS = 7   # refetch everyone if the last full fetch is older than this


def _meta_path() -> str:
    return os.path.splitext(CACHE_FILE)[0] + ".meta.json"


def _last_full_fetch():
    try:
        with open(_meta_path(), encoding="utf-8") as f:
            return pd.Timestamp(json.load(f)["full_fetch_at"])
    except Exception:
        return None


def _mark_full_fetch(now=None):
    now = pd.Timestamp(now or pd.Timestamp.now(tz="UTC"))
    with open(_meta_path(), "w", encoding="utf-8") as f:
        json.dump({"full_fetch_at": now.isoformat()}, f)


def _teams_to_refetch(cached_df: pd.DataFrame, bootstrap: dict, fixtures_df: pd.DataFrame | None) -> set:
    """Clubs whose players must be fetched again: a finished fixture the cache doesn't hold yet, or
    a latest match in a gameweek FPL hasn't marked data_checked (bonus, BPS and defensive points can
    still change until then)."""
    if fixtures_df is None or fixtures_df.empty or "id" not in fixtures_df.columns:
        return set()
    fx = fixtures_df[fixtures_df.get("finished", False) == True].copy()
    have = set(pd.to_numeric(cached_df.get("fixture", pd.Series(dtype=float)), errors="coerce").dropna().astype(int))
    new = fx[~fx["id"].astype(int).isin(have)]
    teams = set(new["team_h"]) | set(new["team_a"])
    checked = {e["id"]: bool(e.get("data_checked")) for e in bootstrap.get("events", [])}
    fx["ko"] = pd.to_datetime(fx["kickoff_time"], errors="coerce", utc=True)
    long = pd.concat([fx[["team_h", "event", "ko"]].rename(columns={"team_h": "team"}),
                      fx[["team_a", "event", "ko"]].rename(columns={"team_a": "team"})])
    latest = long.sort_values("ko").groupby("team").tail(1)
    teams |= {int(t) for t, ev in zip(latest["team"], latest["event"]) if pd.notna(ev) and not checked.get(int(ev), True)}
    return teams


def _refresh_static(df: pd.DataFrame, bootstrap: dict) -> pd.DataFrame:
    """Today's name, position, club, price, status and ownership on cached rows (from bootstrap)."""
    teams = {t["id"]: t["name"] for t in bootstrap["teams"]}
    pos = {t["id"]: t["singular_name"] for t in bootstrap["element_types"]}
    el = {p["id"]: p for p in bootstrap["elements"]}
    out = df[df["player_id"].isin(el)].copy()
    pid = out["player_id"]
    out["player_name"] = pid.map(lambda i: f"{el[i]['first_name']} {el[i]['second_name']}")
    out["position"] = pid.map(lambda i: pos.get(el[i]["element_type"], "Unknown"))
    out["team_name"] = pid.map(lambda i: teams.get(el[i]["team"], "Unknown"))
    out["price"] = pid.map(lambda i: el[i]["now_cost"] / 10)
    out["player_status"] = pid.map(lambda i: el[i].get("status", "a"))
    out["selected_pct"] = pid.map(lambda i: float(str(el[i].get("selected_by_percent", "0") or "0").replace(",", "")))
    return out


def update_history_incremental(cached_df: pd.DataFrame, bootstrap: dict,
                               fixtures_df: pd.DataFrame | None) -> tuple[pd.DataFrame, int]:
    """Refetch the players of the clubs from _teams_to_refetch and players new to the cache; keep
    everyone else's cached rows with today's static fields. Returns (history, players fetched)."""
    teams = _teams_to_refetch(cached_df, bootstrap, fixtures_df)
    cached_ids = set(cached_df["player_id"].unique())
    refetch = {p["id"] for p in bootstrap["elements"] if p["team"] in teams or p["id"] not in cached_ids}
    failed: list = []
    fresh = _fetch_fresh_history(bootstrap, only_ids=refetch, backfill=False, failed=failed) if refetch else pd.DataFrame()
    # A player whose fetch failed keeps his cached rows instead of dropping out of the data.
    keep = _refresh_static(cached_df[~cached_df["player_id"].isin(refetch - set(failed))], bootstrap)
    full = pd.concat([keep, fresh], ignore_index=True)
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


def _cache_is_current(cache_df: pd.DataFrame, current_gw: int) -> bool:
    """True if cache already contains data up to current_gw."""
    if cache_df.empty or "round" not in cache_df.columns:
        return False
    return int(cache_df["round"].max()) >= current_gw


def _latest_history_kickoff(df: pd.DataFrame):
    """Newest kickoff timestamp represented in a history dataframe."""
    if df.empty or "kickoff_time" not in df.columns:
        return None
    kickoff = pd.to_datetime(df["kickoff_time"], errors="coerce", utc=True).dropna()
    if kickoff.empty:
        return None
    return kickoff.max()


def _latest_finished_fixture_kickoff(fixtures_df: pd.DataFrame | None):
    """
    Newest finished fixture kickoff from the live fixtures feed.

    Cache freshness cannot be inferred from GW number alone because new results
    can land throughout the current GW. We treat the cache as stale when its
    newest historical kickoff lags the newest finished fixture kickoff.
    """
    if fixtures_df is None or fixtures_df.empty or "kickoff_time" not in fixtures_df.columns:
        return None

    if "finished" in fixtures_df.columns:
        finished_mask = fixtures_df["finished"] == True
    elif "finished_provisional" in fixtures_df.columns:
        finished_mask = fixtures_df["finished_provisional"] == True
    else:
        return None

    kickoff = pd.to_datetime(
        fixtures_df.loc[finished_mask, "kickoff_time"],
        errors="coerce",
        utc=True,
    ).dropna()
    if kickoff.empty:
        return None
    return kickoff.max()


def build_player_history_df(bootstrap: dict,
                              max_players: int = None,
                              refresh: bool = False,
                              fixtures_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Returns player history DataFrame with all engineered features.

    Cache logic:
      1. --refresh, no cache, missing v5 columns, a cache from an earlier season, or a last full
         fetch older than FULL_REFRESH_DAYS: fetch everyone
      2. Otherwise refetch only the clubs with a new finished fixture or a latest gameweek FPL hasn't
         checked yet (and new players), see update_history_incremental; the rest keeps its cached
         rows with today's static fields
    """
    check_cache_staleness(CACHE_FILE, CACHE_MAX_AGE_DAYS)
    current_gw = fetch_current_gw(bootstrap)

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
            df, n = update_history_incremental(cached_df, bootstrap, fixtures_df)
            if n:
                df.to_csv(CACHE_FILE, index=False)
            log.info(f"💾 Incremental update (GW{current_gw}): fetched {n} players, {len(df)} rows")
            return df
    else:
        log.info(
            "🔄 --refresh flag set." if refresh
            else "📡 No cache found — fetching from API..."
        )

    failed: list = []
    df = _fetch_fresh_history(bootstrap, max_players, failed=failed)
    if failed and os.path.exists(CACHE_FILE):
        # keep the cached rows of players whose fetch failed (same season only)
        try:
            cached_df = pd.read_csv(CACHE_FILE)
            if _cache_from_this_season(cached_df, bootstrap):
                old = _refresh_static(cached_df[cached_df["player_id"].isin(failed)], bootstrap)
                df = pd.concat([df, old], ignore_index=True).sort_values(["player_id", "round"]).reset_index(drop=True)
                log.info(f"Kept cached rows for {old['player_id'].nunique()} players whose fetch failed")
        except Exception as exc:
            log.warning(f"Could not keep cached rows for failed fetches: {exc}")
    df.to_csv(CACHE_FILE, index=False)
    _mark_full_fetch()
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

COMPONENT_TARGETS = ["goals_scored", "assists", "clean_sheets", "bonus"]


def _temporal_train_test_split(
    pos_df: pd.DataFrame,
    feature_cols: list,
    target_col: str,
    min_train_rows: int = 30,
    min_test_rows: int = 5,
) -> tuple | None:
    """
    Shared temporal train/test split helper used by both the main position
    models and the component models — ensures consistent split strategy.

    Logic mirrors prepare_features_for_position:
      train = GWs in rolling ROLLING_TRAIN_WINDOW ending at max_gw-1
      test  = most recent GW (held-out)

    Returns None when temporal data is insufficient.
    """
    df = pos_df.sort_values("gw_number").reset_index(drop=True)
    df = df.dropna(subset=[target_col, "gw_number"]).copy()

    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0.0
    df[feature_cols] = df[feature_cols].fillna(0)

    if len(df) < int(min_train_rows + min_test_rows):
        return None

    max_gw   = int(df["gw_number"].max())
    train_df = df[
        (df["gw_number"] >= max_gw - ROLLING_TRAIN_WINDOW)
        & (df["gw_number"] <= max_gw - 1)
    ]
    test_df  = df[df["gw_number"] == max_gw]

    if len(train_df) < int(min_train_rows) or len(test_df) < int(min_test_rows):
        return None

    return (
        train_df[feature_cols],
        test_df[feature_cols],
        train_df[target_col],
        test_df[target_col],
    )


def train_component_models(df: pd.DataFrame) -> dict:
    """
    Train per-position XGBoost models for each FPL scoring component.
    Separate models let us explain WHERE predicted points come from.

    Uses the same temporal train/test split strategy as the main models
    via _temporal_train_test_split — consistent, no leakage.

    Returns:
      {
        "Forward": {
          "goals_scored": XGBRegressor,
          "assists":      XGBRegressor,
          "clean_sheets": XGBRegressor,
          "bonus":        XGBRegressor,
        },
        ...
      }
    """
    log.info("🧩 Training multi-output component models...")
    component_models: dict = {}

    for position in ["Goalkeeper", "Defender", "Midfielder", "Forward"]:
        component_models[position] = {}
        pos_df       = df[df["position"] == position].copy()
        feature_cols = POSITION_FEATURE_MAP[position]

        for target in COMPONENT_TARGETS:
            if target not in pos_df.columns:
                continue

            split = _temporal_train_test_split(pos_df, feature_cols, target)
            if split is None:
                log.warning(f"  Not enough data for component [{position} | {target}]")
                continue

            X_train, X_test, y_train, y_test = split

            model = _new_regressor("mean")
            _fit_regressor(model, X_train, y_train, X_test, y_test)

            preds = np.clip(model.predict(X_test), 0, None)
            rmse  = np.sqrt(mean_squared_error(y_test, preds))
            best_iter = getattr(model, "best_iteration", None)
            iter_txt = f"best_iter={best_iter}" if best_iter is not None else "best_iter=n/a"
            log.info(f"  Component [{position:10s} | {target:15s}]: RMSE={rmse:.3f}  {iter_txt}")

            component_models[position][target] = model

    return component_models


def _safe_predict(model, X: np.ndarray) -> np.ndarray:
    """Predict if model exists, else return zeros."""
    if model is None:
        return np.zeros(len(X))
    return np.clip(model.predict(X), 0, None)


def predict_component_pts(component_models: dict,
                           pred_df: pd.DataFrame) -> pd.DataFrame:
    """
    Use component models to add per-component predictions and
    convert them to FPL points using official scoring rules.

    Adds columns:
      pred_goals, pred_assists, pred_clean, pred_bonus,
      pts_from_components

    FPL scoring applied:
      goals  × GOAL_PTS[position]
      assists × 3
      clean  × CLEAN_PTS[position]  (only if avg mins ≥ 60)
      bonus  as-is
      minutes bonus (2 pts if roll3_mins ≥ 60, 1 pt if ≥ 1)
    """
    pred_df = pred_df.copy()
    for col in ["pred_goals", "pred_assists", "pred_clean", "pred_bonus",
                "pts_from_components"]:
        pred_df[col] = 0.0

    for position, pos_models in component_models.items():
        mask = pred_df["position"] == position
        if mask.sum() == 0:
            continue

        feature_cols = POSITION_FEATURE_MAP[position]
        pos_rows     = pred_df[mask].copy()
        for col in feature_cols:
            if col not in pos_rows.columns:
                pos_rows[col] = 0.0
        X = pos_rows[feature_cols].fillna(0).values

        goals_pred   = _safe_predict(pos_models.get("goals_scored"),  X)
        assists_pred = _safe_predict(pos_models.get("assists"),        X)
        clean_pred   = _safe_predict(pos_models.get("clean_sheets"),   X)
        bonus_pred   = _safe_predict(pos_models.get("bonus"),          X)

        avg_mins = pos_rows["roll3_mins"].values
        mins_pts = np.where(avg_mins >= 60, MINS_PTS_FULL,
                   np.where(avg_mins >= 1,  MINS_PTS_PART, 0))

        goal_fpl    = goals_pred   * GOAL_PTS.get(position, 4)
        assist_fpl  = assists_pred * ASSIST_PTS
        # Clean sheet bonus only awarded when player likely plays 60+ mins
        clean_fpl   = clean_pred   * CLEAN_PTS.get(position, 0) * (avg_mins >= 60).astype(float)
        component_total = np.clip(mins_pts + goal_fpl + assist_fpl + clean_fpl + bonus_pred, 0, None)

        pred_df.loc[mask, "pred_goals"]          = goals_pred.round(2)
        pred_df.loc[mask, "pred_assists"]         = assists_pred.round(2)
        pred_df.loc[mask, "pred_clean"]           = clean_pred.round(2)
        pred_df.loc[mask, "pred_bonus"]           = bonus_pred.round(2)
        pred_df.loc[mask, "pts_from_components"]  = component_total.round(2)

    # Blank GW → zero all component columns
    blank_mask = pred_df["is_blank"]
    for col in ["pred_goals", "pred_assists", "pred_clean", "pred_bonus",
                "pts_from_components"]:
        pred_df.loc[blank_mask, col] = 0.0

    return pred_df

# ─────────────────────────────────────────
# 9. PRICE RISE/FALL PREDICTION MODEL
# ─────────────────────────────────────────

PRICE_FEATURES = [
    "roll3_pts",
    "ewm3_pts",
    "price",
    # NOTE: selected_pct intentionally EXCLUDED from PRICE_FEATURES.
    # The history DataFrame stamps all historical GW rows with the *current*
    # week's ownership value (the only snapshot FPL exposes). Training on it
    # would mean every past GW for a player carries today's ownership —
    # a direct look-ahead leak from the present into history.
    # selected_pct is valid at inference time (add_price_predictions) because
    # pred_df is built from today's bootstrap, but PRICE_FEATURES is shared
    # between training and inference so it must contain only leakage-free cols.
    "games_played",
    "roll3_goals",
    "roll3_assists",
    "gw_number",
    "price_change",   # recent price momentum (per-GW diff, no leakage)
]


def train_price_model(df: pd.DataFrame) -> dict | None:
    """
    Train a model to predict next-GW FPL price change.

    FPL prices move in 0.1M steps based on net ownership changes.
    Predicting direction/magnitude helps with sell-timing decisions.

    Target: next_price_change = price_change shifted back one GW per player.
    Features: form, ownership, current price, recent transfers.
    """
    log.info("🙰 Training price rise/fall prediction model...")

    price_df = df.copy()
    price_df = price_df.sort_values(["player_id", "gw_number"])

    # Target: what the price will do NEXT GW
    price_df["next_price_change"] = (
        price_df.groupby("player_id")["price_change"]
        .shift(-1)
        .fillna(0)
    )

    for col in PRICE_FEATURES:
        if col not in price_df.columns:
            price_df[col] = 0.0

    price_df = price_df.dropna(subset=["next_price_change"]).copy()
    price_df[PRICE_FEATURES] = price_df[PRICE_FEATURES].fillna(0)
    price_df = price_df.sort_values("gw_number").reset_index(drop=True)

    if len(price_df) < 100:
        log.warning("  Not enough data for price model — skipping.")
        return None

    split = _temporal_train_test_split(
        price_df,
        PRICE_FEATURES,
        "next_price_change",
        min_train_rows=80,
        min_test_rows=15,
    )
    if split is None:
        log.warning("  Not enough temporal data for price model - skipping.")
        return None
    X_train, X_test, y_train, y_test = split

    model = _new_regressor("mean")
    _fit_regressor(model, X_train, y_train, X_test, y_test)

    preds = model.predict(X_test)
    rmse  = float(np.sqrt(mean_squared_error(y_test, preds)))
    r2    = float(r2_score(y_test, preds))
    log.info(f"  Price model: RMSE={rmse:.4f}  R²={r2:.3f}  "
             f"(train={len(X_train)}, test={len(X_test)})")

    return {"model": model, "features": PRICE_FEATURES, "rmse": rmse, "r2": r2}


def add_price_predictions(price_model_info: dict | None,
                           pred_df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds predicted_price_change to pred_df.

    FPL prices move in discrete 0.1M steps — continuous model output is
    snapped to the nearest 0.1 and clipped to [-0.3, +0.3]:
      - +0.3M is the practical upper bound (very rare for a player to rise more)
      - -0.3M similarly for falls
    This prevents the model from outputting unrealistic values like +0.007M.

    If model is unavailable, column defaults to 0.0.
    """
    pred_df = pred_df.copy()
    if price_model_info is None:
        pred_df["predicted_price_change"] = 0.0
        return pred_df

    model = price_model_info["model"]
    feats = price_model_info["features"]

    for col in feats:
        if col not in pred_df.columns:
            pred_df[col] = 0.0

    raw_preds = model.predict(pred_df[feats].fillna(0))

    # Snap to nearest 0.1M step using round-half-up (not numpy banker's rounding).
    # np.round uses banker's rounding: 0.5 → 0 (rounds to even), which would
    # incorrectly snap +0.05 → 0.0. np.floor(x + 0.5) gives standard rounding.
    snapped = np.sign(raw_preds) * np.floor(np.abs(raw_preds) / 0.1 + 0.5) * 0.1
    clipped = np.clip(snapped, -0.3, 0.3)

    pred_df["predicted_price_change"] = clipped
    return pred_df

# ─────────────────────────────────────────
# 10. TRAIN POSITION MODELS
#     XGBoost + Quantile Regression + SHAP
# ─────────────────────────────────────────

def train_models(df: pd.DataFrame) -> dict:
    """
    Trains THREE XGBoost models per position:
      median model   (sq error)          ⠙ predicted_pts
      q10 floor      (quantile α=0.10)   ⠙ pts_low
      q90 ceiling    (quantile α=0.90)   ⠙ pts_high

    Plus: SHAP feature importance, 3-fold CV metrics, model_metrics.json.

    Returns:
      {
        "Goalkeeper": {
            "model":             XGBRegressor  (median),
            "q10_model":         XGBRegressor  (floor),
            "q90_model":         XGBRegressor  (ceiling),
            "features":          [...],
            "rmse":              float,
            "r2":                float,
            "cv_rmse":           float,
            "cv_r2":             float,
            "naive_baseline_rmse": float,
            "beats_baseline":    bool,
            "shap_top_features": {feat: shap_val, ...},
        },
        ...
      }
    """
    models: dict     = {}
    all_metrics: dict = {}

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

        # ── Quantile models (floor / ceiling interval) ─────────────
        # Trains on same data as median — only objective differs.
        # Gives us: "Floor: 2.1 pts | Expected: 6.2 pts | Ceiling: 13.4 pts"
        q10_model = _new_regressor("q10")
        q90_model = _new_regressor("q90")
        _fit_regressor(q10_model, X_train, y_train, X_test, y_test)
        _fit_regressor(q90_model, X_train, y_train, X_test, y_test)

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

        # ── SHAP feature importance ────────────────────────────────
        shap_top: dict = {}
        if HAS_SHAP and HAS_MATPLOTLIB:
            try:
                explainer   = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_test)
                mean_abs    = np.abs(shap_values).mean(axis=0)
                shap_series = pd.Series(mean_abs, index=feature_cols)
                top5        = shap_series.sort_values(ascending=False).head(5)
                shap_top    = {k: round(float(v), 4) for k, v in top5.items()}
                log.info(f"  SHAP top features ({position}): {shap_top}")

                fig, ax = plt.subplots(figsize=(7, 4))
                top5.sort_values().plot(kind="barh", ax=ax, color="#3b82f6")
                ax.set_title(f"SHAP Feature Importance - {position}", fontsize=13)
                ax.set_xlabel("Mean |SHAP value|  (impact on predicted pts)")
                ax.tick_params(labelsize=9)
                plt.tight_layout()
                fig.savefig(f"shap_{position}.png", dpi=120)
                plt.close(fig)
                log.info(f"  SHAP chart saved -> shap_{position}.png")
            except Exception as e:
                log.warning(f"  SHAP failed for {position}: {e}")
        else:
            log.info("  SHAP skipped (optional dependency unavailable).")

        models[position] = {
            "model":             model,
            "q10_model":         q10_model,
            "q90_model":         q90_model,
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
            "shap_top_features": shap_top,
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
            "shap_top_features": shap_top,
        }

    # Write model_metrics.json — dashboard reads this without re-training
    # Write to CWD (legacy) AND alongside the script so precompute can find it
    try:
        from pathlib import Path as _Path

        def _read_prev_shap(_path: _Path) -> dict:
            try:
                if not _path.exists():
                    return {}
                _payload = json.loads(_path.read_text(encoding="utf-8"))
                _positions = _payload.get("positions", {}) if isinstance(_payload, dict) else {}
                _out = {}
                for _pos, _info in _positions.items():
                    if not isinstance(_info, dict):
                        continue
                    _shap = _info.get("shap_top_features")
                    if isinstance(_shap, dict) and _shap:
                        _out[str(_pos)] = {str(k): float(v) for k, v in _shap.items()}
                return _out
            except Exception:
                return {}

        _data_json_path = _Path(__file__).parent / "data" / "model_metrics.json"
        _prev_shap = _read_prev_shap(_Path("model_metrics.json"))
        if not _prev_shap:
            _prev_shap = _read_prev_shap(_data_json_path)

        for _pos, _info in all_metrics.items():
            if not isinstance(_info, dict):
                continue
            if not (_info.get("shap_top_features") or {}) and _pos in _prev_shap:
                _info["shap_top_features"] = _prev_shap[_pos]

        payload = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "positions": all_metrics,
        }
        _json_str = json.dumps(payload, indent=2)
        with open("model_metrics.json", "w", encoding="utf-8") as f:
            f.write(_json_str)
        log.info("Model metrics saved -> model_metrics.json")
        _data_dir = _Path(__file__).parent / "data"
        if _data_dir.exists():
            (_data_dir / "model_metrics.json").write_text(_json_str, encoding="utf-8")
            log.info("Model metrics also saved -> data/model_metrics.json")
    except Exception as e:
        log.warning(f"Could not write model_metrics.json: {e}")

    return models


def train_model(df: pd.DataFrame) -> tuple:
    """
    Backward-compatible wrapper for downstream phases (2, 3, 4).
    Returns (models_dict, None, None, df).
    """
    models = train_models(df)
    return models, None, None, df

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
    - pts_low / pts_high from quantile models
    - expected_pts via xMins weighting
    - Backward compatible with old pkl/phase call signatures
    """
    if my_player_ids is None:
        my_player_ids = []

    # Legacy call signature from older phases — load from disk
    if not isinstance(models, dict):
        try:
            with open("fpl_model.pkl", "rb") as f:
                saved = pickle.load(f)
            models = saved.get("models", {})
            log.info("Loaded models from fpl_model.pkl for compatibility.")
        except Exception:
            log.warning("Could not load models — predictions may be 0.")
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

        p_hist = history_df[history_df["player_id"] == pid].sort_values("round")
        if p_hist.empty:
            continue
        nf = next_gw_form_features(p_hist, now_cost=player.get("now_cost"))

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
            # ── Fixture ───────────────────────────────────────────
            "is_blank":            is_blank,
            "is_double":           is_double,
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
    pred_df["pts_low"]       = 0.0
    pred_df["pts_high"]      = 0.0

    for position, model_info in models.items():
        median_model = model_info["model"]
        q10_model    = model_info.get("q10_model")
        q90_model    = model_info.get("q90_model")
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

        # Q10 floor
        if q10_model is not None:
            lo = np.clip(q10_model.predict(X), 0, None)
            if cv_degraded:
                naive_pts = np.clip(
                    pos_rows["roll3_pts"].fillna(0).values * 0.6, 0, None
                )
                lo = 0.60 * lo + 0.40 * naive_pts
            lo[blank_mask]  = 0.0
            lo[double_mask] *= 2.0
            pred_df.loc[mask, "pts_low"] = lo.round(2)

        # Q90 ceiling
        if q90_model is not None:
            hi = np.clip(q90_model.predict(X), 0, None)
            if cv_degraded:
                naive_pts = np.clip(
                    pos_rows["roll3_pts"].fillna(0).values * 1.4, 0, None
                )
                hi = 0.60 * hi + 0.40 * naive_pts
            hi[blank_mask]  = 0.0
            hi[double_mask] *= 2.0
            pred_df.loc[mask, "pts_high"] = hi.round(2)

    return pred_df

# ─────────────────────────────────────────
# 13. TRANSFER SUGGESTIONS
# ─────────────────────────────────────────

def show_transfer_suggestions(my_team_df: pd.DataFrame,
                               other_players: pd.DataFrame,
                               bank_balance: float) -> None:
    """
    Transfer suggestions with:
    - expected_pts gain (not just raw predicted_pts)
    - price change prediction flagged
    - DGW tag
    - interactive budget override
    """
    has_expected = "expected_pts" in other_players.columns and \
                   "expected_pts" in my_team_df.columns
    has_price    = "predicted_price_change" in other_players.columns

    sort_col = "expected_pts" if has_expected else "predicted_pts"

    def compute_suggestions(budget: float) -> pd.DataFrame:
        suggestions = []
        for _, my_row in my_team_df.iterrows():
            same_pos = other_players[
                other_players["position"] == my_row["position"]
            ].copy()
            my_val = float(my_row.get(sort_col, my_row["predicted_pts"]))
            same_pos["gain"]      = (same_pos[sort_col].astype(float) - my_val).round(2)
            same_pos["cost_diff"] = (same_pos["price"] - my_row["price"]).round(1)
            same_pos["replace"]   = my_row["player_name"]
            same_pos["budget_ok"] = same_pos["cost_diff"] <= budget
            suggestions.append(same_pos)
        return pd.concat(suggestions).sort_values("gain", ascending=False)

    def _format_row(r) -> str:
        dgw_tag   = " 🔄 DGW"   if r.get("is_double")                 else ""
        price_tag = " 📈"        if r.get("predicted_price_change", 0) > 0.05 else \
                    " 📉"        if r.get("predicted_price_change", 0) < -0.05 else ""
        xpts_str  = (f"  xPts: {r['expected_pts']:.2f}" if has_expected else "")
        return (
            f"  OUT: {str(r['replace']):25s}  →  "
            f"IN: {str(r['player_name']):25s}"
            f"  [{r['position']:3s}]"
            f"  Gain: +{r['gain']:.2f}"
            f"{xpts_str}"
            f"  Cost: {r['cost_diff']:+.1f}M"
            f"{dgw_tag}{price_tag}"
        )

    def print_suggestions(sug_df: pd.DataFrame, budget: float) -> pd.DataFrame:
        print(f"\n💰 Best Within-Budget Transfers (Bank: £{budget:.1f}M):")
        budget_top = (
            sug_df[sug_df["budget_ok"] & (sug_df["gain"] > 0)]
            .drop_duplicates("player_name")
            .head(5)
        )
        if budget_top.empty:
            print("  No affordable upgrades found.")
        else:
            for _, r in budget_top.iterrows():
                print(_format_row(r))

        print("\n💸 Best Transfers Regardless of Budget:")
        all_top = (
            sug_df[sug_df["gain"] > 0]
            .drop_duplicates("player_name")
            .head(5)
        )
        for _, r in all_top.iterrows():
            print(_format_row(r))

        return budget_top

    sug_df     = compute_suggestions(bank_balance)
    budget_top = print_suggestions(sug_df, bank_balance)

    if len(budget_top) < 3:
        print(
            f"\n⚠️  Note: Due to FPL API limitations, your bank "
            f"(£{bank_balance:.1f}M) may differ slightly from the app."
        )
        print(
            f"⚠️ Only {len(budget_top)} affordable option(s) within "
            f"£{bank_balance:.1f}M."
        )
        user_input = input(
            "   Enter your actual bank from the FPL app "
            "(or press Enter to skip): £"
        ).strip()
        if user_input:
            try:
                new_budget = float(user_input)
                if new_budget > bank_balance:
                    log.info(f"Budget overridden to £{new_budget:.1f}M")
                    print_suggestions(compute_suggestions(new_budget), new_budget)
                else:
                    print("  Budget not higher, skipping.")
            except ValueError:
                print("  Invalid input, skipping.")
    else:
        print(
            f"\n⚠️  Note: Bank shown (£{bank_balance:.1f}M) may differ "
            f"slightly from the FPL app. Always double-check before confirming."
        )

# ─────────────────────────────────────────
# 14. FULL PIPELINE
# ─────────────────────────────────────────

def run_pipeline(team_id: int = TEAM_ID,
                 max_players: int = None,
                 refresh: bool = False):
    """
    Full Phase 1 v5 pipeline.

    Execution order:
      1. Fetch bootstrap + fixtures
      2. Fetch team + transfer info
      3. Build player history (incremental cache)
      4. Train position models (XGBoost + quantile + SHAP)
      5. Train component models (goals/assists/clean/bonus)
      6. Train price model
      7. Build next-GW predictions (with xMins, quantile intervals)
      8. Apply component predictions + blend
      9. Apply price predictions
      10. Save models (current + versioned pkl)
      11. Display squad, captain, transfers
    """
    log.info("=" * 65)
    log.info("  FPL AI ASSISTANT — Phase 1 (v5)")
    log.info("=" * 65)

    # ── Fetch ──────────────────────────────────────────────────────
    log.info("⬇️  Fetching bootstrap data...")
    bootstrap   = fetch_bootstrap()
    fixtures_df = fetch_fixtures()
    current_gw  = fetch_current_gw(bootstrap)
    log.info(f"📅 Last completed GW: {current_gw}  →  Predicting GW{current_gw+1}")

    log.info("⬇️  Fetching your team...")
    try:
        team_data     = fetch_my_team(team_id, current_gw)
        my_player_ids = [p["element"] for p in team_data["picks"]]
        log.info(f"✅ Team fetched — {len(my_player_ids)} players.")
    except Exception as e:
        log.error(f"Could not fetch team: {e}")
        my_player_ids = []

    transfer_info   = fetch_transfer_info(team_id, current_gw)
    bank_balance    = transfer_info["bank_balance"]
    transfer_status = transfer_info["transfer_status"]
    log.info(f"💰 Bank: £{bank_balance:.1f}M  |  {transfer_status}")

    # ── History ────────────────────────────────────────────────────
    log.info("📚 Loading player history...")
    history_df = build_player_history_df(
        bootstrap,
        max_players=max_players,
        refresh=refresh,
        fixtures_df=fixtures_df,
    )

    # ── Train ──────────────────────────────────────────────────────
    log.info("🤖 Training position-specific models (median + quantile)...")
    models = train_models(history_df)

    log.info("🧩 Training component models (goals / assists / clean / bonus)...")
    component_models = train_component_models(history_df)

    log.info("💰 Training price prediction model...")
    price_model = train_price_model(history_df)

    # ── Save models ────────────────────────────────────────────────
    model_payload = {"models": models, "features": FEATURE_COLS}
    with open("fpl_model.pkl", "wb") as f:
        pickle.dump(model_payload, f)
    log.info("💾 Models saved → fpl_model.pkl")

    # Versioned copy — never overwrites; lets you track week-over-week quality
    versioned_path = f"fpl_model_gw{current_gw}.pkl"
    with open(versioned_path, "wb") as f:
        pickle.dump(model_payload, f)
    log.info(f"💾 Versioned model → {versioned_path}")

    # ── Predict ────────────────────────────────────────────────────
    log.info(f"🔮 Predicting GW{current_gw+1} scores...")
    pred_df = build_current_features(
        bootstrap, fixtures_df, history_df, models,
        current_gw, my_player_ids=my_player_ids
    )

    # Component predictions + blend with direct model
    log.info("🧩 Applying component model predictions...")
    pred_df = predict_component_pts(component_models, pred_df)
    # Blend: (1-COMPONENT_BLEND_WEIGHT) direct model + COMPONENT_BLEND_WEIGHT components.
    # Direct model has tighter RMSE; component model adds per-stat explainability.
    # Tune COMPONENT_BLEND_WEIGHT in config.py (default 0.40).
    direct_weight    = 1.0 - COMPONENT_BLEND_WEIGHT
    pred_df["predicted_pts"] = (
        direct_weight      * pred_df["predicted_pts"] +
        COMPONENT_BLEND_WEIGHT * pred_df["pts_from_components"]
    ).round(2)
    # Compute expected_pts once here on the final blended predicted_pts.
    # This is the only call — build_current_features deliberately does not call it.
    pred_df = compute_expected_pts(pred_df)

    # Price predictions
    pred_df = add_price_predictions(price_model, pred_df)

    my_team_df    = pred_df[pred_df["player_id"].isin(my_player_ids)].copy()
    other_players = pred_df[~pred_df["player_id"].isin(my_player_ids)].copy()

    # ── Display squad ──────────────────────────────────────────────
    print("\n" + "=" * 65)
    print(f"  YOUR SQUAD — GW{current_gw+1} Predictions")
    print("=" * 65)
    display_cols = [
        "player_name", "position", "price",
        "predicted_pts", "expected_pts",
        "pts_low", "pts_high",
        "difficulty", "is_home", "is_blank", "is_double",
        "chance_of_playing",
    ]
    print(
        my_team_df[[c for c in display_cols if c in my_team_df.columns]]
        .sort_values("expected_pts", ascending=False)
        .to_string(index=False)
    )

    # ── Captain recommendation ─────────────────────────────────────
    if not my_team_df.empty:
        captainable  = my_team_df[~my_team_df["is_blank"]]
        sort_by      = "expected_pts" if "expected_pts" in captainable.columns \
                       else "predicted_pts"
        if len(captainable) >= 2:
            captain      = captainable.nlargest(1, sort_by).iloc[0]
            vice_captain = captainable.nlargest(2, sort_by).iloc[1]

            cap_xpts  = float(captain.get("expected_pts",   captain["predicted_pts"]))
            cap_low   = float(captain.get("pts_low",   0))
            cap_high  = float(captain.get("pts_high",  0))
            vc_xpts   = float(vice_captain.get("expected_pts", vice_captain["predicted_pts"]))

            # Component breakdown for captain
            comp_parts = []
            for col, label in [("pred_goals",   "goals"),
                                ("pred_assists", "assists"),
                                ("pred_clean",   "clean"),
                                ("pred_bonus",   "bonus")]:
                if col in captain.index:
                    val = float(captain[col])
                    if val > 0.05:
                        comp_parts.append(f"{val:.2f} {label}")
            comp_str = "  Breakdown: " + " + ".join(comp_parts) if comp_parts else ""

            print(f"\n🏆 Captain:      {captain['player_name']}")
            print(
                f"   xPts: {cap_xpts:.2f}  |  "
                f"Floor: {cap_low:.1f}  |  "
                f"Ceiling: {cap_high:.1f}  "
                f"(captained = {cap_xpts*2:.1f} xPts)"
            )
            if comp_str:
                print(comp_str)
            print(f"\n🥈 Vice Captain: {vice_captain['player_name']}  —  {vc_xpts:.2f} xPts")

    # ── Transfer suggestions ───────────────────────────────────────
    print("\n" + "=" * 65)
    print("  TRANSFER SUGGESTIONS")
    print("=" * 65)
    show_transfer_suggestions(my_team_df, other_players, bank_balance)

    # ── Save predictions ───────────────────────────────────────────
    pred_df.to_csv("fpl_predictions.csv", index=False)
    log.info("✅ Predictions saved → fpl_predictions.csv")
    log.info("✅ Phase 1 v5 complete — ready for Phase 2")

    return models, pred_df, my_team_df

# ─────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────

if __name__ == "__main__":
    REFRESH = "--refresh" in sys.argv
    if REFRESH:
        log.info("🔄 --refresh flag detected.")

    models, pred_df, my_team_df = run_pipeline(
        team_id=TEAM_ID,
        max_players=None,
        refresh=REFRESH,
    )
