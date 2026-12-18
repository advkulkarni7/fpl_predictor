"""
FPL AI Assistant — Phase 2: Fixture Run Analysis (v5)
=====================================================================
Changes over v4 (8 new improvements):

  🔴 HIGH IMPACT — ALGORITHMIC:
  1. EWMA decay in build_custom_difficulty — recent defensive performances
     weighted exponentially higher (span=5). A team keeping 5 clean sheets
     recently is rated much easier than a flat 10-GW average would show.

  2. Home/away split in build_custom_difficulty — each team now has separate
     home and away defensive difficulty ratings. Returns
     {team_id: {"home": float, "away": float}}. build_fixture_run picks the
     correct venue value: if team plays at home, opponent defends away —
     use opponent's away defensive difficulty (typically easier).

  3. Position-aware DGW bonus multiplier in compute_combined_score —
     flat 0.5× replaced by: GK=0.30, DEF=0.50, MID=0.70, FWD=0.70.

  🟡 MEDIUM IMPACT — FEATURE ENRICHMENT:
  4. Fixture difficulty trend — fixture_trend column: slope of difficulty
     across the lookahead window. Positive = getting harder, negative =
     getting easier. Useful for transfer timing decisions.

  5. Head-to-head clean sheet probability map — build_cs_probability_map()
     computes per (player_id, opponent_team_id) CS rate from history.
     Gives GK/DEF a cs_history_bonus in combined_score when they have a
     strong record keeping clean sheets vs the next opponent.

  6. Captain EV — captain_ev = 2*expected_pts + variance_bonus where
     variance_bonus = (pts_high - pts_low) * 0.15. High-ceiling players
     are better captains at same xPts. Captains ranked by captain_ev.

  🟢 ROBUSTNESS:
  7. BGW proportional fixture quality scaling — fixture_quality in
     compute_combined_score is scaled by (non_blank_gws / total_gws).
     A player with 2/5 non-blank GWs gets 40% fixture quality, not 100%.

  8. compare_players cross-squad search — accepts optional squad_df so
     players in your own team can still be found. Name similarity
     suggestions on no match.

Changes over v3 (preserved from v4):
  - Label mismatch fixed (emoji strings 🟢/🟡/🔴)
  - build_team_form uses match results (W/D/L), not FPL pts
  - run_phase2 applies full Phase 1 v5 pipeline
  - Wildcard half-season chip detection fixed
  - expected_pts as base for combined_score
  - Captain confidence intervals (pts_low/pts_high)
  - Transfer suggestions: expected_pts, price change, crowd signals
  - Transfer timing: rotation risk, price change signals
  - OPP_SCORING_BLEND configurable
  - Model pkl loaded if fresh, else retrains
  - Dead fixture_run_label removed
"""

import sys
import logging
import requests
import pandas as pd
import numpy as np

from fpl_phase1_model import LOG_FILE

try:
    from config import (
        FIXTURE_LOOKAHEAD,
        FIXTURE_EASY_THRESHOLD, FIXTURE_MODERATE_THRESHOLD,
        CUSTOM_DIFFICULTY_BLEND, CUSTOM_DIFF_WINDOW,
        CUSTOM_DIFF_GOALS_WEIGHT, CUSTOM_DIFF_XGC_WEIGHT, CUSTOM_DIFF_CS_WEIGHT,
        COMBINED_NEXT_GW_WEIGHT, COMBINED_FIXTURE_WEIGHT, COMBINED_DGW_BONUS_WEIGHT,
    )
except ImportError:
    FIXTURE_LOOKAHEAD          = 5
    FIXTURE_EASY_THRESHOLD     = 2.8
    FIXTURE_MODERATE_THRESHOLD = 3.5
    CUSTOM_DIFFICULTY_BLEND    = 0.6
    CUSTOM_DIFF_WINDOW         = 10
    CUSTOM_DIFF_GOALS_WEIGHT   = 0.55
    CUSTOM_DIFF_XGC_WEIGHT     = 0.20
    CUSTOM_DIFF_CS_WEIGHT      = 0.25
    COMBINED_NEXT_GW_WEIGHT    = 0.5
    COMBINED_FIXTURE_WEIGHT    = 0.3
    COMBINED_DGW_BONUS_WEIGHT  = 0.2

try:
    from config import OPP_SCORING_BLEND
except ImportError:
    OPP_SCORING_BLEND = 0.30

_WILDCARD_SPLIT_GW = 20

# ── Item 3: position-aware DGW bonus multipliers ──────────────────
DGW_POSITION_MULTIPLIER = {
    "Goalkeeper": 0.30,
    "Defender":   0.50,
    "Midfielder": 0.70,
    "Forward":    0.70,
}
REQUEST_TIMEOUT_SECONDS = 15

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


# ─────────────────────────────────────────
# 1. CUSTOM DIFFICULTY  (v5: EWMA + home/away)
# ─────────────────────────────────────────

def _ewma_weighted_mean(series: pd.Series,
                         rounds: pd.Series,
                         span: int = 5) -> float:
    """
    Exponentially weighted mean where higher round numbers carry more weight.
    weight_i = exp(-decay * (max_round - round_i)), decay = 2/(span+1).
    NaN values are dropped before computation.
    """
    df = pd.DataFrame({"val": series.values, "rnd": rounds.values})
    # CI/runtime data can surface numeric-looking strings (e.g. xGC from API history);
    # coerce before arithmetic so EWMA math is stable across environments.
    df["val"] = pd.to_numeric(df["val"], errors="coerce")
    df["rnd"] = pd.to_numeric(df["rnd"], errors="coerce")
    df = df.dropna(subset=["val", "rnd"])
    if df.empty:
        return float("nan")
    max_r = float(df["rnd"].max())
    decay = 2.0 / (span + 1)
    w     = np.exp(-decay * (max_r - df["rnd"]))
    return float((df["val"] * w).sum() / w.sum())


def build_custom_difficulty(history_df: pd.DataFrame,
                             bootstrap: dict,
                             window: int = CUSTOM_DIFF_WINDOW) -> dict:
    """
    Build venue-split difficulty per team with EWMA recency weighting: its defence (what attackers
    face) and its attack (what goalkeepers and defenders face).

    Returns {team_id: {"home", "away", "home_att", "away_att"}} (1.0–5.0 each).
    build_fixture_run picks the correct value per fixture venue:
      - team at home → opponent defends away → use opponent["away"] difficulty
      - team away    → opponent defends home → use opponent["home"] difficulty
    """
    teams_df        = pd.DataFrame(bootstrap["teams"])
    team_id_by_name = teams_df.set_index("name")["id"].to_dict()

    required = {"team_name", "round", "fixture", "goals_conceded", "was_home"}
    missing  = required - set(history_df.columns)
    if missing:
        log.warning(f"Cannot build custom difficulty — missing: {sorted(missing)}")
        return {}

    recent = history_df[
        history_df["round"] >= history_df["round"].max() - window
    ].copy()
    if recent.empty:
        return {}

    if "minutes" in recent.columns:
        recent = recent[recent["minutes"] > 0].copy()
        if recent.empty:
            return {}

    group_cols = ["team_name", "round", "fixture", "was_home"]
    agg_spec   = {"goals_conceded": "max"}
    if "expected_goals_conceded" in recent.columns:
        agg_spec["expected_goals_conceded"] = "max"

    team_match = (
        recent[group_cols + list(agg_spec.keys())]
        .groupby(group_cols, as_index=False)
        .agg(agg_spec)
    )

    def _minmax_s(s: pd.Series, invert: bool = False) -> pd.Series:
        lo, hi = float(s.min()), float(s.max())
        if hi - lo < 1e-9:
            return pd.Series(np.full(len(s), 0.5), index=s.index)
        out = (s - lo) / (hi - lo)
        return 1 - out if invert else out

    def _raw_stats(sub: pd.DataFrame) -> tuple:
        gc  = _ewma_weighted_mean(sub["goals_conceded"], sub["round"])
        cs  = _ewma_weighted_mean((sub["goals_conceded"] == 0).astype(float), sub["round"])
        xgc = (
            _ewma_weighted_mean(sub["expected_goals_conceded"], sub["round"])
            if "expected_goals_conceded" in sub.columns else gc
        )
        return gc, xgc, cs

    def _to_difficulty(stats_df: pd.DataFrame) -> pd.Series:
        gc_easy  = _minmax_s(stats_df["gc"].astype(float),      invert=False)
        xgc_easy = _minmax_s(stats_df["xgc"].astype(float),     invert=False)
        cs_hard  = _minmax_s(stats_df["cs_rate"].astype(float), invert=False)
        raw = (
            CUSTOM_DIFF_GOALS_WEIGHT * (1 - gc_easy) +
            CUSTOM_DIFF_XGC_WEIGHT   * (1 - xgc_easy) +
            CUSTOM_DIFF_CS_WEIGHT    * cs_hard
        )
        r_lo, r_hi = float(raw.min()), float(raw.max())
        if r_hi - r_lo < 0.05:
            ranked = pd.Series(raw.values, index=raw.index).rank(pct=True)
            return (1 + 4 * ranked).clip(1.0, 5.0).round(2)
        return (1 + 4 * ((raw - r_lo) / (r_hi - r_lo))).clip(1.0, 5.0).round(2)

    team_names = list(team_id_by_name.keys())
    home_rows: list = []
    away_rows: list = []

    for tn in team_names:
        for label, flag in [("home", 1), ("away", 0)]:
            sub = team_match[(team_match["team_name"] == tn) & (team_match["was_home"] == flag)]
            if len(sub) < 2:
                sub = team_match[team_match["team_name"] == tn]
            if sub.empty:
                gc, xgc, cs = np.nan, np.nan, np.nan
            else:
                gc, xgc, cs = _raw_stats(sub)
            rec = {"team_name": tn, "gc": gc, "xgc": xgc, "cs_rate": cs}
            (home_rows if label == "home" else away_rows).append(rec)

    home_df = pd.DataFrame(home_rows).set_index("team_name")
    away_df = pd.DataFrame(away_rows).set_index("team_name")
    for df in (home_df, away_df):
        for col in ["gc", "xgc", "cs_rate"]:
            med = float(df[col].median())
            df[col] = df[col].fillna(med if not np.isnan(med) else 1.0)

    home_diff = _to_difficulty(home_df)
    home_diff.index = home_df.index
    away_diff = _to_difficulty(away_df)
    away_diff.index = away_df.index

    # Attack: what a goalkeeper or defender faces. A team's goals for in a match are its opponent's
    # goals conceded (xG likewise); hard = scores a lot, creates a lot, rarely fails to score.
    opp_side = team_match.rename(columns={"team_name": "opp_name", "goals_conceded": "gf",
                                          "expected_goals_conceded": "xgf"})[
        ["fixture", "opp_name", "gf"] + (["xgf"] if "expected_goals_conceded" in team_match.columns else [])]
    att_match = team_match.merge(opp_side, on="fixture")
    att_match = att_match[att_match["team_name"] != att_match["opp_name"]]
    att_rows = {"home": [], "away": []}
    for tn in team_names:
        for label, flag in [("home", 1), ("away", 0)]:
            sub = att_match[(att_match["team_name"] == tn) & (att_match["was_home"] == flag)]
            if len(sub) < 2:
                sub = att_match[att_match["team_name"] == tn]
            if sub.empty:
                gf = xgf = fts = np.nan
            else:
                gf = _ewma_weighted_mean(sub["gf"], sub["round"])
                xgf = _ewma_weighted_mean(sub["xgf"], sub["round"]) if "xgf" in sub.columns else gf
                fts = _ewma_weighted_mean((sub["gf"] == 0).astype(float), sub["round"])
            att_rows[label].append({"team_name": tn, "gf": gf, "xgf": xgf, "fts": fts})

    def _to_attack_difficulty(df: pd.DataFrame) -> pd.Series:
        df = df.set_index("team_name")
        for col in ["gf", "xgf", "fts"]:
            med = float(df[col].median())
            df[col] = df[col].fillna(med if not np.isnan(med) else 1.0)
        raw = (CUSTOM_DIFF_GOALS_WEIGHT * _minmax_s(df["gf"].astype(float))
               + CUSTOM_DIFF_XGC_WEIGHT * _minmax_s(df["xgf"].astype(float))
               + CUSTOM_DIFF_CS_WEIGHT * _minmax_s(df["fts"].astype(float), invert=True))
        r_lo, r_hi = float(raw.min()), float(raw.max())
        if r_hi - r_lo < 0.05:
            return (1 + 4 * raw.rank(pct=True)).clip(1.0, 5.0).round(2)
        return (1 + 4 * ((raw - r_lo) / (r_hi - r_lo))).clip(1.0, 5.0).round(2)

    home_att = _to_attack_difficulty(pd.DataFrame(att_rows["home"]))
    away_att = _to_attack_difficulty(pd.DataFrame(att_rows["away"]))

    custom_diff: dict = {}
    for tn in team_names:
        tid = team_id_by_name.get(tn)
        if tid is None:
            continue
        custom_diff[tid] = {
            "home": float(home_diff.get(tn, 3.0)),          # defence at home: what attackers face
            "away": float(away_diff.get(tn, 3.0)),
            "home_att": float(home_att.get(tn, 3.0)),       # attack at home: what GK/DEF face
            "away_att": float(away_att.get(tn, 3.0)),
        }

    log.info(
        "Custom difficulty v5 (EWMA+venue-split) for %d teams — "
        "home avg=%.2f  away avg=%.2f",
        len(custom_diff),
        float(np.mean([v["home"] for v in custom_diff.values()])),
        float(np.mean([v["away"] for v in custom_diff.values()])),
    )
    return custom_diff


# ─────────────────────────────────────────
# 2. TEAM FORM  (match-result based, v4)
# ─────────────────────────────────────────

def build_team_form(history_df: pd.DataFrame,
                    bootstrap: dict,
                    window: int = 5) -> dict:
    """
    Recent form per team over last N GWs using MATCH RESULTS (W=3,D=1,L=0).
    Normalised by dividing by 3.0. {team_id -> form_score (0.0–1.0)}
    """
    teams_df    = pd.DataFrame(bootstrap["teams"])
    team_ids    = teams_df["id"].tolist()
    team_id_map = teams_df.set_index("name")["id"].to_dict()

    required = {"goals_scored", "goals_conceded", "team_name", "round", "fixture"}
    if not required.issubset(set(history_df.columns)):
        log.warning("build_team_form: missing columns, using neutral 0.5 fallback.")
        return {t: 0.5 for t in team_ids}

    recent = history_df[
        history_df["round"] >= history_df["round"].max() - window
    ].copy()
    if recent.empty:
        return {t: 0.5 for t in team_ids}

    match_df = (
        recent[["team_name", "round", "fixture", "goals_scored", "goals_conceded"]]
        .groupby(["team_name", "round", "fixture"], as_index=False)
        .agg({"goals_scored": "max", "goals_conceded": "max"})
    )

    def _result_pts(row) -> int:
        if row["goals_scored"] > row["goals_conceded"]: return 3
        if row["goals_scored"] == row["goals_conceded"]: return 1
        return 0

    match_df["result_pts"] = match_df.apply(_result_pts, axis=1)
    team_form_pts = match_df.groupby("team_name")["result_pts"].mean()

    form_map: dict = {}
    for team_name, avg_pts in team_form_pts.items():
        tid = team_id_map.get(team_name)
        if tid is not None:
            form_map[tid] = round(float(avg_pts) / 3.0, 3)

    for tid in team_ids:
        if tid not in form_map:
            form_map[tid] = 0.5

    log.info(
        "Team form (match-result): %d teams, avg=%.3f, min=%.3f, max=%.3f",
        len(form_map),
        float(np.mean(list(form_map.values()))),
        float(np.min(list(form_map.values()))),
        float(np.max(list(form_map.values()))),
    )
    return form_map


# ─────────────────────────────────────────
# 3. OPPONENT SCORING MAP
# ─────────────────────────────────────────

def build_opponent_scoring_map(history_df: pd.DataFrame) -> dict:
    """
    {(player_id, opponent_team_id) -> avg_points} from history.
    """
    if not {"opponent_team", "total_points", "player_id"}.issubset(set(history_df.columns)):
        return {}
    scoring_map = (
        history_df
        .groupby(["player_id", "opponent_team"])["total_points"]
        .mean().round(2).to_dict()
    )
    log.info(f"Opponent scoring map: {len(scoring_map)} pairs.")
    return scoring_map


# ─────────────────────────────────────────
# 4. H2H CLEAN SHEET PROBABILITY MAP  (new in v5)
# ─────────────────────────────────────────

def build_cs_probability_map(history_df: pd.DataFrame) -> dict:
    """
    Item 5: Per (player_id, opponent_team_id) clean sheet rate from history.
    Meaningful primarily for GK/DEF. Used in build_player_fixture_scores
    to apply a cs_history_bonus to combined_score.

    Returns {(player_id, opponent_team_id) -> cs_rate (0.0–1.0)}
    """
    required = {"player_id", "opponent_team", "clean_sheets", "minutes"}
    if not required.issubset(set(history_df.columns)):
        log.warning("build_cs_probability_map: missing columns, returning empty.")
        return {}

    df = history_df[history_df["minutes"] > 0].copy()
    cs_map = (
        df.groupby(["player_id", "opponent_team"])["clean_sheets"]
        .mean().round(3).to_dict()
    )
    log.info(f"CS probability map: {len(cs_map)} player/opponent pairs.")
    return cs_map


# ─────────────────────────────────────────
# 5. CHIP STATUS  (half-season wildcard fix, v4)
# ─────────────────────────────────────────

_CHIP_LABELS = {"wildcard": "Wildcard", "freehit": "Free Hit",
                "bboost": "Bench Boost", "3xc": "Triple Captain"}


def compute_chip_availability(chips_played: list, bootstrap_chips: list | None,
                              current_gw: int) -> dict:
    """
    Pure chip rules, no network. Every chip is issued once per half; a chip is
    available if the target GW (next deadline, current_gw + 1, capped at 38)
    lies in one of its windows and it has not been played inside that window.

    chips_played:    entry/{id}/history/ "chips" ([{"name", "event"}, ...])
    bootstrap_chips: bootstrap-static "chips" ([{"name", "start_event",
                     "stop_event"}, ...]); missing -> GW1-19 / GW20-38
    Returns available_chips (labels), chip_expiry (label -> last GW),
    chips_used (name -> [GW, ...]) and chip_target_gw.
    """
    target_gw = min(int(current_gw) + 1, 38)
    windows: dict = {}
    for c in bootstrap_chips or []:
        try:
            windows.setdefault(c["name"], []).append((int(c["start_event"]), int(c["stop_event"])))
        except (KeyError, TypeError, ValueError):
            continue
    for name in _CHIP_LABELS:
        if not windows.get(name):
            windows[name] = [(1, _WILDCARD_SPLIT_GW - 1), (_WILDCARD_SPLIT_GW, 38)]

    chips_used: dict = {}
    for c in chips_played or []:
        if not isinstance(c, dict):
            continue
        gw = int(c.get("event") or 0)
        if gw > 0:  # only count chips actually played in a real GW
            chips_used.setdefault(c.get("name", ""), []).append(gw)

    available_chips: list = []
    chip_expiry: dict = {}
    for name, label in _CHIP_LABELS.items():
        window = next(((a, b) for a, b in windows[name] if a <= target_gw <= b), None)
        if window is None:
            continue  # chip not playable in the target GW's half
        if any(window[0] <= g <= window[1] for g in chips_used.get(name, [])):
            continue  # already played in this half
        if name == "wildcard":
            half_label = "first half" if window[1] < _WILDCARD_SPLIT_GW else "second half"
            label = f"{label} ({half_label})"
        available_chips.append(label)
        chip_expiry[label] = int(window[1])
    return {"available_chips": available_chips, "chip_expiry": chip_expiry,
            "chips_used": chips_used, "chip_target_gw": target_gw}


def build_chip_status(team_id: int,
                       bootstrap: dict,
                       fixtures_df: pd.DataFrame,
                       current_gw: int,
                       chips_played: list | None = None) -> dict:
    """
    Detect available chips and upcoming DGW opportunities.

    Since 2025/26 every chip (Wildcard, Free Hit, Bench Boost, Triple Captain)
    is issued twice: once for GW1-19 and once for GW20-38. Chips played are
    read from entry/{id}/history/ ("chips": [{"name", "event"}]); the chip
    windows come from bootstrap["chips"] when present, else the 1-19 / 20-38
    split. Availability is judged for the next deadline (current_gw + 1),
    because that is the gameweek any decision made now applies to. chips_played: the history's
    "chips" when the caller already has it (else fetched here).
    """
    BASE_URL = "https://fantasy.premierleague.com/api"
    try:
        if chips_played is None:
            r = requests.get(f"{BASE_URL}/entry/{team_id}/history/", timeout=REQUEST_TIMEOUT_SECONDS)
            r.raise_for_status()
            chips_played = r.json().get("chips", []) or []
        chip_state = compute_chip_availability(chips_played, (bootstrap or {}).get("chips"), current_gw)
    except Exception as e:
        log.warning(f"Could not fetch chip status: {e}")
        chip_state = {"available_chips": [], "chip_expiry": {}, "chips_used": {},
                      "chip_target_gw": min(int(current_gw) + 1, 38)}
    available_chips = chip_state["available_chips"]
    chip_expiry = chip_state["chip_expiry"]
    chips_used = chip_state["chips_used"]
    target_gw = chip_state["chip_target_gw"]

    gws     = range(current_gw + 1, current_gw + 1 + FIXTURE_LOOKAHEAD)
    dgw_gws = []
    for gw in gws:
        gw_fix = fixtures_df[fixtures_df["event"] == gw]
        counts = pd.concat([gw_fix["team_h"], gw_fix["team_a"]]).value_counts()
        n_dgw  = int((counts > 1).sum())
        if n_dgw > 0:
            dgw_gws.append({"gw": gw, "dgw_teams": n_dgw})

    fh_gw = max(dgw_gws, key=lambda x: x["dgw_teams"])["gw"] if dgw_gws else None

    return {
        "available_chips":         available_chips,
        "chips_used":              chips_used,
        "chip_expiry":             chip_expiry,
        "chip_target_gw":          target_gw,
        "dgw_gws":                 dgw_gws,
        "free_hit_recommendation": fh_gw,
    }


# ─────────────────────────────────────────
# 6. FIXTURE MOMENTUM
# ─────────────────────────────────────────

def compute_fixture_momentum(gw_difficulties: list) -> float:
    """
    Exponentially weighted difficulty (GW+1 weighted most).
    Weights: 0.5^i for i=0,1,2,...  Lower = easier run.
    """
    if not gw_difficulties:
        return 3.0
    weights = [0.5 ** i for i in range(len(gw_difficulties))]
    total_w = sum(weights)
    return round(sum(d * w for d, w in zip(gw_difficulties, weights)) / total_w, 2)


# ─────────────────────────────────────────
# 7. FIXTURE TREND  (new in v5)
# ─────────────────────────────────────────

def compute_fixture_trend(gw_difficulties: list,
                           gw_numbers: list = None) -> float:
    """
    Item 4: Calendar-aware slope of difficulty across the lookahead window.
    Positive = fixtures get harder over time. Negative = getting easier.

    Uses actual GW numbers as the x-axis (not consecutive 0,1,2,...) so that
    blank GW gaps are correctly reflected in the slope magnitude.

    Example: difficulties [2.0, 2.5, 4.0, 4.5] at GWs [26, 27, 29, 30]
      Without fix: x = [0, 1, 2, 3]  — blank at GW28 invisible, slope underestimated
      With fix:    x = [26, 27, 29, 30] — gap of 2 after blank, slope correct

    Falls back to consecutive indices if gw_numbers not provided
    (backward compat with any external callers).
    Returns 0.0 if fewer than 2 non-blank GWs.
    """
    if len(gw_difficulties) < 2:
        return 0.0

    y = np.array(gw_difficulties, dtype=float)
    x = (
        np.array(gw_numbers, dtype=float)
        if gw_numbers is not None and len(gw_numbers) == len(gw_difficulties)
        else np.arange(len(gw_difficulties), dtype=float)
    )

    x_mean = x.mean()
    y_mean = y.mean()
    num    = float(((x - x_mean) * (y - y_mean)).sum())
    den    = float(((x - x_mean) ** 2).sum())
    if den < 1e-9:
        return 0.0
    return round(num / den, 3)


# ─────────────────────────────────────────
# 8. FIXTURE RUN BUILDER  (v5: venue-aware difficulty lookup)
# ─────────────────────────────────────────

def fixture_run_labels_dynamic(avg_difficulty_series: pd.Series) -> pd.Series:
    """
    Percentile-binned fixture run labels.
    Bottom 33% = 🟢 Easy, mid 33% = 🟡 Moderate, top 33% = 🔴 Tough.
    """
    s = avg_difficulty_series.astype(float)
    if s.empty:
        return pd.Series(dtype=object)

    q1 = float(s.quantile(0.333))
    q2 = float(s.quantile(0.666))

    def _lab(v: float) -> str:
        if v <= q1: return "🟢 Easy"
        if v <= q2: return "🟡 Moderate"
        return "🔴 Tough"

    labels = s.apply(_lab)
    counts = labels.value_counts().to_dict()
    log.info(
        "Run labels: q33=%.2f q66=%.2f | Easy=%d Moderate=%d Tough=%d",
        q1, q2,
        counts.get("🟢 Easy", 0), counts.get("🟡 Moderate", 0), counts.get("🔴 Tough", 0),
    )
    return labels


DEFENSIVE_POSITIONS = ("Goalkeeper", "Defender")


def fixture_difficulty(custom_difficulty: dict | None, opp_id, team_home: bool, fpl_diff: float,
                       for_defence: bool) -> float:
    """Difficulty of one fixture for one side: the opponent's defence for attackers (MID/FWD), its
    attack for goalkeepers and defenders (for_defence), at the venue the opponent plays (team at
    home -> opponent away), blended CUSTOM_DIFFICULTY_BLEND with FPL's rating. FPL's rating alone
    when there is no custom value."""
    opp = (custom_difficulty or {}).get(opp_id)
    if not isinstance(opp, dict):
        return float(fpl_diff)
    key = ("away" if team_home else "home") + ("_att" if for_defence else "")
    if key not in opp:
        return float(fpl_diff)
    return CUSTOM_DIFFICULTY_BLEND * float(opp[key]) + (1.0 - CUSTOM_DIFFICULTY_BLEND) * float(fpl_diff)


def build_fixture_run(bootstrap: dict,
                       fixtures_df: pd.DataFrame,
                       current_gw: int,
                       custom_difficulty: dict = None,
                       gw_lookahead: int = FIXTURE_LOOKAHEAD) -> pd.DataFrame:
    """
    Build fixture table (next N GWs) for every team.

    Two difficulties per fixture (fixture_difficulty): "difficulty" for attackers (the opponent's
    defence) and "difficulty_def" for goalkeepers and defenders (its attack), each at the venue the
    opponent plays. FPL's official rating when there is no custom value.
    """
    teams_df = pd.DataFrame(bootstrap["teams"])
    team_map = teams_df.set_index("id")["name"].to_dict()
    gws      = range(current_gw + 1, current_gw + 1 + gw_lookahead)
    rows: list = []

    for gw in gws:
        gw_fixtures      = fixtures_df[fixtures_df["event"] == gw]
        team_fixture_map: dict = {}

        for _, fix in gw_fixtures.iterrows():
            for team, opp, fpl_diff, home in [
                (fix["team_h"], fix["team_a"], fix["team_h_difficulty"], True),
                (fix["team_a"], fix["team_h"], fix["team_a_difficulty"], False),
            ]:
                diff = fixture_difficulty(custom_difficulty, opp, home, fpl_diff, for_defence=False)
                diff_def = fixture_difficulty(custom_difficulty, opp, home, fpl_diff, for_defence=True)

                team_fixture_map.setdefault(team, []).append({
                    "team_id":    team,
                    "team_name":  team_map.get(team, "Unknown"),
                    "gw":         gw,
                    "opponent":   team_map.get(opp, "Unknown"),
                    "opponent_id": opp,
                    "difficulty": round(diff, 2),
                    "difficulty_def": round(diff_def, 2),
                    "is_home":    int(home),
                    "is_blank":   False,
                    "is_double":  False,
                })

        for team_id, team_name in team_map.items():
            fixtures_this_gw = team_fixture_map.get(team_id, [])
            if not fixtures_this_gw:
                rows.append({
                    "team_id": team_id, "team_name": team_name, "gw": gw,
                    "opponent": "BLANK", "opponent_id": -1,
                    "difficulty": 6, "difficulty_def": 6, "is_home": 0, "is_blank": True, "is_double": False,
                })
            elif len(fixtures_this_gw) >= 2:
                avg_diff = round(np.mean([f["difficulty"] for f in fixtures_this_gw]), 1)
                avg_def = round(np.mean([f["difficulty_def"] for f in fixtures_this_gw]), 1)
                opps     = " & ".join(f["opponent"] for f in fixtures_this_gw)
                rows.append({
                    "team_id": team_id, "team_name": team_name, "gw": gw,
                    "opponent": opps, "opponent_id": fixtures_this_gw[0]["opponent_id"],
                    "difficulty": avg_diff, "difficulty_def": avg_def, "is_home": fixtures_this_gw[0]["is_home"],
                    "is_blank": False, "is_double": True,
                })
            else:
                rows.append(fixtures_this_gw[0])

    return pd.DataFrame(rows)


# ─────────────────────────────────────────
# 9. COMBINED SCORE  (v5: position DGW + BGW scaling)
# ─────────────────────────────────────────

def compute_combined_score(expected_pts: float,
                            avg_difficulty: float,
                            is_blank_next: bool,
                            double_gws: int,
                            is_home_next: bool,
                            position: str,
                            team_form: float,
                            momentum_score: float,
                            non_blank_gws: int = None,
                            total_gws: int = None) -> float:
    """
    Combined score incorporating all context factors.

    v5 changes:
    - Item 3: DGW bonus uses position-specific multiplier (DGW_POSITION_MULTIPLIER)
    - Item 7: fixture_quality scaled by non_blank_gws/total_gws when provided.
      A player with 2 games out of 5 should only get 40% fixture quality, not 100%.
    """
    home_multiplier = 1.0
    if is_home_next and position in ("Midfielder", "Forward"):
        home_multiplier = 1.10
    elif is_home_next and position == "Defender":
        home_multiplier = 1.05

    next_gw_score = 0.0 if is_blank_next else expected_pts * home_multiplier

    if position == "Defender":
        fixture_quality = (6 - momentum_score) * expected_pts * 1.2
    elif position == "Goalkeeper":
        fixture_quality = (6 - momentum_score) * expected_pts * 1.1
    else:
        fixture_quality = (6 - momentum_score) * expected_pts

    # Item 7: scale fixture_quality by fraction of non-blank GWs
    if non_blank_gws is not None and total_gws is not None and total_gws > 0:
        fixture_quality *= float(non_blank_gws) / float(total_gws)

    # Item 3: position-specific DGW multiplier
    dgw_mult  = DGW_POSITION_MULTIPLIER.get(position, 0.50)
    dgw_bonus = double_gws * expected_pts * dgw_mult

    form_modifier = 0.95 + (team_form * 0.10)

    raw_score = (
        next_gw_score   * COMBINED_NEXT_GW_WEIGHT +
        fixture_quality * COMBINED_FIXTURE_WEIGHT +
        dgw_bonus       * COMBINED_DGW_BONUS_WEIGHT
    ) * form_modifier

    return round(raw_score, 2)


# ─────────────────────────────────────────
# 10. ENRICH PREDICTIONS  (v5: trend + CS bonus + captain EV)
# ─────────────────────────────────────────

def build_player_fixture_scores(pred_df: pd.DataFrame,
                                 fixture_run_df: pd.DataFrame,
                                 current_gw: int,
                                 team_form_map: dict,
                                 opponent_scoring_map: dict,
                                 gw_lookahead: int = FIXTURE_LOOKAHEAD,
                                 cs_probability_map: dict = None) -> pd.DataFrame:
    """
    Attach fixture run data to every player row.

    v5 additions:
    - fixture_trend column (slope of difficulty across lookahead)
    - non_blank_gws passed to compute_combined_score for proportional scaling
    - cs_history_bonus for GK/DEF based on h2h CS probability map
    - captain_ev = 2*expected_pts + variance_bonus (pts_high-pts_low)*0.15
    """
    if cs_probability_map is None:
        cs_probability_map = {}

    gws     = list(range(current_gw + 1, current_gw + 1 + gw_lookahead))
    next_gw = current_gw + 1

    pivot_rows: list = []
    for team_id, group in fixture_run_df.groupby("team_id"):
        row              = {"team_id": team_id}
        blanks = doubles = 0
        diffs            = []
        diffs_def        = []
        gw_nums          = []   # actual GW numbers for non-blank fixtures (fixes trend calc)
        is_blank_next_gw = is_home_next_gw = False

        for gw in gws:
            gw_row = group[group["gw"] == gw]
            if gw_row.empty:
                row[f"gw{gw}_difficulty"] = 6
                row[f"gw{gw}_difficulty_def"] = 6
                row[f"gw{gw}_opponent"]   = "BLANK"
                row[f"gw{gw}_home"]       = 0
                blanks += 1
                if gw == next_gw:
                    is_blank_next_gw = True
            else:
                r = gw_row.iloc[0]
                row[f"gw{gw}_difficulty"]  = r["difficulty"]
                row[f"gw{gw}_difficulty_def"] = r.get("difficulty_def", r["difficulty"])
                row[f"gw{gw}_opponent"]    = r["opponent"]
                row[f"gw{gw}_opponent_id"] = r.get("opponent_id", -1)
                row[f"gw{gw}_home"]        = r["is_home"]
                if r["is_blank"]:
                    blanks += 1
                    if gw == next_gw: is_blank_next_gw = True
                if r["is_double"]:
                    doubles += 1
                if not r["is_blank"]:
                    diffs.append(r["difficulty"])
                    diffs_def.append(r.get("difficulty_def", r["difficulty"]))
                    gw_nums.append(gw)   # record actual GW position for trend calc
                if gw == next_gw:
                    is_home_next_gw = bool(r["is_home"])

        non_blank = len(diffs)
        row["avg_difficulty"]   = round(np.mean(diffs), 2) if diffs else 6.0
        row["blank_gws"]        = blanks
        row["double_gws"]       = doubles
        row["non_blank_gws"]    = non_blank
        row["is_blank_next_gw"] = is_blank_next_gw
        row["is_home_next_gw"]  = is_home_next_gw
        row["momentum_score"]   = compute_fixture_momentum(diffs)
        row["fixture_trend"]    = compute_fixture_trend(diffs, gw_nums)  # Item 4 (calendar-aware)
        row["avg_difficulty_def"] = round(np.mean(diffs_def), 2) if diffs_def else 6.0
        row["momentum_score_def"] = compute_fixture_momentum(diffs_def)
        row["fixture_trend_def"]  = compute_fixture_trend(diffs_def, gw_nums)
        pivot_rows.append(row)

    pivot_df = pd.DataFrame(pivot_rows)
    enriched = pred_df.merge(pivot_df, on="team_id", how="left")
    # Goalkeepers and defenders: every difficulty column from the opponent's attack
    def_cols = [c for c in enriched.columns if c.endswith("_def") and c[:-4] in enriched.columns]
    is_def = enriched["position"].isin(DEFENSIVE_POSITIONS)
    for c in def_cols:
        enriched.loc[is_def, c[:-4]] = enriched.loc[is_def, c]
    enriched = enriched.drop(columns=def_cols)

    for col in ["avg_difficulty", "blank_gws", "double_gws", "non_blank_gws",
                "is_blank_next_gw", "is_home_next_gw", "momentum_score", "fixture_trend"]:
        enriched[col] = enriched[col].fillna(
            3.0   if col in ("avg_difficulty", "momentum_score") else
            0.0   if col == "fixture_trend" else
            False if "is_" in col else 0
        )

    enriched["blank_gws"]     = enriched["blank_gws"].astype(int)
    enriched["double_gws"]    = enriched["double_gws"].astype(int)
    enriched["non_blank_gws"] = enriched["non_blank_gws"].astype(int)

    # Easy / Moderate / Tough among players rated the same way (attackers vs goalkeepers and defenders)
    enriched["fixture_run_label"] = None
    for group in (is_def, ~is_def):
        if group.any():
            enriched.loc[group, "fixture_run_label"] = fixture_run_labels_dynamic(enriched.loc[group, "avg_difficulty"])

    # Sanity check
    ad     = enriched["avg_difficulty"].astype(float)
    lcount = enriched["fixture_run_label"].value_counts(dropna=False)
    log.info("avg_difficulty: min=%.2f median=%.2f max=%.2f", float(ad.min()), float(ad.median()), float(ad.max()))
    log.info("labels: Easy=%d Moderate=%d Tough=%d (n=%d)",
             int(lcount.get("🟢 Easy",0)), int(lcount.get("🟡 Moderate",0)),
             int(lcount.get("🔴 Tough",0)), len(enriched))
    if not lcount.empty:
        dom = float(lcount.max()) / len(enriched)
        if dom > 0.90:
            log.warning("Labels imbalanced: %s is %.1f%%", str(lcount.idxmax()), dom * 100)

    # Opponent scoring bonus
    def get_opp_bonus(row) -> float:
        if row.get("is_blank_next_gw", False): return 0.0
        opp_id   = row.get(f"gw{next_gw}_opponent_id", row.get("opponent_team"))
        hist_avg = opponent_scoring_map.get((row["player_id"], opp_id))
        if hist_avg is None: return 0.0
        base = row.get("expected_pts", row["predicted_pts"])
        return round(hist_avg - float(base), 2)

    enriched["opp_scoring_bonus"] = enriched.apply(get_opp_bonus, axis=1)
    enriched["adj_predicted_pts"] = (
        enriched["predicted_pts"] + enriched["opp_scoring_bonus"] * OPP_SCORING_BLEND
    ).round(2)

    # Item 5: h2h CS bonus for GK/DEF
    def get_cs_bonus(row) -> float:
        if row.get("is_blank_next_gw", False): return 0.0
        if row["position"] not in ("Goalkeeper", "Defender"): return 0.0
        opp_id  = row.get(f"gw{next_gw}_opponent_id", row.get("opponent_team"))
        cs_rate = cs_probability_map.get((row["player_id"], opp_id))
        if cs_rate is None: return 0.0
        # Bonus proportional to historical CS rate above league average (≈0.30)
        return round(max(0.0, float(cs_rate) - 0.30) * 2.0, 2)

    enriched["cs_history_bonus"] = enriched.apply(get_cs_bonus, axis=1)

    # Base score for combined calculation
    def _base(row) -> float:
        xpts = row.get("expected_pts")
        if xpts is not None and not pd.isna(xpts) and xpts > 0:
            return float(xpts) + float(row["opp_scoring_bonus"]) * OPP_SCORING_BLEND \
                   + float(row["cs_history_bonus"])
        return float(row["adj_predicted_pts"])

    total_gws = gw_lookahead
    enriched["combined_score"] = enriched.apply(
        lambda r: compute_combined_score(
            expected_pts   = _base(r),
            avg_difficulty = r["avg_difficulty"],
            is_blank_next  = bool(r.get("is_blank_next_gw", False)),
            double_gws     = int(r.get("double_gws", 0)),
            is_home_next   = bool(r.get("is_home_next_gw", False)),
            position       = r["position"],
            team_form      = team_form_map.get(int(r.get("team_id", 0)), 0.5),
            momentum_score = float(r.get("momentum_score", 3.0)),
            non_blank_gws  = int(r.get("non_blank_gws", total_gws)),
            total_gws      = total_gws,
        ),
        axis=1,
    )

    # Value score
    enriched["value_score"] = (
        enriched["combined_score"] / enriched["price"].replace(0, np.nan)
    ).round(3)

    # Item 6: Captain EV = 2*xPts + variance_bonus
    has_intervals = "pts_low" in enriched.columns and "pts_high" in enriched.columns
    if has_intervals:
        xpts_col = enriched.get("expected_pts", enriched["predicted_pts"])
        variance_bonus = (
            enriched["pts_high"].astype(float) - enriched["pts_low"].astype(float)
        ) * 0.15
        enriched["captain_ev"] = (
            2.0 * xpts_col.astype(float) + variance_bonus
        ).round(2)
    else:
        xpts_col = enriched.get("expected_pts", enriched["predicted_pts"])
        enriched["captain_ev"] = (2.0 * xpts_col.astype(float)).round(2)

    return enriched


# ─────────────────────────────────────────
# 11. COMPARE PLAYERS  (v5: cross-squad + suggestions on no match)
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# 12. TRANSFER TIMING
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# 13. DISPLAY HELPERS
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# 14. CHIP STATUS DISPLAY
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# 15. TRANSFER SUGGESTIONS
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# 16. PIPELINE HELPERS
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# 17. FULL PHASE 2 PIPELINE
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────

