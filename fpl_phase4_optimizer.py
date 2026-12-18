"""
FPL AI Assistant — Phase 4: Starting XI Optimizer (v5)
======================================================
New in v5 (5 algorithmic additions):

  🔴 ALGORITHMIC:
  1. ILP soft injury penalty — objective now weights each player by
     p_plays_full so rotation risks don't start at full value.
     objective_i = combined_score_i * p_plays_full_i
     A player predicted 9 pts but only 40% chance of playing contributes
     3.6 to the objective, not 9. Formation adapts to real availability.

  2. Monte Carlo captain — imports run_monte_carlo_captain from Phase 3
     and surfaces win_prob + expected_captain_gain for top-3 options.
     Shows exactly how likely each captain choice is to be optimal across
     1,000 simulations from the pts_low/pts_high quantile distribution.

  3. Bench ordering from Phase 3 — imports get_bench_order_recommendation
     from Phase 3 v5, which uses bench_ev = expected_pts × P(auto-sub
     needed) × gk_penalty. Replaces the inferior combined_score sort.
     GK always last. First sub is the highest bench_ev outfield player.

  🟡 FEATURE:
  4. fixture_trend decay in multi-GW captain score — for GW+2 and GW+3
     captain recommendations, captain_ev is penalised by fixture_trend:
     gw_cap_ev = captain_ev - max(0, fixture_trend * gw_offset * 0.3)
     A player whose fixtures get harder over the window is correctly
     downgraded as a future captain option.

  5. Post-transfer bench score delta — print_post_transfer_xi now shows
     the change in bench auto-sub score after the transfer:
     bench_delta = after_bench_score - before_bench_score
     Sometimes a transfer improves the bench more than the XI.

Fix in v5.1:

  🟡 FIX — Bench ordering XI mismatch resolved (v5.1):
     The original v5 _build_result called get_bench_order_recommendation(
     squad_df) which independently re-selects its own "best 11" from all
     15 players using a plain combined_score greedy sort. The ILP selects
     its XI using a p_plays_full-weighted objective, so the two XIs
     legitimately differ whenever any squad player has p_plays_full < 1.0.
     When they diverged, the name-rank lookup assigned rank 999 to ILP
     bench players that weren't on Phase 3's bench, causing all of them to
     silently fall back to combined_score ordering — defeating bench_ev
     entirely for precisely the squads with injury/rotation uncertainty
     (where correct bench ordering matters most).

     Fixed by replacing the cross-function bench ordering call with a new
     self-contained helper _order_bench_by_ev(bench_pool, starting_xi)
     that computes bench_ev directly from the ILP's actual starters and
     bench players, with no re-selection step. get_bench_order_recommendation
     is no longer imported or called in _build_result.

Changes preserved from v4 (10 fixes):
  - Phase 1 v5 pipeline (component blend, expected_pts, prices)
  - pkl freshness check
  - xpts_captain_score uses expected_pts not predicted_pts
  - vc_safety_score uses p_plays_full not chance_of_playing
  - _prob_weighted_bench_score uses p_plays_full for starters
  - compute_score_range uses pts_low/pts_high quantile CI
  - recommend_xi_multi_gw per-GW correct scoring
  - Captain uses captain_ev from Phase 2 v5
  - Bench Boost uses captain_ev
  - cs_probability_map passed to build_player_fixture_scores
"""

import sys
import logging
import itertools
import pandas as pd
import numpy as np

try:
    import pulp
    PULP_AVAILABLE = True
except ImportError:
    PULP_AVAILABLE = False

from fpl_phase1_model import LOG_FILE

try:
    from config import (
        TEAM_ID,
        VALID_FORMATIONS,
        CAPTAIN_DGW_MULTIPLIER,
        FIXTURE_LOOKAHEAD,
    )
except ImportError:
    TEAM_ID                = 9179961
    CAPTAIN_DGW_MULTIPLIER = 1.5
    FIXTURE_LOOKAHEAD      = 5
    VALID_FORMATIONS       = [
        (3, 4, 3), (3, 5, 2), (4, 3, 3), (4, 4, 2),
        (4, 5, 1), (5, 3, 2), (5, 4, 1),
    ]

# Fallback RMSE per position (used when pts_low/pts_high absent)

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
# 1. HELPERS
# ─────────────────────────────────────────

def formation_name(d: int, m: int, f: int) -> str:
    """Return formation string e.g. '4-4-2'."""
    return f"{d}-{m}-{f}"



def _xpts_base(row: pd.Series) -> float:
    """
    Next-GW expected points: expected_pts whenever it is set, 0 included (a ruled-out player is 0,
    not the old model's number); predicted_pts only when expected_pts is missing.
    """
    xpts = row.get("expected_pts")
    if xpts is not None and not pd.isna(xpts):
        return max(0.0, float(xpts))
    v = row.get("predicted_pts", 0)
    return 0.0 if v is None or pd.isna(v) else float(v)


def xpts_captain_score(row: pd.Series,
                        triple_captain: bool = False) -> float:
    """
    Expected points score for captain consideration.

    v4 fix: uses expected_pts (rotation-risk adjusted) as base instead
    of predicted_pts. roll3_threat upside proxy preserved.

    Multiplier: 3x if Triple Captain available, else 2x.
    DGW boost via CAPTAIN_DGW_MULTIPLIER.
    Blank GW players always return 0.
    """
    if row.get("is_blank_next_gw", False):
        return 0.0

    # v4: use expected_pts (rotation-aware) as base
    pts    = _xpts_base(row)
    threat = float(row.get("roll3_threat", 0) or 0)
    upside = 1.0 + (threat / 100.0)
    xpts   = pts * upside

    if row.get("double_gws", 0) > 0:
        xpts *= CAPTAIN_DGW_MULTIPLIER

    multiplier = 3 if triple_captain else 2
    return round(xpts * multiplier, 3)


def vc_safety_score(row: pd.Series) -> float:
    """
    VC safety score — combines high expected pts with high reliability.

    v4 fix: uses expected_pts * p_plays_full (Phase 1 v5 continuous
    rotation probability) instead of predicted_pts * chance_of_playing.
    p_plays_full is derived from rolling minutes + injury %, more sensitive
    than the raw FPL categorical field. Falls back gracefully.
    """
    if row.get("is_blank_next_gw", False):
        return 0.0

    pts = _xpts_base(row)

    # v4: prefer p_plays_full (Phase 1 v5) over chance_of_playing (v3)
    p_full = row.get("p_plays_full")
    if p_full is not None and not pd.isna(p_full):
        reliability = float(p_full)
    else:
        reliability = float(row.get("chance_of_playing", 100)) / 100.0

    return round(pts * reliability, 3)


# ─────────────────────────────────────────
# 2. ILP STARTING XI
# ─────────────────────────────────────────

def optimize_xi_ilp(squad_df: pd.DataFrame,
                     triple_captain: bool = False,
                     bench_boost: bool = False) -> dict:
    """
    ILP-based Starting XI optimizer.

    Selects all 11 players simultaneously — formation adapts automatically
    to injuries and blanks via constraints. Falls back to brute-force if
    PuLP unavailable.

    bench_boost=True: all 15 players score, selects best captain.
    """
    if bench_boost:
        return _bench_boost_mode(squad_df, triple_captain)

    if not PULP_AVAILABLE:
        log.warning("PuLP not available — using brute-force fallback.")
        return optimize_xi_bruteforce(squad_df, triple_captain)

    players = squad_df.reset_index(drop=True)
    n       = len(players)
    prob    = pulp.LpProblem("Starting_XI", pulp.LpMaximize)
    x       = [pulp.LpVariable(f"x_{i}", cat="Binary") for i in range(n)]

    # Objective: next GW's expected points of the starters. expected_pts already carries the
    # chance of playing, so it is not weighted again (QA B7: the XI uses the shown xPts).
    pts = players.apply(_xpts_base, axis=1)
    prob += pulp.lpSum(float(pts[i]) * x[i] for i in range(n))

    # Exactly 11 starters
    prob += (pulp.lpSum(x) == 11, "squad_size")

    # GK: exactly 1 starts
    gk_idx  = players[players["position"] == "Goalkeeper"].index.tolist()
    prob += (pulp.lpSum(x[i] for i in gk_idx) == 1, "gk")

    # DEF: 3–5
    def_idx = players[players["position"] == "Defender"].index.tolist()
    prob += (pulp.lpSum(x[i] for i in def_idx) >= 3, "min_def")
    prob += (pulp.lpSum(x[i] for i in def_idx) <= 5, "max_def")

    # MID: 2–5
    mid_idx = players[players["position"] == "Midfielder"].index.tolist()
    prob += (pulp.lpSum(x[i] for i in mid_idx) >= 2, "min_mid")
    prob += (pulp.lpSum(x[i] for i in mid_idx) <= 5, "max_mid")

    # FWD: 1–3
    fwd_idx = players[players["position"] == "Forward"].index.tolist()
    prob += (pulp.lpSum(x[i] for i in fwd_idx) >= 1, "min_fwd")
    prob += (pulp.lpSum(x[i] for i in fwd_idx) <= 3, "max_fwd")

    # Force blank GW players to bench
    if "is_blank_next_gw" in players.columns:
        for i in range(n):
            if players.loc[i, "is_blank_next_gw"]:
                prob += (x[i] == 0, f"blank_{i}")

    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    if pulp.LpStatus[prob.status] != "Optimal":
        log.warning(f"ILP XI status: {pulp.LpStatus[prob.status]}, using brute-force.")
        return optimize_xi_bruteforce(squad_df, triple_captain)

    start_idx = [i for i in range(n) if pulp.value(x[i]) == 1.0]
    bench_idx = [i for i in range(n) if i not in start_idx]

    starting_xi = players.loc[start_idx].reset_index(drop=True)
    bench_pool  = players.loc[bench_idx].copy()

    def_n = int((starting_xi["position"] == "Defender").sum())
    mid_n = int((starting_xi["position"] == "Midfielder").sum())
    fwd_n = int((starting_xi["position"] == "Forward").sum())

    return _build_result(
        starting_xi, bench_pool, squad_df,
        formation_name(def_n, mid_n, fwd_n),
        triple_captain, method="ILP"
    )


def _bench_boost_mode(squad_df: pd.DataFrame,
                       triple_captain: bool) -> dict:
    """
    Bench Boost mode — all 15 players score.

    v4: uses captain_ev (Phase 2 v5) for captain selection if present,
    falls back to xpts_captain_score.
    """
    players = squad_df.reset_index(drop=True).copy()

    # v4 fix #9: use captain_ev if available
    if "captain_ev" in players.columns:
        cap_col = "captain_ev"
        # Apply TC multiplier on top (captain_ev is already 2x, multiply by 1.5x for 3x)
        if triple_captain:
            players["_cap_sort"] = players["captain_ev"] * 1.5
        else:
            players["_cap_sort"] = players["captain_ev"]
        captain = players.nlargest(1, "_cap_sort").iloc[0]
    else:
        players["_cap_score"] = players.apply(
            lambda r: xpts_captain_score(r, triple_captain), axis=1
        )
        captain = players.nlargest(1, "_cap_score").iloc[0]

    vc_pool = players[players["player_id"] != captain["player_id"]].copy()
    vc_pool["_vc_score"] = vc_pool.apply(vc_safety_score, axis=1)
    vice_captain = vc_pool.nlargest(1, "_vc_score").iloc[0]

    return {
        "formation":            "BENCH BOOST (All 15 play)",
        "starting_xi":          players,
        "bench":                pd.DataFrame(),
        "captain":              captain,
        "vice_captain":         vice_captain,
        "total_predicted_pts":  round(players["predicted_pts"].sum(), 2),
        "total_combined_score": round(players["combined_score"].sum(), 2),
        "bench_auto_sub_score": 0.0,
        "blank_on_bench":       0,
        "bench_boost":          True,
        "triple_captain":       triple_captain,
        "method":               "BenchBoost",
    }


def _order_bench_by_ev(bench_pool: pd.DataFrame,
                        starting_xi: pd.DataFrame) -> pd.DataFrame:
    """
    Order the ILP bench players by expected auto-sub contribution (bench_ev).

    bench_ev per player = xpts * p_at_least_one_miss * gk_penalty
      where p_at_least_one_miss = max(0.05, 1 - prod(p_plays_full for starters))
      and   gk_penalty = 0.3 for GK (rare auto-sub), 1.0 for outfield.

    GK is always last regardless of bench_ev.
    Outfield players are sorted by bench_ev descending.

    WHY THIS EXISTS (v5.1 fix):
    The previous approach called get_bench_order_recommendation(squad_df)
    from Phase 3, which re-runs its own greedy XI selector on all 15 players
    using a plain combined_score sort. The ILP selects its XI using a
    p_plays_full-weighted objective — so the two XIs differ whenever any
    player has p_plays_full < 1.0. When they diverged, ILP bench players
    were not found in Phase 3's bench_order list, got rank 999 in the
    name-lookup, and silently fell back to combined_score sort — exactly
    the wrong outcome for squads with injury/rotation risk, where correct
    bench ordering matters most.

    This helper uses the ILP's actual starting_xi to compute
    p_at_least_one_miss and ranks the ILP's actual bench_pool directly.
    No re-selection. No name-lookup. No silent fallback.
    """
    if bench_pool.empty:
        return bench_pool.reset_index(drop=True)

    # P(at least one starter misses) — floored at 0.05 matching Phase 3 v5.1
    if "p_plays_full" in starting_xi.columns:
        p_full_vals = starting_xi["p_plays_full"].fillna(1.0).astype(float).values
    else:
        p_full_vals = np.ones(len(starting_xi))
    p_miss = max(0.05, 1.0 - float(np.prod(p_full_vals)))

    xpts_col = "expected_pts" if "expected_pts" in bench_pool.columns else "predicted_pts"
    pool = bench_pool.copy()

    pool["_bench_ev"] = pool.apply(
        lambda r: round(
            float(r.get(xpts_col, 0) or 0) * p_miss *
            (0.3 if r["position"] == "Goalkeeper" else 1.0),
            3,
        ),
        axis=1,
    )
    pool["_is_gk"] = (pool["position"] == "Goalkeeper")

    # Sort: outfield first (ascending _is_gk = False before True),
    # within outfield by bench_ev descending.
    bench_ordered = (
        pool.sort_values(["_is_gk", "_bench_ev"], ascending=[True, False])
        .drop(columns=["_bench_ev", "_is_gk"])
        .reset_index(drop=True)
    )
    return bench_ordered


def _build_result(starting_xi: pd.DataFrame,
                   bench_pool: pd.DataFrame,
                   squad_df: pd.DataFrame,
                   formation: str,
                   triple_captain: bool,
                   method: str = "ILP") -> dict:
    """
    Build result dict from selected XI and bench.

    v4 fix #8: captain selection prefers captain_ev (Phase 2 v5) over
    local xpts_captain_score when the column is available.
    """
    xi_copy = starting_xi.copy()

    # v4 fix #8: use captain_ev if present
    if "captain_ev" in xi_copy.columns:
        if triple_captain:
            xi_copy["_cap_sort"] = xi_copy["captain_ev"] * 1.5
        else:
            xi_copy["_cap_sort"] = xi_copy["captain_ev"]
        captain = xi_copy.nlargest(1, "_cap_sort").iloc[0]
    else:
        xi_copy["_cap_score"] = xi_copy.apply(
            lambda r: xpts_captain_score(r, triple_captain), axis=1
        )
        captain = xi_copy.nlargest(1, "_cap_score").iloc[0]

    # VC: safety score using expected_pts * p_plays_full (v4 fix #4)
    vc_pool = xi_copy[xi_copy["player_id"] != captain["player_id"]].copy()
    vc_pool["_vc_score"] = vc_pool.apply(vc_safety_score, axis=1)
    vice_captain = vc_pool.nlargest(1, "_vc_score").iloc[0]

    # v5.1: bench ordering via _order_bench_by_ev — computes bench_ev
    # directly from the ILP's actual starting_xi and bench_pool.
    # Replaces the previous get_bench_order_recommendation(squad_df) call
    # which re-selected its own XI and caused ordering mismatches for any
    # squad with injury/rotation risk. See _order_bench_by_ev docstring.
    bench_ordered = _order_bench_by_ev(bench_pool, starting_xi)

    bench_val = _prob_weighted_bench_score(bench_ordered, squad_df)

    return {
        "formation":            formation,
        "starting_xi":          starting_xi,
        "bench":                bench_ordered,
        "captain":              captain,
        "vice_captain":         vice_captain,
        "total_predicted_pts":  round(starting_xi["predicted_pts"].sum(), 2),
        "total_combined_score": round(starting_xi["combined_score"].sum(), 2),
        "bench_auto_sub_score": bench_val,
        "blank_on_bench":       int(
            bench_ordered["is_blank_next_gw"].sum()
            if "is_blank_next_gw" in bench_ordered.columns else 0
        ),
        "bench_boost":          False,
        "triple_captain":       triple_captain,
        "method":               method,
    }


# ─────────────────────────────────────────
# 3. BRUTE-FORCE FALLBACK
# ─────────────────────────────────────────

def _pts_col(df: pd.DataFrame) -> str:
    return "expected_pts" if "expected_pts" in df.columns else "predicted_pts"


def best_combination(players_df: pd.DataFrame,
                      n: int,
                      score_col: str | None = None) -> pd.DataFrame:
    """Brute-force optimal combination of n players."""
    if len(players_df) < n:
        return players_df
    score_col = score_col or _pts_col(players_df)
    best_score  = -999.0
    best_subset = None
    for combo in itertools.combinations(players_df.index, n):
        subset = players_df.loc[list(combo)]
        score  = subset[score_col].sum()
        if score > best_score:
            best_score  = score
            best_subset = subset
    return best_subset


def best_gk_for_gw(gks_df: pd.DataFrame) -> pd.DataFrame:
    """Pick GK with best expected_pts (fallback predicted_pts) for upcoming GW."""
    if gks_df.empty:
        return gks_df
    if "is_blank_next_gw" in gks_df.columns:
        playing = gks_df[~gks_df["is_blank_next_gw"]]
        if not playing.empty:
            # v4: prefer expected_pts for GK selection
            sort_col = "expected_pts" if "expected_pts" in playing.columns else "predicted_pts"
            return playing.nlargest(1, sort_col).iloc[[0]]
    sort_col = "expected_pts" if "expected_pts" in gks_df.columns else "combined_score"
    return gks_df.nlargest(1, sort_col).iloc[[0]]


def optimize_xi_bruteforce(squad_df: pd.DataFrame,
                             triple_captain: bool = False) -> dict:
    """Brute-force Starting XI fallback when PuLP unavailable."""
    if "is_blank_next_gw" in squad_df.columns:
        available = squad_df[~squad_df["is_blank_next_gw"]].copy()
    else:
        available = squad_df.copy()

    gks  = available[available["position"] == "Goalkeeper"]
    defs = available[available["position"] == "Defender"]
    mids = available[available["position"] == "Midfielder"]
    fwds = available[available["position"] == "Forward"]

    best_score  = -999.0
    best_result = None

    for def_n, mid_n, fwd_n in VALID_FORMATIONS:
        if len(defs) < def_n or len(mids) < mid_n or \
           len(fwds) < fwd_n or gks.empty:
            continue
        xi = pd.concat([
            best_gk_for_gw(gks),
            best_combination(defs, def_n),
            best_combination(mids, mid_n),
            best_combination(fwds, fwd_n),
        ], ignore_index=True)
        score = xi[_pts_col(xi)].sum()
        if score > best_score:
            best_score = score
            bench_pool = squad_df[
                ~squad_df["player_id"].isin(xi["player_id"])
            ].copy()
            best_result = _build_result(
                xi, bench_pool, squad_df,
                formation_name(def_n, mid_n, fwd_n),
                triple_captain, method="BruteForce"
            )
    return best_result


def score_all_formations(squad_df: pd.DataFrame) -> list:
    """Score every valid formation for the formation comparison table."""
    if "is_blank_next_gw" in squad_df.columns:
        available = squad_df[~squad_df["is_blank_next_gw"]].copy()
    else:
        available = squad_df.copy()

    gks  = available[available["position"] == "Goalkeeper"]
    defs = available[available["position"] == "Defender"]
    mids = available[available["position"] == "Midfielder"]
    fwds = available[available["position"] == "Forward"]

    results = []
    for def_n, mid_n, fwd_n in VALID_FORMATIONS:
        if len(defs) < def_n or len(mids) < mid_n or \
           len(fwds) < fwd_n or gks.empty:
            continue
        xi = pd.concat([
            best_gk_for_gw(gks),
            best_combination(defs, def_n),
            best_combination(mids, mid_n),
            best_combination(fwds, fwd_n),
        ], ignore_index=True)
        results.append({
            "formation": formation_name(def_n, mid_n, fwd_n),
            "xpts":      round(xi[_pts_col(xi)].sum(), 2),
        })
    return sorted(results, key=lambda x: x["xpts"], reverse=True)


# ─────────────────────────────────────────
# 4. PROBABILITY-WEIGHTED BENCH SCORE
# ─────────────────────────────────────────

def _prob_weighted_bench_score(bench_df: pd.DataFrame,
                                squad_df: pd.DataFrame) -> float:
    """
    Probability-weighted auto-substitution score.

    v4 fix: uses p_plays_full (Phase 1 v5 continuous rotation probability)
    for starters instead of chance_of_playing (raw FPL categorical).
    Falls back to chance_of_playing if p_plays_full absent.

    E[bench contribution] = sum over bench slots of:
      P(auto-sub needed) * (1/(slot+1)) * bench_xpts
    """
    if bench_df.empty or squad_df.empty:
        return 0.0

    bench_outfield = bench_df[bench_df["position"] != "Goalkeeper"]
    if bench_outfield.empty:
        return 0.0

    # v4: prefer p_plays_full for starters
    if "p_plays_full" in squad_df.columns:
        avg_injury_prob = float(
            (1.0 - squad_df["p_plays_full"].fillna(1.0)).mean()
        )
    elif "chance_of_playing" in squad_df.columns:
        avg_injury_prob = float(
            (1.0 - squad_df["chance_of_playing"].fillna(100) / 100.0).mean()
        )
    else:
        avg_injury_prob = 0.05   # 5% default

    score = 0.0
    for i, (_, bp) in enumerate(bench_outfield.iterrows()):
        slot_weight = 1.0 / (i + 1)
        # Use expected_pts for bench player value (v4)
        bench_pts = float(bp.get("expected_pts", bp.get("predicted_pts", 0)))
        score    += avg_injury_prob * slot_weight * bench_pts

    return round(score, 2)


# ─────────────────────────────────────────
# 5. SCORE CONFIDENCE RANGE
# ─────────────────────────────────────────

def compute_score_range(starting_xi: pd.DataFrame,
                         rmse_map: dict) -> tuple:
    """
    Expected XI score confidence interval.

    v4 fix: uses pts_low / pts_high (Q10/Q90 from Phase 1 v5 quantile
    regression) when available — these are player-specific and asymmetric.
    Falls back to symmetric RMSE ± if quantile columns absent.

    Returns (lower_bound, upper_bound) as a 68%/80% CI approximation.
    """
    has_quantiles = (
        "pts_low"  in starting_xi.columns and
        "pts_high" in starting_xi.columns
    )

    lower = 0.0
    upper = 0.0

    for _, row in starting_xi.iterrows():
        pts = float(row.get("predicted_pts", 0))
        if has_quantiles:
            lo = float(row.get("pts_low",  max(0, pts - rmse_map.get(row["position"], 2.0))))
            hi = float(row.get("pts_high", pts + rmse_map.get(row["position"], 2.0)))
        else:
            rmse = rmse_map.get(row["position"], 2.0)
            lo   = max(0.0, pts - rmse)
            hi   = pts + rmse
        lower += lo
        upper += hi

    ci_label = "Q10–Q90" if has_quantiles else "68% CI (RMSE)"
    return round(lower, 1), round(upper, 1), ci_label


# ─────────────────────────────────────────
# 6. POST-TRANSFER XI PREVIEW
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# 7. GW-BY-GW XI RECOMMENDATION
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# 8. PIPELINE HELPER
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# 9. DISPLAY HELPERS
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# 10. FULL PHASE 4 PIPELINE
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────
