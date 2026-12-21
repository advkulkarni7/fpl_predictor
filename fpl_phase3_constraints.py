"""
FPL AI Assistant: squad checks, differentials, team value per GW and the season's periods.

What the app still uses from the old phase-3 module; the transfer engine moved to transfer_maths.py.
(The Monte Carlo captain, "captaincy vs the average manager" and the squad value breakdown were removed
on 19 Dec 2026: wrong maths or a duplicate of My Squad's money table.)
  validate_squad                       squad-rule check (My Squad warning)
  get_differential_picks               low-ownership picks on points over the horizon (Transfer Planner, Scout)
  track_squad_value                    team value and bank per GW (Season Tracker)
"""

import logging

import pandas as pd
import numpy as np

try:
    from config import SQUAD_SIZE, MAX_PER_CLUB, POSITION_LIMITS, DIFFERENTIAL_THRESH
except ImportError:
    SQUAD_SIZE          = 15
    MAX_PER_CLUB        = 3
    POSITION_LIMITS     = {"Goalkeeper": 2, "Defender": 5, "Midfielder": 5, "Forward": 3}
    DIFFERENTIAL_THRESH = 15

log = logging.getLogger(__name__)


# ─────────────────────────────────────────
# 1. SQUAD VALIDATION
# ─────────────────────────────────────────


def validate_squad(squad_df: pd.DataFrame) -> list:
    """Check squad against FPL rules. Returns violations list."""
    violations = []
    if len(squad_df) != SQUAD_SIZE:
        violations.append(
            f"Squad has {len(squad_df)} players (must be {SQUAD_SIZE})"
        )
    pos_counts = squad_df["position"].value_counts()
    for pos, limit in POSITION_LIMITS.items():
        count = pos_counts.get(pos, 0)
        if count != limit:
            violations.append(f"{pos}: {count} players (must be {limit})")
    club_counts = squad_df["team_name"].value_counts()
    for club, count in club_counts[club_counts > MAX_PER_CLUB].items():
        violations.append(f"{club}: {count} players (max {MAX_PER_CLUB})")
    return violations


# ─────────────────────────────────────────
# 12. DIFFERENTIAL PICKS
# ─────────────────────────────────────────

def get_differential_picks(other_enriched: pd.DataFrame,
                             bootstrap: dict,
                             top_n: int = 5) -> pd.DataFrame:
    """Low-ownership (<DIFFERENTIAL_THRESH%) high-value transfer targets."""
    players_raw   = bootstrap["elements"]
    ownership_map = {
        p["id"]: float(p.get("selected_by_percent", 0) or 0)
        for p in players_raw
    }
    enriched = other_enriched.copy()
    enriched["ownership_pct"] = enriched["player_id"].map(ownership_map).fillna(0)
    differentials = enriched[enriched["ownership_pct"] < DIFFERENTIAL_THRESH].copy()
    # The app's value measure (transfer_maths.add_value_columns): points over the horizon, likely starters only.
    if "likely_starter" in differentials.columns:
        differentials = differentials[differentials["likely_starter"]]
    if differentials.empty:
        return pd.DataFrame()
    base = "pts_horizon" if "pts_horizon" in differentials.columns else "combined_score"
    differentials["differential_score"] = (
        differentials[base] *
        (1 + (DIFFERENTIAL_THRESH - differentials["ownership_pct"]) / 100)
    ).round(2)
    cols = [c for c in [
        "player_name","team_name","position","price",
        "expected_pts","pts_horizon","value_horizon","fixture_run_label",
        "ownership_pct","differential_score",
    ] if c in differentials.columns]
    return (
        differentials.sort_values("differential_score", ascending=False)
        .head(top_n)[cols].reset_index(drop=True)
    )


# ─────────────────────────────────────────
# 13. SQUAD VALUE TRACKER
# ─────────────────────────────────────────

def track_squad_value(value_history: list) -> dict:
    """
    Team value GW-by-GW from entry/{id}/history/ rows
    ({"gw", "value", "bank"} in £M; value includes the bank).
    Baseline is the first GW in the history (GW1, or the GW the team joined).
    """
    rows = sorted(
        (r for r in (value_history or []) if r.get("gw") is not None),
        key=lambda r: int(r["gw"]),
    )
    if not rows:
        return {}
    history = {str(int(r["gw"])): round(float(r["value"]), 1) for r in rows}
    bank_history = {str(int(r["gw"])): round(float(r.get("bank", 0.0)), 1) for r in rows}
    gws = list(history.keys())
    weekly_changes = {
        gws[i]: round(history[gws[i]] - history[gws[i - 1]], 1) for i in range(1, len(gws))
    }
    return {
        "current_value":  history[gws[-1]],
        "current_bank":   bank_history[gws[-1]],
        "baseline_value": history[gws[0]],
        "baseline_gw":    int(gws[0]),
        "current_gw":     int(gws[-1]),
        "total_change":   round(history[gws[-1]] - history[gws[0]], 1),
        "history":        history,
        "bank_history":   bank_history,
        "weekly_changes": weekly_changes,
    }


PERIOD_GWS = 5   # "last 5 vs prior 5": FPL managers' usual form window


def last_vs_prior(history_rows: list, last_finished: int, n: int = PERIOD_GWS) -> dict | None:
    """Your last n finished GWs against the n before them, from entry/{id}/history/ "current" rows:
    {"last", "prior"}, each {"gws": (first, last), "avg_points", "hits", "avg_bench", "rank_start",
    "rank_end", "rank_change"} (rank_change > 0: climbed; None without the GW before the period).
    Points are FPL's GW points before hits; hits are the points paid. None under 2n finished GWs."""
    rows = sorted((r for r in history_rows or [] if r.get("event") is not None
                   and int(r["event"]) <= int(last_finished)), key=lambda r: int(r["event"]))
    if len(rows) < 2 * n:
        return None

    def period(start: int) -> dict:
        part = rows[start:start + n]
        before = rows[start - 1]["overall_rank"] if start > 0 else None
        end = part[-1]["overall_rank"]
        return {"gws": (int(part[0]["event"]), int(part[-1]["event"])),
                "avg_points": round(float(np.mean([r["points"] for r in part])), 1),
                "hits": int(sum(int(r.get("event_transfers_cost") or 0) for r in part)),
                "avg_bench": round(float(np.mean([r.get("points_on_bench") or 0 for r in part])), 1),
                "rank_start": before, "rank_end": end,
                "rank_change": int(before) - int(end) if before and end else None}

    return {"last": period(len(rows) - n), "prior": period(len(rows) - 2 * n)}



# ─────────────────────────────────────────
# 14. TRANSFER HISTORY TRACKER
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# 15. VALID SINGLE TRANSFERS (GREEDY)
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# 16. VALID 2-TRANSFER COMBINATIONS
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# 17. TRANSFER SUMMARY REPORT
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# 18. DISPLAY HELPERS
# ─────────────────────────────────────────



# ─────────────────────────────────────────
# 19. PIPELINE HELPER
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# 20. FULL PHASE 3 PIPELINE
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────

