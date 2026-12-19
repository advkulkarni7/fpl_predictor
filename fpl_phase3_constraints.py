"""
FPL AI Assistant: squad checks, captaincy simulation, squad value and differentials.

What the app still uses from the old phase-3 module; the transfer engine moved to transfer_maths.py.
  validate_squad                       squad-rule check (My Squad warning)
  run_monte_carlo_captain              captaincy simulation (My Squad)
  get_captaincy_differential_analysis  captaincy vs the field (My Squad)
  get_squad_value_breakdown            selling price per player (My Squad)
  get_differential_picks               low-ownership picks on 5-GW points (Transfer Planner, Scout)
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

# Monte Carlo simulations for captain EV and transfer uncertainty
MONTE_CARLO_N       = 1000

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
# 2. ILP OPTIMAL TRANSFERS
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# 3. MULTI-GW HORIZON TRANSFER PLANNER  (new in v5)
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# 4. MONTE CARLO CAPTAIN EV  (new in v5)
# ─────────────────────────────────────────

def run_monte_carlo_captain(my_team_enriched: pd.DataFrame,
                             n_simulations: int = MONTE_CARLO_N) -> list:
    """
    Item 2: Monte Carlo simulation for captain selection.

    Uses triangular distribution [pts_low, predicted_pts, pts_high] from
    Phase 1 v5 quantile regression. For each simulation, each player's score
    is sampled independently; the player with the highest doubled score wins
    the captaincy decision for that simulation.

    Outputs per captainable player:
    - win_prob:              P(this player is optimal captain) across simulations
    - expected_captain_gain: average extra pts from captaining vs not captaining
    - mean_captained_pts:    average doubled score in simulations

    Falls back to deterministic 2*expected_pts if pts_low/pts_high absent.
    """
    captainable = my_team_enriched[
        ~my_team_enriched.get("is_blank_next_gw",
            pd.Series(False, index=my_team_enriched.index))
    ].copy() if "is_blank_next_gw" in my_team_enriched.columns else my_team_enriched.copy()

    if captainable.empty:
        captainable = my_team_enriched.copy()

    has_intervals = (
        "pts_low"  in captainable.columns and
        "pts_high" in captainable.columns
    )

    rng     = np.random.default_rng(42)   # reproducible
    players = captainable.reset_index(drop=True)
    n_p     = len(players)

    if has_intervals:
        # Triangular distribution: mode = expected_pts, a = pts_low, b = pts_high
        xpts_col = "expected_pts" if "expected_pts" in players.columns else "predicted_pts"
        modes = players[xpts_col].astype(float).values
        lows  = players["pts_low"].astype(float).values
        highs = players["pts_high"].astype(float).values

        # Clip to ensure a <= mode <= b
        lows  = np.minimum(lows,  modes)
        highs = np.maximum(highs, modes)

        # Sample triangular: shape (n_simulations, n_players)
        samples = np.zeros((n_simulations, n_p))
        for j in range(n_p):
            if highs[j] - lows[j] < 1e-9:
                samples[:, j] = modes[j]
            else:
                c_val = (modes[j] - lows[j]) / (highs[j] - lows[j])
                c_val = float(np.clip(c_val, 0.0, 1.0))
                samples[:, j] = rng.triangular(
                    left=float(lows[j]),
                    mode=float(modes[j]),
                    right=float(highs[j]),
                    size=n_simulations,
                )
        # Doubled scores
        doubled = samples * 2.0
        # Best captain per simulation
        best_cap_idx = np.argmax(doubled, axis=1)   # shape (n_simulations,)
    else:
        # Deterministic fallback: just use 2*expected_pts
        xpts_col = "expected_pts" if "expected_pts" in players.columns else "predicted_pts"
        ev_vals  = players[xpts_col].astype(float).values
        doubled  = (ev_vals * 2.0).reshape(1, -1).repeat(n_simulations, axis=0)
        best_cap_idx = np.argmax(doubled, axis=1)
        samples  = ev_vals.reshape(1, -1).repeat(n_simulations, axis=0)

    # Aggregate per player
    results = []
    for j in range(n_p):
        win_count            = int((best_cap_idx == j).sum())
        win_prob             = round(win_count / n_simulations, 3)
        mean_cap_pts         = round(float(doubled[:, j].mean()), 2)
        # Captain gain = captained_score - average_non_captain_score
        # Average opponent score = mean of max(all other players doubled scores) per sim
        other_best           = np.max(
            np.delete(doubled, j, axis=1), axis=1
        ) if n_p > 1 else np.zeros(n_simulations)
        captain_gain_sims    = doubled[:, j] - other_best
        expected_captain_gain = round(float(captain_gain_sims.mean()), 2)

        row = players.iloc[j]
        results.append({
            "player_name":          row["player_name"],
            "position":             row["position"],
            "team_name":            row["team_name"],
            "win_prob":             win_prob,
            "expected_captain_gain": expected_captain_gain,
            "mean_captained_pts":   mean_cap_pts,
            "captain_ev":           float(row.get("captain_ev", mean_cap_pts)),
            "fixture_run":          row.get("fixture_run_label", "?"),
            "is_home":              bool(row.get("is_home_next_gw", False)),
            "double_gws":           int(row.get("double_gws", 0)),
        })

    results.sort(key=lambda x: x["win_prob"], reverse=True)
    return results


# ─────────────────────────────────────────
# 5. BENCH OPTIMIZATION  (new in v5)
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# 6. HIT TRANSFER ANALYSIS
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# 7. ROLLING FREE TRANSFER ADVICE
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# 8. CAPTAINCY DIFFERENTIAL ANALYSIS  (new in v5)
# ─────────────────────────────────────────

def get_captaincy_differential_analysis(my_team_enriched: pd.DataFrame,
                                         bootstrap: dict) -> list:
    """
    Item 6: Captain gain vs the average manager in the game.

    The average FPL manager overwhelmingly caps the highest-owned player
    (Haaland/Salah/etc). If 60% of managers cap Player X, and you cap
    Player Y instead, your differential gain is:
      diff_gain = your_captain_ev - field_weighted_ev

    where field_weighted_ev = sum(ownership * captain_ev) / sum(ownership)
    across ALL players in the game (not just your squad).

    Positive diff_gain → captaining this player GAINS you rank vs the field.
    Negative → you lose rank vs average managers.

    Returns list sorted by differential_gain descending.
    """
    players_raw   = bootstrap["elements"]
    ownership_map = {
        p["id"]: float(p.get("selected_by_percent", 0) or 0)
        for p in players_raw
    }

    captainable = my_team_enriched[
        ~my_team_enriched.get("is_blank_next_gw",
            pd.Series(False, index=my_team_enriched.index))
    ].copy() if "is_blank_next_gw" in my_team_enriched.columns else my_team_enriched.copy()

    if captainable.empty:
        captainable = my_team_enriched.copy()

    xpts_col = "expected_pts" if "expected_pts" in captainable.columns else "predicted_pts"

    # Field-weighted captain EV: estimated average FPL manager's captain score
    # Using ownership as proxy for captaincy frequency (high-owned players are captained more)
    # We approximate: P(manager caps player X) ≈ ownership_pct / 100
    # so field_ev = sum(P(caps X) * captain_ev(X)) normalised across all field players
    # Simplified to just the top 10 most owned players in the game for tractability
    top_owned   = sorted(players_raw, key=lambda p: float(p.get("selected_by_percent",0) or 0), reverse=True)[:20]
    field_ev_num = 0.0
    field_ev_den = 0.0
    for p in top_owned:
        own     = float(p.get("selected_by_percent", 0) or 0)
        now_pts = float(p.get("form", 0) or 0) * 2  # rough proxy for captain EV from form
        field_ev_num += own * now_pts
        field_ev_den += own

    # Better: use our own captainable players' EV weighted by ownership as proxy
    # for average manager decision (most managers cap from a small pool)
    squad_field_ev_num = 0.0
    squad_field_ev_den = 0.0
    for _, row in captainable.iterrows():
        own     = ownership_map.get(int(row["player_id"]), 0)
        cap_ev  = float(row.get("captain_ev", float(row[xpts_col]) * 2))
        squad_field_ev_num += own * cap_ev
        squad_field_ev_den += own

    if squad_field_ev_den > 0:
        field_captain_ev = squad_field_ev_num / squad_field_ev_den
    else:
        field_captain_ev = float(captainable[xpts_col].max()) * 2

    results = []
    for _, row in captainable.iterrows():
        own     = ownership_map.get(int(row["player_id"]), 0)
        cap_ev  = float(row.get("captain_ev", float(row[xpts_col]) * 2))
        diff_gain = round(cap_ev - field_captain_ev, 2)

        results.append({
            "player_name":       row["player_name"],
            "position":          row["position"],
            "team_name":         row["team_name"],
            "ownership_pct":     own,
            "captain_ev":        round(cap_ev, 2),
            "field_captain_ev":  round(field_captain_ev, 2),
            "differential_gain": diff_gain,
            "fixture_run":       row.get("fixture_run_label", "?"),
            "is_home":           bool(row.get("is_home_next_gw", False)),
            "is_differential":   own < DIFFERENTIAL_THRESH,
        })

    results.sort(key=lambda x: x["differential_gain"], reverse=True)
    return results


# ─────────────────────────────────────────
# 9. WILDCARD OPTIMISATION
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# 10. FREE HIT SQUAD BUILDER
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# 11. SQUAD VALUE BREAKDOWN
# ─────────────────────────────────────────

def get_squad_value_breakdown(my_team_enriched: pd.DataFrame,
                               bootstrap: dict,
                               team_data: dict) -> pd.DataFrame:
    """
    Show each player's sell value vs predicted pts.
    Uses selling_price from picks (FPL profit rule applied).
    """
    players_raw   = bootstrap["elements"]
    now_price_map = {p["id"]: p["now_cost"] / 10 for p in players_raw}
    sell_price_map: dict = {}
    if isinstance(team_data, dict) and "picks" in team_data:
        for pick in team_data.get("picks", []):
            pid = pick.get("element")
            sp  = pick.get("selling_price")
            if pid and sp is not None:
                sell_price_map[pid] = sp / 10

    rows = []
    for _, player in my_team_enriched.iterrows():
        pid        = int(player["player_id"])
        now_price  = now_price_map.get(pid, player["price"])
        # selling price: picks (authenticated API only) > computed from transfers > current price
        sell_price = sell_price_map.get(pid, player.get("sell_price", now_price))
        if sell_price != sell_price:   # NaN
            sell_price = now_price
        rows.append({
            "player_name":    player["player_name"],
            "position":       player["position"],
            "team_name":      player["team_name"],
            "now_price":      now_price,
            "sell_price":     sell_price,
            "predicted_pts":  player["predicted_pts"],
            "expected_pts":   float(player.get("expected_pts", player["predicted_pts"])),
            "combined_score": player["combined_score"],
            "fixture_run":    player.get("fixture_run_label", "?"),
            "is_blank":       player.get("is_blank_next_gw", False),
        })

    df = pd.DataFrame(rows)
    df["total_sell_value"] = df["sell_price"].sum()
    return df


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
    # The app's value measure (transfer_maths.add_value_columns): 5-GW points, likely starters only.
    if "likely_starter" in differentials.columns:
        differentials = differentials[differentials["likely_starter"]]
    if differentials.empty:
        return pd.DataFrame()
    base = "pts_5gw" if "pts_5gw" in differentials.columns else "combined_score"
    differentials["differential_score"] = (
        differentials[base] *
        (1 + (DIFFERENTIAL_THRESH - differentials["ownership_pct"]) / 100)
    ).round(2)
    cols = [c for c in [
        "player_name","team_name","position","price",
        "expected_pts","pts_5gw","value_5gw","fixture_run_label",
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

