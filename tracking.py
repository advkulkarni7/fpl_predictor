"""Weekly accuracy tracking of the live projections.

- save_snapshot(): every precompute run writes the next GW's projections to
  data/projections/gw{N}.csv, overwriting until that GW's deadline. After the deadline FPL marks
  the GW as current, next_gw moves on, and the file is frozen: the final pre-deadline copy.
- score_finished(): once a GW is finished and FPL has checked the data (bonus confirmed), its
  snapshot is scored against actual points by position and appended to data/model_tracking.csv.
  Each GW is scored once.
- A position is flagged when its ranking (Spearman, active players) has been below its
  two-season backtest average for 3 tracked GWs in a row.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DATA_DIR = Path(__file__).resolve().parent / "data"
PROJ_DIR = DATA_DIR / "projections"
TRACKING_CSV = DATA_DIR / "model_tracking.csv"

# Within-position rank correlation of the production predictor (per-position mix), active players,
# GW-weighted over the two backtest seasons: 2025/26 GW4-38 and 2026/27 GW4-15. Updated for the
# Phase 2 minutes model and midfield mix (docs/MODEL_CHECK.md, "Phase 2, item 2b").
TWO_SEASON_AVG = {"Goalkeeper": 0.352, "Defender": 0.449, "Midfielder": 0.535, "Forward": 0.565}
FLAG_RUN = 3
POSITIONS = list(TWO_SEASON_AVG)

SNAPSHOT_COLS = ["player_id", "player_name", "position", "team_name", "expected_pts", "pts_low", "pts_high",
                 "xpts_old", "xpts_v2", "ppg90", "xpts_source", "chance_of_playing"]
COMPARE = {"final": "expected_pts", "old": "xpts_old", "v2": "xpts_v2", "ppg90": "ppg90"}


def _deadline(bootstrap: dict, gw: int):
    ev = next((e for e in bootstrap["events"] if e["id"] == gw), None)
    return pd.Timestamp(ev["deadline_time"]) if ev else None


def save_snapshot(pred_df: pd.DataFrame, bootstrap: dict, next_gw: int, now: datetime | None = None) -> Path | None:
    """Write data/projections/gw{next_gw}.csv if next_gw's deadline has not passed."""
    now = pd.Timestamp(now or datetime.now(timezone.utc))
    dl = _deadline(bootstrap, next_gw)
    if dl is None or now >= dl:
        return None
    snap = pred_df[[c for c in SNAPSHOT_COLS if c in pred_df.columns]].copy()
    snap["active"] = pd.to_numeric(pred_df.get("roll3_mins", 0), errors="coerce").fillna(0).values > 0
    num = snap.select_dtypes("number").columns.drop("player_id", errors="ignore")
    snap[num] = snap[num].round(3)
    snap["gw"] = next_gw
    snap["generated_at"] = now.isoformat()
    PROJ_DIR.mkdir(parents=True, exist_ok=True)
    out = PROJ_DIR / f"gw{next_gw}.csv"
    snap.to_csv(out, index=False)
    return out


def _rho(x, y):
    if len(x) < 5:
        return np.nan
    r = spearmanr(x, y).correlation
    return float(r) if r == r else np.nan


def score_gw(snap: pd.DataFrame, actual: pd.Series, gw: int) -> pd.DataFrame:
    """Metrics by position for one GW. actual: total points per player_id in that GW."""
    s = snap.copy()
    s["actual"] = s["player_id"].map(actual).fillna(0.0)
    rows = []
    for pos in POSITIONS:
        g = s[s["position"] == pos]
        a = g[g["active"].astype(bool)]
        r = {"gw": gw, "position": pos, "n": len(g), "n_active": len(a),
             "pred_total": round(float(g["expected_pts"].sum()), 2),
             "actual_total": round(float(g["actual"].sum()), 2)}
        r["pred_vs_actual"] = round(r["pred_total"] / r["actual_total"], 3) if r["actual_total"] else np.nan
        r["mae_active"] = round(float((a["expected_pts"] - a["actual"]).abs().mean()), 3) if len(a) else np.nan
        for name, col in COMPARE.items():
            r[f"rank_{name}"] = round(_rho(a[col], a["actual"]), 4) if col in a.columns else np.nan
        r["two_season_avg"] = TWO_SEASON_AVG[pos]
        rows.append(r)
    return pd.DataFrame(rows)


def add_flags(track: pd.DataFrame) -> pd.DataFrame:
    """flag_below_avg: this GW and the previous FLAG_RUN - 1 tracked GWs all below the average."""
    t = track.sort_values(["position", "gw"]).copy()
    below = t["rank_final"] < t["two_season_avg"]
    t["flag_below_avg"] = (below.groupby(t["position"]).rolling(FLAG_RUN, min_periods=FLAG_RUN).sum()
                           .reset_index(level=0, drop=True) == FLAG_RUN)
    return t.sort_values(["gw", "position"]).reset_index(drop=True)


def score_finished(history_df: pd.DataFrame, bootstrap: dict) -> list[int]:
    """Score every finished, data-checked GW that has a snapshot and is not yet in the tracking file."""
    done = {e["id"] for e in bootstrap["events"] if e.get("finished") and e.get("data_checked")}
    track = pd.read_csv(TRACKING_CSV) if TRACKING_CSV.exists() else pd.DataFrame()
    scored = set(track["gw"].astype(int)) if not track.empty else set()
    new = []
    for f in sorted(PROJ_DIR.glob("gw*.csv")) if PROJ_DIR.exists() else []:
        gw = int(f.stem[2:])
        if gw not in done or gw in scored:
            continue
        actual = history_df[history_df["round"] == gw].groupby("player_id")["total_points"].sum()
        if actual.empty:
            continue
        track = pd.concat([track, score_gw(pd.read_csv(f), actual, gw)], ignore_index=True)
        new.append(gw)
    if new:
        add_flags(track).to_csv(TRACKING_CSV, index=False)
    return new


def flagged_positions(track: pd.DataFrame) -> list[str]:
    """Positions flagged on their latest tracked GW."""
    if track is None or track.empty or "flag_below_avg" not in track.columns:
        return []
    last = track.sort_values("gw").groupby("position").tail(1)
    return sorted(last.loc[last["flag_below_avg"].astype(bool), "position"].tolist())
