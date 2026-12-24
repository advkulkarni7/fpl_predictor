"""Weekly accuracy tracking of the live projections.

- save_snapshot(): every precompute run writes the next GW's projections to
  data/projections/<season>/gw{N}.csv (e.g. 2026-27/gw16.csv), overwriting until that GW's deadline. After the deadline FPL marks
  the GW as current, next_gw moves on, and the file is frozen: the final pre-deadline copy.
- score_finished(): once a GW is finished and FPL has checked the data (bonus confirmed), its
  snapshot is scored against actual points by position and appended to data/model_tracking.csv
  (one row per season, GW and position). Each season's GW is scored once.
- The snapshot also keeps the projection made for GW N+3 (GW+4, proj_plus4); once GW N+3 is
  finished it is scored too (tracking rows with horizon 4), so the weeks the 5-GW
  transfer gains rely on are tracked as well.
- A position is flagged when its ranking (Spearman, active players) has been below its
  two-season backtest average for 3 tracked GWs in a row.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import fpl_season

DATA_DIR = Path(__file__).resolve().parent / "data"
PROJ_DIR = DATA_DIR / "projections"
TRACKING_CSV = DATA_DIR / "model_tracking.csv"

# Within-position rank correlation of the production predictor (per-position mix), active players,
# GW-weighted over the two backtest seasons: 2025/26 GW4-38 and 2026/27 GW4-15. Updated for finish phase 3's model
# (club start chances, keepers, save rate; docs/MODEL_CHECK.md; was 0.352 / 0.449 / 0.535 / 0.565).
TWO_SEASON_AVG = {"Goalkeeper": 0.360, "Defender": 0.450, "Midfielder": 0.536, "Forward": 0.568}
# The same for the GW+4 projection (v2, weeks cut at the deadline 4 GWs earlier; wrap-up item 8,
# analysis/exp_horizon.py).
TWO_SEASON_AVG_PLUS4 = {"Goalkeeper": 0.234, "Defender": 0.345, "Midfielder": 0.389, "Forward": 0.432}
FLAG_RUN = 3
POSITIONS = list(TWO_SEASON_AVG)

SNAPSHOT_COLS = ["player_id", "player_name", "position", "team_name", "expected_pts", "pts_low", "pts_high",
                 "xpts_old", "xpts_v2", "ppg90", "xpts_source", "chance_of_playing"]
COMPARE = {"final": "expected_pts", "old": "xpts_old", "v2": "xpts_v2", "ppg90": "ppg90"}


def season_of(bootstrap: dict) -> str:
    """'2026-27' for a bootstrap whose first GW deadline is in 2026 (fpl_season.season_of)."""
    return fpl_season.season_of(bootstrap["events"])


def migrate_legacy_snapshots(bootstrap: dict) -> list[str]:
    """Move snapshots saved before seasons had folders (data/projections/gw{N}.csv) into this
    season's folder, if they were generated this season; older ones go to a 'legacy' folder."""
    moved = []
    if not PROJ_DIR.exists():
        return moved
    season = season_of(bootstrap)
    start = pd.Timestamp(bootstrap["events"][0]["deadline_time"]) - pd.Timedelta(days=60)
    for f in sorted(PROJ_DIR.glob("gw*.csv")):
        gen = pd.read_csv(f, usecols=lambda c: c == "generated_at", nrows=1)
        ts = pd.Timestamp(gen["generated_at"].iloc[0]) if "generated_at" in gen.columns and len(gen) else None
        dest = PROJ_DIR / (season if ts is not None and ts >= start else "legacy")
        dest.mkdir(parents=True, exist_ok=True)
        f.rename(dest / f.name)
        moved.append(f"{dest.name}/{f.name}")
    return moved


def _deadline(bootstrap: dict, gw: int):
    ev = next((e for e in bootstrap["events"] if e["id"] == gw), None)
    return pd.Timestamp(ev["deadline_time"]) if ev else None


def save_snapshot(pred_df: pd.DataFrame, bootstrap: dict, next_gw: int, now: datetime | None = None) -> Path | None:
    """Write data/projections/<season>/gw{next_gw}.csv if next_gw's deadline has not passed."""
    now = pd.Timestamp(now or datetime.now(timezone.utc))
    dl = _deadline(bootstrap, next_gw)
    if dl is None or now >= dl:
        return None
    snap = pred_df[[c for c in SNAPSHOT_COLS if c in pred_df.columns]].copy()
    plus4 = f"proj_gw{next_gw + 3}"
    if plus4 in pred_df.columns:
        snap["proj_plus4"] = pd.to_numeric(pred_df[plus4], errors="coerce").values
        snap["plus4_gw"] = next_gw + 3
    snap["active"] = pd.to_numeric(pred_df.get("roll3_mins", 0), errors="coerce").fillna(0).values > 0
    num = snap.select_dtypes("number").columns.drop("player_id", errors="ignore")
    snap[num] = snap[num].round(3)
    season = season_of(bootstrap)
    snap["season"] = season
    snap["gw"] = next_gw
    snap["generated_at"] = now.isoformat()
    folder = PROJ_DIR / season
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"gw{next_gw}.csv"
    snap.to_csv(out, index=False)
    return out


def _rho(x, y):
    if len(x) < 5:
        return np.nan
    r = spearmanr(x, y).correlation
    return float(r) if r == r else np.nan


def score_gw(snap: pd.DataFrame, actual: pd.Series, gw: int, season: str = "", col: str = "expected_pts",
             horizon: int = 1) -> pd.DataFrame:
    """Metrics by position for one GW. actual: total points per player_id in that GW. col: the
    projection scored (expected_pts for next GW, proj_plus4 for the GW+4 projection)."""
    s = snap.copy()
    if col != "expected_pts":
        s["expected_pts"] = s[col]
    s["actual"] = s["player_id"].map(actual).fillna(0.0)
    rows = []
    for pos in POSITIONS:
        g = s[s["position"] == pos]
        a = g[g["active"].astype(bool)]
        r = {"season": season, "gw": gw, "horizon": horizon, "position": pos, "n": len(g), "n_active": len(a),
             "pred_total": round(float(g["expected_pts"].sum()), 2),
             "actual_total": round(float(g["actual"].sum()), 2)}
        r["pred_vs_actual"] = round(r["pred_total"] / r["actual_total"], 3) if r["actual_total"] else np.nan
        r["mae_active"] = round(float((a["expected_pts"] - a["actual"]).abs().mean()), 3) if len(a) else np.nan
        for name, c in COMPARE.items():
            r[f"rank_{name}"] = (round(_rho(a[c], a["actual"]), 4) if c in a.columns and horizon == 1
                                 else (round(_rho(a["expected_pts"], a["actual"]), 4) if name == "final" else np.nan))
        r["two_season_avg"] = (TWO_SEASON_AVG if horizon == 1 else TWO_SEASON_AVG_PLUS4)[pos]
        rows.append(r)
    return pd.DataFrame(rows)


def add_flags(track: pd.DataFrame) -> pd.DataFrame:
    """flag_below_avg: this GW and the previous FLAG_RUN - 1 tracked GWs all below the average."""
    t = track.copy()
    if "season" not in t.columns:
        t["season"] = ""
    if "horizon" not in t.columns:
        t["horizon"] = 1
    t["flag_below_avg"] = False
    h1 = t[t["horizon"] == 1].sort_values(["position", "season", "gw"])
    below = h1["rank_final"] < h1["two_season_avg"]
    h1_flag = (below.groupby(h1["position"]).rolling(FLAG_RUN, min_periods=FLAG_RUN).sum()
               .reset_index(level=0, drop=True) == FLAG_RUN)
    t.loc[h1_flag.index, "flag_below_avg"] = h1_flag
    return t.sort_values(["season", "gw", "horizon", "position"]).reset_index(drop=True)


def score_finished(history_df: pd.DataFrame, bootstrap: dict) -> list[int]:
    """Score every finished, data-checked GW of this season that has a snapshot and is not yet in
    the tracking file. Only this season's folder is read: FPL's GW numbers restart each season."""
    season = season_of(bootstrap)
    done = {e["id"] for e in bootstrap["events"] if e.get("finished") and e.get("data_checked")}
    track = pd.read_csv(TRACKING_CSV) if TRACKING_CSV.exists() else pd.DataFrame()
    if not track.empty and "season" not in track.columns:
        track["season"] = ""
    if not track.empty and "horizon" not in track.columns:
        track["horizon"] = 1
    scored = (set(zip(track["season"].astype(str), track["gw"].astype(int), track["horizon"].astype(int)))
              if not track.empty else set())
    folder = PROJ_DIR / season
    new = []
    for f in sorted(folder.glob("gw*.csv")) if folder.exists() else []:
        gw = int(f.stem[2:])
        snap = None
        targets = [(gw, "expected_pts", 1)]
        head = pd.read_csv(f, nrows=1)
        if "plus4_gw" in head.columns and pd.notna(head["plus4_gw"].iloc[0]):
            targets.append((int(head["plus4_gw"].iloc[0]), "proj_plus4", 4))
        for g, col, hz in targets:
            if g not in done or (season, g, hz) in scored:
                continue
            actual = history_df[history_df["round"] == g].groupby("player_id")["total_points"].sum()
            if actual.empty:
                continue
            snap = pd.read_csv(f) if snap is None else snap
            track = pd.concat([track, score_gw(snap, actual, g, season, col, hz)], ignore_index=True)
            if hz == 1:
                new.append(g)
    if new:
        add_flags(track).to_csv(TRACKING_CSV, index=False)
    return new


def flagged_positions(track: pd.DataFrame) -> list[str]:
    """Positions flagged on their latest tracked GW."""
    if track is None or track.empty or "flag_below_avg" not in track.columns:
        return []
    if "horizon" in track.columns:
        track = track[track["horizon"] == 1]
    order = ["season", "gw"] if "season" in track.columns else ["gw"]
    last = track.sort_values(order).groupby("position").tail(1)
    return sorted(last.loc[last["flag_below_avg"].astype(bool), "position"].tolist())
