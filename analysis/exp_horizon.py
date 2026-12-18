"""Wrap-up item 8: how accurate are weeks 2-8 (used by 5-GW transfer gains and the chip planner)?

For each starting GW k, the data is cut at GW k's deadline (no later matches, no FPL news), a
bootstrap is synthesised from it (each player's club as of then), and v2 projects GW k .. k+7 the
way production does (live path, as_of = k). Each week is scored against actual points:
  - within-position rank correlation, active players (minutes in the 3 GWs before k), per
    start x horizon x position cell, averaged over starts
  - predicted / actual totals for active players
  - the same for a flat baseline that carries week 1's projection to every week
  - the 5-week sum (weeks 1-5) against actual 5-week points, as the transfer planner uses it

  .venv\\Scripts\\python analysis\\exp_horizon.py
"""
import copy
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
warnings.filterwarnings("ignore")
import fpl_model_v2 as mv  # noqa: E402
import backtest as bt  # noqa: E402

OUT = HERE / "out"
STARTS = {"2025-26": list(range(4, 32, 3)), "2026-27": list(range(4, 9))}
H = 8
ETYPE = {"GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}


def cut(d, k):
    """Data as it stood at GW k's deadline, with a synthetic bootstrap (club as of then, no news)."""
    before = d.deadlines[k]
    c = copy.copy(d)
    c.pm = d.pm[d.pm["kickoff"] < before].copy()
    c.tm = d.tm[d.tm["kickoff"] < before].copy()
    last = c.pm.sort_values("kickoff").groupby("player_id").tail(1).set_index("player_id")
    c.boot = {"elements": [{"id": int(pid), "team": int(r.team), "element_type": ETYPE[r.pos],
                            "chance_of_playing_next_round": None, "status": "a", "penalties_order": None}
                           for pid, r in last.iterrows()]}
    return c


def actual_points(d):
    return d.pm.groupby(["player_id", "round"])["total_points"].sum()


def run_season(season):
    d = bt.data_for(season)
    act = actual_points(d)
    last_gw = int(d.fixtures["event"].max())
    rows = []
    for k in STARTS[season]:
        t = time.time()
        c = cut(d, k)
        m = mv.ModelV2(c)
        mm = mv.fit_minutes_models(m.feat, k)
        recent = c.pm[(c.pm["round"] >= k - 3) & (c.pm["minutes"] > 0)]["player_id"].unique()
        for h in range(H):
            g = k + h
            if g > last_gw:
                break
            r, _ = m.predict_gw(g, live=True, minutes_models=mm, as_of_gw=k, odds_weight=0.0)
            x = r.groupby(["player_id", "pos"])["xpts"].sum().reset_index()
            x["actual"] = [act.get((p, g), 0.0) for p in x.player_id]
            x["active"] = x.player_id.isin(recent)
            x["start"], x["h"], x["gw"] = k, h + 1, g
            rows.append(x)
        print(f"  [{season}] start GW{k}: {time.time() - t:.0f}s", flush=True)
    R = pd.concat(rows, ignore_index=True)
    w1 = R[R.h == 1].set_index(["start", "player_id"])["xpts"]
    R["flat"] = [w1.get((s, p), np.nan) for s, p in zip(R.start, R.player_id)]
    R["season"] = season
    return R


def rho(a, b):
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 8:
        return np.nan
    v = spearmanr(a[ok], b[ok]).correlation
    return v if v == v else np.nan


def summarise(R):
    out = []
    A = R[R.active]
    for (season, h), g in A.groupby(["season", "h"]):
        cells = [(rho(c.xpts.values, c.actual.values), rho(c.flat.values, c.actual.values))
                 for _, c in g.groupby(["start", "pos"])]
        cells = np.array(cells, dtype=float)
        out.append({"season": season, "week": int(h), "rank_v2": round(np.nanmean(cells[:, 0]), 4),
                    "rank_flat_week1": round(np.nanmean(cells[:, 1]), 4),
                    "pred/actual": round(g.xpts.sum() / g.actual.sum(), 3), "cells": len(cells)})
    S = pd.DataFrame(out)
    five = []
    for season, g in A[A.h <= 5].groupby("season"):
        s = g.groupby(["start", "player_id", "pos"]).agg(x=("xpts", "sum"), f=("flat", "sum"), a=("actual", "sum"),
                                                          n=("h", "nunique")).reset_index()
        s = s[s.n == 5]
        c = np.array([(rho(q.x.values, q.a.values), rho(q.f.values, q.a.values)) for _, q in s.groupby(["start", "pos"])])
        five.append({"season": season, "5-week sum rank_v2": round(np.nanmean(c[:, 0]), 4),
                     "5-week sum rank_flat": round(np.nanmean(c[:, 1]), 4)})
    return S, pd.DataFrame(five)


def main():
    R = pd.concat([run_season(s) for s in STARTS], ignore_index=True)
    R.to_csv(OUT / "exp_horizon_rows.csv", index=False)
    S, F = summarise(R)
    S.to_csv(OUT / "exp_horizon.csv", index=False)
    F.to_csv(OUT / "exp_horizon_5wk.csv", index=False)
    pd.set_option("display.width", 200)
    print(S.to_string(index=False))
    print(F.to_string(index=False))


if __name__ == "__main__":
    main()
