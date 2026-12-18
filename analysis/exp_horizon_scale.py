"""Wrap-up 1.3: one scale per week ahead (weeks 2-8) so later weeks' projections aren't inflated.

Uses analysis/out/exp_horizon_rows.csv (exp_horizon.py: data cut at GW k's deadline, v2 projecting
GW k .. k+7). Each projection is put on production's scale first (fpl_model_v2.to_actual, v2 row per
position, active players). The scale for week h is chosen on 2025/26 so that predicted / actual is
1.00 for active players; checked on 2026/27 by week, plus the 5-week-sum ranking (weeks 1-5) that the
Transfer Planner's 5-GW gains use.

  .venv\\Scripts\\python analysis\\exp_horizon_scale.py
"""
import json
import sys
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

OUT = HERE / "out"


def production_scale(R):
    out = np.zeros(len(R))
    for ps in ["GKP", "DEF", "MID", "FWD"]:
        m = (R["pos"] == ps).values
        out[m] = mv.to_actual(R["xpts"].values[m], ps, "v2", R["active"].values[m], np.ones(m.sum()))
    return out


def by_week(A, col):
    return (A.groupby(["season", "h"])[col].sum() / A.groupby(["season", "h"])["actual"].sum()).round(3)


def five_week_rank(A, col):
    s = A[A.h <= 5].groupby(["season", "start", "player_id", "pos"]).agg(x=(col, "sum"), a=("actual", "sum"),
                                                                          n=("h", "nunique")).reset_index()
    s = s[s.n == 5]
    out = {}
    for season, g in s.groupby("season"):
        r = [spearmanr(q.x, q.a).correlation for _, q in g.groupby(["start", "pos"]) if len(q) >= 8]
        out[season] = round(float(np.nanmean(r)), 4)
    return out


def main():
    R = pd.read_csv(OUT / "exp_horizon_rows.csv")
    R["active"] = R["active"].astype(bool)
    R["pred"] = production_scale(R)
    A = R[R.active].copy()
    fit = A[A.season == "2025-26"]
    scale = {1: 1.0}
    for h in range(2, 9):
        g = fit[fit.h == h]
        scale[h] = round(float(g.actual.sum() / g.pred.sum()), 3)
    A["pred_scaled"] = A["pred"] * A["h"].map(scale)
    before, after = by_week(A, "pred"), by_week(A, "pred_scaled")
    T = pd.DataFrame({"before": before, "after": after}).unstack(0)
    print("scale per week ahead (chosen on 2025/26):", scale)
    pd.set_option("display.width", 200)
    print("\npredicted / actual by week (active players, production scale):")
    print(T.to_string())
    r_b, r_a = five_week_rank(A, "pred"), five_week_rank(A, "pred_scaled")
    print("\n5-week-sum ranking: before", r_b, "after", r_a)
    dist = lambda col, s: float((A[A.season == s].groupby("h")[col].sum() / A[A.season == s].groupby("h")["actual"].sum()
                                 ).loc[2:8].sub(1).abs().mean())
    res = {"scale": scale, "ratio_by_week": {f"{a}|{b}|{h}": v for (a, b, h), v in T.stack([0, 1]).items()} if False else None,
           "mean_abs_gap_weeks2_8": {s: {"before": round(dist("pred", s), 4), "after": round(dist("pred_scaled", s), 4)}
                                     for s in ["2025-26", "2026-27"]},
           "five_week_rank": {"before": r_b, "after": r_a}}
    print("mean |pred/actual - 1| over weeks 2-8:", res["mean_abs_gap_weeks2_8"])
    T.to_csv(OUT / "exp_horizon_scale_by_week.csv")
    (OUT / "exp_horizon_scale.json").write_text(json.dumps({k: v for k, v in res.items() if v is not None}, indent=1))


if __name__ == "__main__":
    main()
