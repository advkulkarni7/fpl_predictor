"""Walk-forward GW4-15 for model v2 against the fixed model and baselines (same rows,
same metrics as analysis/walk_forward.py), plus probability calibration.

Needs analysis/out/walk_forward_predictions.csv from walk_forward.py (same cache).
Run: .venv\\Scripts\\python analysis\\walk_forward_v2.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")
import walk_forward as wf  # noqa: E402
from model_v2 import ModelV2  # noqa: E402

OUT = HERE / "out"
FIRST_K, LAST_K = 4, 15


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def logloss(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability(p, y, bins=(0, .05, .1, .2, .3, .4, .5, .6, .8, 1.0)):
    df = pd.DataFrame({"p": p, "y": y})
    df["bin"] = pd.cut(df.p, bins, include_lowest=True)
    t = df.groupby("bin", observed=True).agg(n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))
    return t.round(3)


def main():
    m = ModelV2()
    tn = m.data.team_names
    player_rows, team_rows = [], []
    for k in range(FIRST_K, LAST_K + 1):
        r, lam = m.predict_gw(k)
        player_rows.append(r)
        done = m.data.fixtures[(m.data.fixtures.event == k) & (m.data.fixtures.finished == True)].set_index("id")
        for _, f in lam.iterrows():
            if f.id not in done.index:
                continue
            g = done.loc[f.id]
            team_rows.append({"round": k, "team": f.team_h, "lam": f.lam_h, "cs": f.cs_h, "score": f.score_h,
                              "goals": g.team_h_score, "conceded": g.team_a_score})
            team_rows.append({"round": k, "team": f.team_a, "lam": f.lam_a, "cs": f.cs_a, "score": f.score_a,
                              "goals": g.team_a_score, "conceded": g.team_h_score})
        print(f"GW{k}: {len(r)} player-fixtures, mean xPts {r.xpts.mean():.2f} vs actual {r.total_points.mean():.2f}")
    R = pd.concat(player_rows, ignore_index=True)
    T = pd.DataFrame(team_rows)
    R.to_csv(OUT / "wf_v2_player_fixtures.csv", index=False)

    # One row per player per GW (doubles summed), merged onto the overnight rows.
    agg = R.groupby(["player_id", "round"]).agg(v2_xpts=("xpts", "sum"), v2_lo=("lo", "sum"), v2_hi=("hi", "sum")).reset_index()
    pp = pd.read_csv(OUT / "walk_forward_predictions.csv")
    pp = pp.merge(agg, on=["player_id", "round"], how="left")
    missing = pp["v2_xpts"].isna().sum()
    pp["v2_xpts"] = pp["v2_xpts"].fillna(0.0)
    wf.PREDICTORS = ["prod_xpts", "fixed_xpts", "v2_xpts", "last5", "ppg90", "fplform"]

    met = wf.metrics(pp)
    top = wf.top20(pp)
    caps, trs = wf.team_decisions(pp)
    cov = []
    for v in ["fixed", "v2"]:
        for pos, g in pp.groupby("position"):
            for sub, gg in [("all", g), ("active", g[g["active"]])]:
                inside = (gg.total_points >= gg[f"{v}_lo"]) & (gg.total_points <= gg[f"{v}_hi"])
                cov.append({"variant": v, "position": pos, "subset": sub, "coverage": float(inside.mean())})
    cov = pd.DataFrame(cov)

    for name, df in [("wf_v2_metrics", met), ("wf_v2_top20", top), ("wf_v2_captain", caps),
                     ("wf_v2_transfers", trs), ("wf_v2_coverage", cov), ("wf_v2_team_calibration", T)]:
        df.to_csv(OUT / f"{name}.csv", index=False)

    pd.set_option("display.width", 220)
    order = ["prod_xpts", "fixed_xpts", "v2_xpts", "last5", "ppg90", "fplform"]
    print(f"\nrows without a v2 prediction (filled 0): {missing}")
    for sub in ["active", "all"]:
        for metric in ["spearman", "mae"]:
            t = met[met.subset == sub].pivot_table(index="position", columns="predictor", values=metric)
            t.loc["ALL"] = met[met.subset == sub].groupby("predictor")[metric].mean()
            print(f"\n== {metric} ({sub}) =="); print(t[order].round(3))
    print("\n== Top-20 hit rate =="); print(top.groupby("predictor")[["hit_rate", "picked_avg_pts"]].mean().round(3).loc[order])
    print("\n== Coverage q10-q90 =="); print(cov.pivot_table(index="position", columns=["variant", "subset"], values="coverage").round(3))
    print("\n== Captain (avg base pts) =="); print(caps.drop(columns="round").mean().round(2))
    print("\n== Transfers =="); print(trs.groupby("predictor")[["pred_gain", "actual_gain_1gw", "actual_gain_3gw"]].mean().round(2).loc[order])
    print(trs.groupby("predictor")["actual_gain_1gw"].apply(lambda s: (s > 0).mean()).round(2).loc[order])

    # ── Calibration ──
    y_goal = (R.goals_scored > 0).astype(float).values
    clim = y_goal.mean()
    print(f"\n== Player goal chance (n={len(R)}) == Brier {brier(R.p_goal.values, y_goal):.4f} "
          f"(climatology {brier(np.full_like(y_goal, clim), y_goal):.4f}); log loss {logloss(R.p_goal.values, y_goal):.4f}")
    print(reliability(R.p_goal.values, y_goal))
    y_start = R.y_start.values
    print(f"\n== Start chance == Brier {brier(R.p_start.values, y_start):.4f} (climatology {brier(np.full_like(y_start, y_start.mean()), y_start):.4f})")
    print(reliability(R.p_start.values, y_start))
    y_cs = (T.conceded == 0).astype(float).values
    y_sc = (T.goals > 0).astype(float).values
    # baselines: team's own rate before GW k (shrunk to league), and league rate
    Tb = T.sort_values("round").copy()
    for col, y in [("cs_rate", "conceded"), ("sc_rate", "goals")]:
        hit = (Tb[y] == 0) if col == "cs_rate" else (Tb[y] > 0)
        Tb[col + "_y"] = hit.astype(float)
    tm = m.data.tm
    base_cs, base_sc = [], []
    for _, r in T.iterrows():
        prev = tm[(tm.team == r.team) & (tm.event < r["round"])]
        lg = tm[tm.event < r["round"]]
        lcs, lsc = (lg.conceded == 0).mean(), (lg.goals > 0).mean()
        base_cs.append(((prev.conceded == 0).sum() + 4 * lcs) / (len(prev) + 4))
        base_sc.append(((prev.goals > 0).sum() + 4 * lsc) / (len(prev) + 4))
    print(f"\n== Team clean sheet (n={len(T)}) == model Brier {brier(T.cs.values, y_cs):.4f}; "
          f"team-rate baseline {brier(np.array(base_cs), y_cs):.4f}; league rate {brier(np.full_like(y_cs, y_cs.mean()), y_cs):.4f}")
    print(reliability(T.cs.values, y_cs))
    print(f"\n== Team to score == model Brier {brier(T.score.values, y_sc):.4f}; team-rate baseline {brier(np.array(base_sc), y_sc):.4f}")
    print(reliability(T.score.values, y_sc))
    print(f"\n== Team goals == MAE model λ {np.mean(np.abs(T.lam - T.goals)):.3f}; mean λ {T.lam.mean():.2f} vs goals {T.goals.mean():.2f}")


if __name__ == "__main__":
    main()
