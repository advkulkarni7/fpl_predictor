"""Monthly re-tune: refit the per-position rescale and the next-GW mix weights on the latest data.

Steps (wrap-up item 9; see docs/PLAN.md "Monthly re-tune"):
  1. --refresh: pull this season's FPL data into analysis/cache (analysis/pull_data.py)
  2. this season's walk-forward tables up to the last finished GW: the old model and per-90
     baselines (backtest stage 1) and v2 (current production settings)
  3. refit, on 2025/26 and this season pooled:
       rescale  points = a + b x per position and source on active players; forwards' v2 keeps the
                top-end kink at its 80th percentile, its slope chosen so the forwards in each GW's
                overall top 50 score what they're predicted
       mix      each position's two-source share on a 0-1 grid, by within-position ranking
       weeks    one scale per week ahead (weeks 2-8, HORIZON_SCALE) so predicted / actual is 1.00,
                from the multi-week backtest (analysis/exp_horizon.py: data cut at each deadline)
                re-run on both seasons
  4. a report (analysis/out/retune_report.md, retune_proposal.json) comparing current and proposed
     values, ranking per season and position, and top-50 calibration

Nothing in production changes: a proposal goes into fpl_model_v2.TO_ACTUAL / NEXT_GW_MIX /
HORIZON_SCALE only after
the usual ranking test and paired replay (analysis/exp_fwd.py shows the pattern).

  .venv\\Scripts\\python analysis\\retune.py [--refresh] [--skip-backtest]
"""
import copy
import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
warnings.filterwarnings("ignore")
import fpl_model_v2 as mv  # noqa: E402
import backtest as bt  # noqa: E402
from backtest import cell_spearman  # noqa: E402
from evaluate_change import _table, app_mix  # noqa: E402

OUT = HERE / "out"
SEASONS = ["2025-26", "2026-27"]
V2 = {s: OUT / f"retune_v2_{s}.csv" for s in SEASONS}
COL = {"old": "fixed_xpts", "v2": "v2", "ppg90": "ppg90"}
LONG = {"GKP": "Goalkeeper", "DEF": "Defender", "MID": "Midfielder", "FWD": "Forward"}


def last_finished_gw(d):
    fin = d.fixtures[d.fixtures["finished"] == True]
    return int(fin["event"].max()) if len(fin) else 0


def refresh_tables(skip_backtest=False):
    cur = SEASONS[-1]
    d = bt.data_for(cur)
    last = last_finished_gw(d)
    bt.SEASONS[cur]["k"] = range(4, last + 1)
    print(f"this season: walk-forward GW4-{last}", flush=True)
    if not skip_backtest:
        bt.stage1(cur)                                    # old model + per-90 -> bt_base_{season}.csv
    for s in SEASONS:
        if skip_backtest and V2[s].exists():
            continue
        if s != cur and (OUT / f"cand_minutes_lean_v2_{s}.csv").exists() and not V2[s].exists():
            # finished season: reuse the stored walk-forward made with the current v2
            V2[s].write_bytes((OUT / f"cand_minutes_lean_v2_{s}.csv").read_bytes())
            continue
        P, _ = bt.run_v2(s, "retune", odds_weight=mv.ODDS_WEIGHT)
        P.to_csv(V2[s], index=False)


def tables():
    return {s: _table(s, V2[s]) for s in SEASONS}


def fit_rescale(T):
    pooled = pd.concat(T.values(), ignore_index=True)
    out = {}
    for ps, long in LONG.items():
        a = pooled[(pooled.position == long) & pooled.active.astype(bool)]
        out[ps] = {}
        for src, col in COL.items():
            b, c = np.polyfit(a[col].values, a["total_points"].values, 1)
            out[ps][src] = (round(float(c), 3), round(float(b), 3))
    # forwards' v2 top-end kink: same cut-off rule as Phase 2 item 6, slope re-chosen on pooled data
    f = pooled[(pooled.position == "Forward") & pooled.active.astype(bool)]
    k = round(float(np.percentile(f["v2"], 80)), 3)
    best = None
    for d_ in np.round(np.arange(0, 1.01, 0.05), 2):
        prop = copy.deepcopy(out)
        prop["FWD"]["v2"] = out["FWD"]["v2"] + (k, float(d_))
        r = top50_ratio(T, prop, mv.NEXT_GW_MIX)["Forward"]
        if best is None or abs(r - 1) < abs(best[1] - 1):
            best = (float(d_), r)
    out["FWD"]["v2"] = out["FWD"]["v2"] + (k, best[0])
    return out


def with_settings(ta, mix, fn):
    saved_ta, saved_mix = copy.deepcopy(mv.TO_ACTUAL), copy.deepcopy(mv.NEXT_GW_MIX)
    try:
        mv.TO_ACTUAL, mv.NEXT_GW_MIX = copy.deepcopy(ta), copy.deepcopy(mix)
        return fn()
    finally:
        mv.TO_ACTUAL, mv.NEXT_GW_MIX = saved_ta, saved_mix


def top50_ratio(T, ta, mix):
    def run():
        rows = []
        for t in T.values():
            t = t.copy()
            t["m"] = app_mix(t)
            t["r"] = t.groupby("round")["m"].rank(ascending=False)
            rows.append(t[t.r <= 50])
        top = pd.concat(rows)
        return (top.groupby("position")["total_points"].sum() / top.groupby("position")["m"].sum()).round(3).to_dict()
    return with_settings(ta, mix, run)


def ranking(T, ta, mix):
    def run():
        res = {}
        for s, t in T.items():
            t = t.copy()
            t["m"] = app_mix(t)
            c = cell_spearman(t, ["m"])
            for pos in list(LONG.values()) + ["All"]:
                res[(s, pos)] = round(float((c if pos == "All" else c[c.position == pos])["m"].mean()), 4)
        return res
    return with_settings(ta, mix, run)


def fit_mix(T, ta):
    """Each position keeps its two sources; the second source's share on a 0-1 grid, by pooled ranking."""
    prop = copy.deepcopy(mv.NEXT_GW_MIX)
    grid = {}
    for ps, mix in mv.NEXT_GW_MIX.items():
        srcs = list(mix) if len(mix) == 2 else ["v2", "ppg90"]
        other = [s for s in srcs if s != "v2"][0] if "v2" in srcs else srcs[1]
        main = "v2" if "v2" in srcs else srcs[0]
        scores = {}
        for w in np.round(np.arange(0, 1.01, 0.1), 2):
            m = copy.deepcopy(prop)
            m[ps] = {main: round(1 - w, 2), other: w} if 0 < w < 1 else ({main: 1.0} if w == 0 else {other: 1.0})
            r = ranking(T, ta, m)
            scores[float(w)] = round(np.mean([r[(s, LONG[ps])] for s in SEASONS]), 4)
        w_best = max(scores, key=scores.get)
        prop[ps] = {main: round(1 - w_best, 2), other: w_best} if 0 < w_best < 1 else (
            {main: 1.0} if w_best == 0 else {other: 1.0})
        grid[ps] = scores
    return prop, grid


def fit_week_scales(skip_backtest=False):
    """Refit HORIZON_SCALE: rerun the multi-week backtest (this season's starts up to the last GW with
    8 finished weeks after it), put each projection on production's scale, and choose each week's
    scale on both seasons pooled so predicted / actual is 1.00 for active players."""
    import exp_horizon as eh
    import exp_horizon_scale as ehs
    rows_path = OUT / "exp_horizon_rows.csv"
    if not (skip_backtest and rows_path.exists()):
        cur = SEASONS[-1]
        last = last_finished_gw(bt.data_for(cur))
        eh.STARTS[cur] = list(range(4, max(5, last - 6)))
        R = pd.concat([eh.run_season(s) for s in SEASONS], ignore_index=True)
        R.to_csv(rows_path, index=False)
    R = pd.read_csv(rows_path)
    R["active"] = R["active"].astype(bool)
    R["pred"] = ehs.production_scale(R)
    A = R[R.active]
    by = A.groupby("h")
    ratio = (by["pred"].sum() / by["actual"].sum()).round(3)
    prop = {int(h): round(float(by["actual"].sum()[h] / by["pred"].sum()[h]), 3) for h in range(2, 9) if h in ratio.index}
    return prop, ratio.to_dict()


def main(argv):
    if "--refresh" in argv:
        subprocess.run([sys.executable, str(HERE / "pull_data.py")], check=True)
    refresh_tables(skip_backtest="--skip-backtest" in argv)
    T = tables()
    cur_ta, cur_mix = copy.deepcopy(mv.TO_ACTUAL), copy.deepcopy(mv.NEXT_GW_MIX)
    new_ta = fit_rescale(T)
    new_mix, grid = fit_mix(T, new_ta)
    new_weeks, raw_ratio = fit_week_scales(skip_backtest="--skip-backtest" in argv)
    r_cur, r_new = ranking(T, cur_ta, cur_mix), ranking(T, new_ta, new_mix)
    t_cur, t_new = top50_ratio(T, cur_ta, cur_mix), top50_ratio(T, new_ta, new_mix)
    lines = ["# Re-tune report", "", "Fitted on 2025/26 and this season pooled. Apply only after the ranking test and "
             "paired replay.", "", "## Mix weights", "", "| Position | Current | Proposed |", "|---|---|---|"]
    lines += [f"| {LONG[p]} | {cur_mix[p]} | {new_mix[p]} |" for p in LONG]
    lines += ["", "## Rescale (a, b[, kink k, extra slope d])", "", "| Position | Source | Current | Proposed |", "|---|---|---|---|"]
    lines += [f"| {LONG[p]} | {s} | {cur_ta[p][s]} | {new_ta[p][s]} |" for p in LONG for s in COL]
    lines += ["", "## Ranking (within position, active players)", "", "| Season | Position | Current | Proposed |", "|---|---|---|---|"]
    lines += [f"| {s} | {pos} | {r_cur[(s, pos)]} | {r_new[(s, pos)]} |" for s in SEASONS for pos in list(LONG.values()) + ["All"]]
    lines += ["", "## Top-50 actual / predicted by position", "", "| Position | Current | Proposed |", "|---|---|---|"]
    lines += [f"| {pos} | {t_cur.get(pos)} | {t_new.get(pos)} |" for pos in LONG.values()]
    lines += ["", "## Scale per week ahead (HORIZON_SCALE)", "", "Predicted / actual before any week scale, both seasons pooled.",
              "", "| Week ahead | Predicted / actual (unscaled) | Current scale | Proposed |", "|---|---|---|---|"]
    lines += [f"| {h} | {raw_ratio.get(h)} | {mv.HORIZON_SCALE.get(h, 1.0)} | {new_weeks.get(h, 1.0)} |" for h in range(2, 9)]
    (OUT / "retune_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "retune_proposal.json").write_text(json.dumps({"TO_ACTUAL": new_ta, "NEXT_GW_MIX": new_mix, "mix_grid": grid,
                                                          "HORIZON_SCALE": new_weeks},
                                                         indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1:])
