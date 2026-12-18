"""Phase 2 item 6: the forwards' shortfall at the top (rescale and production mix).

v2 predictions are current main's (lean minutes); only the forwards' mix or rescale changes.

  grid     forwards' rank correlation by mix weight on both seasons: v2 + per-90 (per-90 share)
           and old + v2 (old share); weights chosen on 2025/26
  rescale  top-end rescale for forwards: an extra v2 slope above the 80th percentile, chosen on
           2025/26 so the top-50 forwards score as predicted; totals and the top 50 on both seasons
           (a least-squares power curve a + b * x ** p was tried first: concave, top unchanged)
  eval     ranking test and paired replay vs current main for each candidate
  combo    the kept candidate (0.9/0.1 mix + top-end slope re-chosen under it); results go to the
           same files, renamed *_combo in analysis/out

  .venv\\Scripts\\python analysis\\exp_fwd.py grid|rescale|eval|combo
"""
import copy
import json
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
import season_replay as sr  # noqa: E402
from backtest import boot_diff, cell_spearman  # noqa: E402
from evaluate_change import _table, app_mix  # noqa: E402

OUT = HERE / "out"
SEASONS = ["2025-26", "2026-27"]
V2 = {s: OUT / f"cand_minutes_lean_v2_{s}.csv" for s in SEASONS}
BASE_MIX = copy.deepcopy(mv.NEXT_GW_MIX)
BASE_TA = copy.deepcopy(mv.TO_ACTUAL)
COL = {"old": "fixed_xpts", "v2": "v2", "ppg90": "ppg90"}


def setting(mix_fwd=None, ta_fwd=None):
    mv.NEXT_GW_MIX = copy.deepcopy(BASE_MIX)
    mv.TO_ACTUAL = copy.deepcopy(BASE_TA)
    if mix_fwd:
        mv.NEXT_GW_MIX["FWD"] = dict(mix_fwd)
    if ta_fwd:
        mv.TO_ACTUAL["FWD"].update(ta_fwd)


def tables():
    return {s: _table(s, V2[s]) for s in SEASONS}


def fwd_rank(t):
    c = cell_spearman(t[t.position == "Forward"], ["m"])
    return float(c["m"].mean())


def grid():
    T = tables()
    rows = []
    for fam, other in [("ppg90 share", "ppg90"), ("old share", "old")]:
        for w in np.round(np.arange(0, 1.01, 0.1), 2):
            mix = {"v2": round(1 - w, 2), other: w} if 0 < w < 1 else ({"v2": 1.0} if w == 0 else {other: 1.0})
            setting(mix_fwd=mix)
            row = {"family": fam, "w": w}
            for s, t in T.items():
                t["m"] = app_mix(t)
                row[s] = round(fwd_rank(t), 4)
            rows.append(row)
    setting()
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "exp_fwd_grid.csv", index=False)
    print(R.to_string(index=False))
    best = {fam: R[R.family == fam].sort_values("2025-26", ascending=False).iloc[0].to_dict() for fam in R.family.unique()}
    print("chosen on 2025/26:", best)
    return best


def fit_kink():
    """Extra v2 slope for forwards above the 80th percentile of 2025/26 active forwards' v2, chosen
    so the forwards in each GW's top 50 score what they're predicted on 2025/26."""
    t = _table("2025-26", V2["2025-26"])
    f = t[(t.position == "Forward") & t.active.astype(bool)]
    k = float(np.percentile(f["v2"], 80))
    a, b = BASE_TA["FWD"]["v2"][:2]
    best = None
    for d in np.round(np.arange(0, 1.51, 0.05), 2):
        r = level_checks("kink", ta_fwd={"v2": (a, b, k, float(d))}, seasons=["2025-26"])[0]["top50 FWD actual/pred"]
        if best is None or abs(r - 1) < abs(best[1] - 1):
            best = (float(d), r)
    return {"v2": (a, b, round(k, 3), best[0])}


def level_checks(label, mix_fwd=None, ta_fwd=None, seasons=SEASONS):
    setting(mix_fwd, ta_fwd)
    rows = []
    for s in seasons:
        t = _table(s, V2[s])
        t["m"] = app_mix(t)
        act = t.active.astype(bool)
        t["rank_all"] = t.groupby("round")["m"].rank(ascending=False)
        top = t[t.rank_all <= 50]
        f50 = top[top.position == "Forward"]
        fa = t[(t.position == "Forward") & act]
        rows.append({"candidate": label, "season": s,
                     "FWD active pred/actual": round(fa.m.sum() / fa.total_points.sum(), 3),
                     "top50 FWD actual/pred": round(f50.total_points.sum() / f50.m.sum(), 3),
                     "top50 FWD share": round(len(f50) / len(top), 3),
                     "top50 actual FWD share": round(
                         (t[t.groupby("round")["total_points"].rank(ascending=False, method="first") <= 50].position == "Forward").mean(), 3)})
    setting()
    return rows


def rescale():
    kk = fit_kink()
    print("top-end rescale for forwards' v2 (a, b, k, d), chosen on 2025/26:", kk)
    rows = level_checks("current") + level_checks("top-end rescale", ta_fwd=kk)
    R = pd.DataFrame(rows)
    print(R.to_string(index=False))
    (OUT / "exp_fwd_rescale.json").write_text(json.dumps(kk, indent=1))
    return kk


def evaluate(cands):
    base_cells = pd.read_csv(OUT / "exp_gk_mix_replay_cells.csv")[["season", "start", "variant", "per_gw"]]
    T = tables()
    rank_rows, rep_rows, lvl = [], [], []
    for label, cfg in cands.items():
        for s, t in T.items():
            setting()
            t["base"] = app_mix(t)
            setting(**cfg)
            t["cand"] = app_mix(t)
            cells = cell_spearman(t, ["base", "cand"])
            for pos in ["Goalkeeper", "Defender", "Midfielder", "Forward", "All"]:
                c = cells if pos == "All" else cells[cells.position == pos]
                m, lo, hi, wins, n = boot_diff(c, "cand", "base")
                rank_rows.append({"candidate": label, "season": s, "position": pos, "base": round(c.base.mean(), 4),
                                  "cand": round(c.cand.mean(), 4), "diff": round(m, 4), "ci_lo": round(lo, 4),
                                  "ci_hi": round(hi, 4), "cand_wins": f"{wins}/{n}"})
        lvl += level_checks(label, **cfg)
        setting(**cfg)
        data = {s: sr.season_data(s, v2_path=V2[s]) for s in SEASONS}
        M = sr.multi_start(strategies={"app": {}}, data=data)
        setting()
        m = M.merge(base_cells.rename(columns={"per_gw": "base_per_gw"}), on=["season", "start", "variant"])
        m["diff"] = m["per_gw"] - m["base_per_gw"]
        m.to_csv(OUT / f"exp_fwd_replay_cells_{label.replace(' ', '_').replace('+', 'and')}.csv", index=False)
        rng = np.random.default_rng(0)
        for scope, g in [("both seasons", m)] + [(s, m[m.season == s]) for s in SEASONS]:
            d = g["diff"].values
            bs = rng.choice(d, (5000, len(d))).mean(axis=1)
            rep_rows.append({"candidate": label, "scope": scope, "cells": len(d), "base": round(g.base_per_gw.mean(), 2),
                             "cand": round(g.per_gw.mean(), 2), "diff": round(d.mean(), 2),
                             "ci_lo": round(np.percentile(bs, 2.5), 2), "ci_hi": round(np.percentile(bs, 97.5), 2),
                             "cand_better": f"{int((d > 0).sum())}/{len(d)}"})
        print(f"  {label} done", flush=True)
    R, P, L = pd.DataFrame(rank_rows), pd.DataFrame(rep_rows), pd.DataFrame(lvl)
    R.to_csv(OUT / "exp_fwd_ranking.csv", index=False)
    P.to_csv(OUT / "exp_fwd_replay.csv", index=False)
    L.to_csv(OUT / "exp_fwd_levels.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n== Ranking test (forwards only change) ==")
    print(R[R.position.isin(["Forward", "All"])].to_string(index=False))
    print("\n== Levels ==")
    print(L.to_string(index=False))
    print("\n== Replay guardrail (app, paired vs current main, pts/GW) ==")
    print(P.to_string(index=False))


def combo():
    """The kept candidate: mix 0.9 v2 + 0.1 per-90 with the top-end slope re-chosen under that mix."""
    mix = {"v2": 0.9, "ppg90": 0.1}
    t = _table("2025-26", V2["2025-26"])
    f = t[(t.position == "Forward") & t.active.astype(bool)]
    k = float(np.percentile(f["v2"], 80))
    a, b = BASE_TA["FWD"]["v2"][:2]
    best = None
    for d in np.round(np.arange(0, 1.51, 0.05), 2):
        r = level_checks("x", mix_fwd=mix, ta_fwd={"v2": (a, b, k, float(d))}, seasons=["2025-26"])[0]["top50 FWD actual/pred"]
        if best is None or abs(r - 1) < abs(best[1] - 1):
            best = (float(d), r)
    kk = {"v2": (a, b, round(k, 3), best[0])}
    print("top-end slope under the 0.9/0.1 mix:", kk)
    evaluate({"mix 90-10 + rescale": {"mix_fwd": mix, "ta_fwd": kk}})


def main(what):
    if what == "combo":
        combo()
    elif what == "grid":
        grid()
    elif what == "rescale":
        rescale()
    elif what == "eval":
        best = grid()
        pw = rescale()

        def mix_of(row, other):
            w = float(row["w"])
            return {"v2": round(1 - w, 2), other: w} if 0 < w < 1 else ({"v2": 1.0} if w == 0 else {other: 1.0})
        mix_a = mix_of(best["ppg90 share"], "ppg90")
        mix_b = mix_of(best["old share"], "old")
        better = mix_a if best["ppg90 share"]["2025-26"] >= best["old share"]["2025-26"] else mix_b
        cands = {"mix v2+ppg90": {"mix_fwd": mix_a}, "mix old+v2": {"mix_fwd": mix_b},
                 "top-end rescale": {"ta_fwd": pw}, "best mix + rescale": {"mix_fwd": better, "ta_fwd": pw}}
        print("candidates:", json.dumps(cands))
        (OUT / "exp_fwd_candidates.json").write_text(json.dumps(cands, indent=1))
        evaluate(cands)


if __name__ == "__main__":
    main(sys.argv[1])
