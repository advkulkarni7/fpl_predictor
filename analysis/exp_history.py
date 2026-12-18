"""Phase 2 item 7: the season before last as extra history.

Needs the history code from commit b7eab37 (removed from fpl_model_v2.py afterwards):
  git checkout b7eab37 -- fpl_model_v2.py   (then restore it with git checkout HEAD -- fpl_model_v2.py)

2023/24 when testing 2025/26, 2024/25 when testing this season (and in production). It feeds the
team-rating prior, the player shares/rates and the minutes models' training rows (fpl_model_v2:
HIST2_WEIGHT, MIN_HIST). Baseline = phase2 after item 6 (forwards' mix 0.9/0.1 and top-end slope).

  grid   v2 walk-forward for: current; minutes trained on last season's rows too (MIN_HIST); and
         MIN_HIST plus the season before last at weight w relative to last season. Production-mix
         ranking per position on both seasons; the weight is chosen on 2025/26
  eval   ranking test and paired replay vs the baseline for the chosen setting, plus a control run
         (current settings through the same code, expected 0)

  .venv\\Scripts\\python analysis\\exp_history.py grid|eval
"""
import json
import sys
import time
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
import season_replay as sr  # noqa: E402
from backtest import boot_diff, cell_spearman  # noqa: E402
from evaluate_change import _table, app_mix, fit_v2_affine  # noqa: E402

OUT = HERE / "out"
SEASONS = ["2025-26", "2026-27"]
BASE_V2 = {s: OUT / f"cand_minutes_lean_v2_{s}.csv" for s in SEASONS}
BASE_CELLS = OUT / "exp_fwd_replay_cells_mix_90-10_and_rescale.csv"   # phase2 after item 6
CONFIGS = {"current": (0.0, False), "minutes + last season": (0.0, True),
           "+ two back w=0.25": (0.25, True), "+ two back w=0.5": (0.5, True), "+ two back w=0.75": (0.75, True)}


def data_with_history(season):
    d = bt.data_for(season)
    if d.hist_feat is None:
        mv.attach_history(d, season)
    return d


def run(tag, w2, min_hist):
    mv.HIST2_WEIGHT, mv.MIN_HIST = w2, min_hist
    paths = {}
    for s in SEASONS:
        data_with_history(s)
        p = OUT / f"cand_hist_{tag}_v2_{s}.csv"
        if not p.exists():
            t = time.time()
            P, _ = bt.run_v2(s, tag, odds_weight=0.75)
            P.to_csv(p, index=False)
            print(f"  [{s}] {tag}: {time.time() - t:.0f}s", flush=True)
        paths[s] = p
    mv.HIST2_WEIGHT, mv.MIN_HIST = 0.0, False
    return paths


def affine_keep_kink(path_2526):
    """v2 rescale refitted on 2025/26 (a, b), keeping production's extra top-end slope if any."""
    aff = fit_v2_affine(_table("2025-26", path_2526))
    return {ps: tuple(aff[ps]) + tuple(mv.TO_ACTUAL[ps]["v2"][2:]) for ps in aff}


def ranking(base_paths, cand_paths):
    aff_b, aff_c = affine_keep_kink(base_paths["2025-26"]), affine_keep_kink(cand_paths["2025-26"])
    rows = []
    for s in SEASONS:
        tb, tc = _table(s, base_paths[s]), _table(s, cand_paths[s])
        tb["base"], tc["cand"] = app_mix(tb, aff_b), app_mix(tc, aff_c)
        t = tb.merge(tc[["player_id", "round", "cand"]], on=["player_id", "round"], how="left")
        cells = cell_spearman(t, ["base", "cand"])
        for pos in ["Goalkeeper", "Defender", "Midfielder", "Forward", "All"]:
            c = cells if pos == "All" else cells[cells.position == pos]
            m, lo, hi, wins, n = boot_diff(c, "cand", "base")
            rows.append({"season": s, "position": pos, "base": round(c.base.mean(), 4), "cand": round(c.cand.mean(), 4),
                         "diff": round(m, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "cand_wins": f"{wins}/{n}"})
    return pd.DataFrame(rows), aff_c


def replay(cand_paths, aff_c):
    base = pd.read_csv(BASE_CELLS)[["season", "start", "variant", "per_gw"]]
    saved = {ps: mv.TO_ACTUAL[ps]["v2"] for ps in aff_c}
    try:
        for ps in aff_c:
            mv.TO_ACTUAL[ps]["v2"] = aff_c[ps]
        data = {s: sr.season_data(s, v2_path=cand_paths[s]) for s in SEASONS}
        M = sr.multi_start(strategies={"app": {}}, data=data)
    finally:
        for ps in saved:
            mv.TO_ACTUAL[ps]["v2"] = saved[ps]
    m = M.merge(base.rename(columns={"per_gw": "base_per_gw"}), on=["season", "start", "variant"])
    m["diff"] = m["per_gw"] - m["base_per_gw"]
    rng = np.random.default_rng(0)
    rows = []
    for scope, g in [("both seasons", m)] + [(s, m[m.season == s]) for s in SEASONS]:
        d = g["diff"].values
        bs = rng.choice(d, (5000, len(d))).mean(axis=1)
        rows.append({"scope": scope, "cells": len(d), "base": round(g.base_per_gw.mean(), 2), "cand": round(g.per_gw.mean(), 2),
                     "diff": round(d.mean(), 2), "ci_lo": round(np.percentile(bs, 2.5), 2),
                     "ci_hi": round(np.percentile(bs, 97.5), 2), "cand_better": f"{int((d > 0).sum())}/{len(d)}"})
    return pd.DataFrame(rows), m


def grid():
    out = []
    for name, (w2, mh) in CONFIGS.items():
        tag = name.replace(" ", "").replace("+", "p").replace("=", "")
        paths = run(tag, w2, mh)
        R, _ = ranking(BASE_V2, paths)
        for _, r in R.iterrows():
            out.append({"config": name, "w2": w2, "min_hist": mh, **r.to_dict()})
    G = pd.DataFrame(out)
    G.to_csv(OUT / "exp_history_grid.csv", index=False)
    pd.set_option("display.width", 250)
    piv = G.pivot_table(index=["config"], columns=["season", "position"], values="cand", sort=False)
    print(piv.round(4).to_string())
    best = G[(G.season == "2025-26") & (G.position == "All")].sort_values("cand", ascending=False).iloc[0]
    print("\nchosen on 2025/26:", best.config)
    (OUT / "exp_history_choice.json").write_text(json.dumps({"config": best.config, "w2": float(best.w2),
                                                             "min_hist": bool(best.min_hist)}, indent=1))


def evaluate():
    ch = json.loads((OUT / "exp_history_choice.json").read_text())
    pd.set_option("display.width", 250)
    for label, (w2, mh) in [("control (current settings)", (0.0, False)), (ch["config"], (ch["w2"], ch["min_hist"]))]:
        tag = label.split(" (")[0].replace(" ", "").replace("+", "p").replace("=", "")
        paths = run(tag if label.startswith("control") is False else "current", w2, mh)
        R, aff = ranking(BASE_V2, paths)
        P, cells = replay(paths, aff)
        print(f"\n== {label}: ranking test ==")
        print(R.to_string(index=False))
        print(f"== {label}: replay (paired vs phase2 after item 6, pts/GW) ==")
        print(P.to_string(index=False))
        if not label.startswith("control"):
            R.to_csv(OUT / "exp_history_ranking.csv", index=False)
            P.to_csv(OUT / "exp_history_replay.csv", index=False)
            cells.to_csv(OUT / "exp_history_replay_cells.csv", index=False)


if __name__ == "__main__":
    {"grid": grid, "eval": evaluate}[sys.argv[1]]()
