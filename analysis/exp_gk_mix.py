"""Phase 2 item 2b: re-choose the goalkeeper v2/per-90 mix weight (item 3).

Baseline = current main (lean minutes v2, GK 1.0 v2). v2 share chosen on 2025/26 from a
0-1 grid, checked on 2026/27 with the ranking test and the paired replay.
"""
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
V2 = {s: OUT / f"cand_minutes_lean_v2_{s}.csv" for s in ["2025-26", "2026-27"]}
BASE_W = mv.NEXT_GW_MIX["GKP"].get("v2", 1.0)


def with_mid(w):   # here: GK v2 share w, per-90 the rest
    mv.NEXT_GW_MIX["GKP"] = {"v2": w, "ppg90": round(1 - w, 2)} if w < 1 else {"v2": 1.0}


def main():
    tabs = {s: _table(s, V2[s]) for s in V2}
    grid = np.round(np.arange(0, 1.01, 0.1), 2)
    scores = {}
    for w in grid:
        with_mid(w)
        for s, t in tabs.items():
            t["m"] = app_mix(t)
            c = cell_spearman(t[t.position == "Goalkeeper"], ["m"])
            scores[(s, w)] = c["m"].mean()
    with_mid(BASE_W)
    print("GK rank correlation by v2 share:")
    print(pd.Series(scores).unstack(0).round(4))
    w_best = max(grid, key=lambda w: scores[("2025-26", w)])
    print(f"\nchosen on 2025/26: v2 share {w_best} (baseline {BASE_W})")

    rows = []
    for s, t in tabs.items():
        with_mid(BASE_W)
        t["base"] = app_mix(t)
        with_mid(w_best)
        t["cand"] = app_mix(t)
        cells = cell_spearman(t, ["base", "cand"])
        for pos in ["Goalkeeper", "All"]:
            c = cells if pos == "All" else cells[cells.position == pos]
            m, lo, hi, wins, n = boot_diff(c, "cand", "base")
            rows.append({"season": s, "position": pos, "base": round(c.base.mean(), 4), "cand": round(c.cand.mean(), 4),
                         "diff": round(m, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "cand_wins": f"{wins}/{n}"})
    R = pd.DataFrame(rows)
    print("\n== Ranking test (other positions unchanged) ==")
    print(R.to_string(index=False))

    # replay: candidate mix vs item-2 baseline replay (same starts, same v2 predictions)
    base = pd.read_csv(OUT / "exp_mid_mix_replay_cells.csv")[["season", "start", "variant", "per_gw"]]   # current main
    with_mid(w_best)
    data = {s: sr.season_data(s, v2_path=V2[s]) for s in V2}
    M = sr.multi_start(strategies={"app": {}}, data=data)
    with_mid(BASE_W)
    m = M.merge(base.rename(columns={"per_gw": "base_per_gw"}), on=["season", "start", "variant"])
    m["diff"] = m["per_gw"] - m["base_per_gw"]
    rng = np.random.default_rng(0)
    rep = []
    for label, g in [("both seasons", m), ("2025-26", m[m.season == "2025-26"]), ("2026-27", m[m.season == "2026-27"])]:
        d = g["diff"].values
        bs = rng.choice(d, (5000, len(d))).mean(axis=1)
        rep.append({"scope": label, "cells": len(d), "base": round(g.base_per_gw.mean(), 2), "cand": round(g.per_gw.mean(), 2),
                    "diff": round(d.mean(), 2), "ci_lo": round(np.percentile(bs, 2.5), 2),
                    "ci_hi": round(np.percentile(bs, 97.5), 2), "cand_better": f"{int((d > 0).sum())}/{len(d)}"})
    P = pd.DataFrame(rep)
    print("\n== Replay guardrail (app, paired vs current main, pts/GW) ==")
    print(P.to_string(index=False))
    R.to_csv(OUT / "exp_gk_mix_ranking.csv", index=False)
    P.to_csv(OUT / "exp_gk_mix_replay.csv", index=False)
    m.to_csv(OUT / "exp_gk_mix_replay_cells.csv", index=False)
    (OUT / "exp_gk_mix.json").write_text(json.dumps({"chosen_v2_share": float(w_best), "baseline": BASE_W,
                                                      "grid": {f"{s}|{w}": round(v, 4) for (s, w), v in scores.items()}}, indent=1))


if __name__ == "__main__":
    main()
