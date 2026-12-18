"""Audit #11: the next-GW mix's per-90 part ignores the fixture count. Scale it by the number of
fixtures the player has that round (0 blank, 2 double) and judge it like every model change:

  1. two-season ranking test: within-position rank correlation, active players, per GW x position
     cell, paired candidate - baseline, bootstrap 95% interval;
  2. paired season replay: the app strategy on the standard starts (with and without chips),
     candidate vs baseline predictions on identical data, bootstrap 95% interval over cells.

Baseline = the current production mix (fpl_model_v2.NEXT_GW_MIX, to_actual) on the current v2
walk-forward (cand_movers_v2_*.csv, as season_data builds pred_app). Blanks can't be judged here: a
player without a fixture has no backtest row and the replay already scores him 0, so the test turns
on doubles (2025/26 has 415 player-rounds with two fixtures; 2026/27 none so far).

  .venv\\Scripts\\python analysis\\exp_ppg90_fixtures.py
Writes analysis/out/exp_ppg90_fixtures_{ranking,replay}.csv.
"""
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

OUT = HERE / "out"
SEASONS = ["2025-26", "2026-27"]


def mix(p: pd.DataFrame, n_fix: np.ndarray | None = None) -> np.ndarray:
    """The production next-GW mix per row; per-90 multiplied by n_fix when given."""
    act = p["active"].astype(bool).values
    one = np.ones(len(p))
    raw = {"old": p["fixed_xpts"].values, "v2": p["v2"].values,
           "ppg90": p["ppg90"].values * (n_fix if n_fix is not None else 1.0)}
    out = np.zeros(len(p))
    for ps, w_mix in mv.NEXT_GW_MIX.items():
        m = (p["pos"] == ps).values
        for src, w in w_mix.items():
            out[m] += w * mv.to_actual(raw[src][m], ps, src, act[m], one[m])
    return out


def main():
    data, cells_all = {}, []
    for s in SEASONS:
        v2_path = OUT / f"cand_movers_v2_{s}.csv"
        D = sr.season_data(s, v2_path=v2_path)
        p = D["pred"]
        n = pd.read_csv(v2_path).groupby(["player_id", "round"]).size().rename("n_fix")
        p["n_fix"] = pd.MultiIndex.from_frame(p[["player_id", "round"]]).map(n).fillna(1).astype(float)
        base = mix(p)
        assert np.allclose(base, p["pred_app"].values), "baseline must reproduce production's pred_app"
        p["pred_cand"] = mix(p, p["n_fix"].values)
        print(f"[{s}] player-rounds with 2+ fixtures: {int((p.n_fix >= 2).sum())}; "
              f"mean change there {float((p.pred_cand - p.pred_app)[p.n_fix >= 2].mean()):+.3f}", flush=True)
        cells = cell_spearman(p.rename(columns={"pred_app": "base", "pred_cand": "cand"}), ["base", "cand"])
        cells["season"] = s
        cells_all.append(cells)
        data[s] = D

    rows = []
    for s in SEASONS + ["both"]:
        c = pd.concat(cells_all)
        c = c if s == "both" else c[c.season == s]
        for pos in list(sr.POS_LONG.values()) + ["All"]:
            cc = c if pos == "All" else c[c.position == pos]
            m, lo, hi, wins, nn = boot_diff(cc, "cand", "base")
            rows.append({"season": s, "position": pos, "base": round(cc["base"].mean(), 4),
                         "cand": round(cc["cand"].mean(), 4), "diff": round(m, 5), "ci_lo": round(lo, 5),
                         "ci_hi": round(hi, 5), "cand_better_cells": f"{wins}/{nn}"})
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "exp_ppg90_fixtures_ranking.csv", index=False)
    print(R.to_string(index=False), flush=True)

    M = sr.multi_start(seasons=SEASONS, strategies={"app": {}, "cand": {"predictor": "cand"}}, data=data)
    W = M.pivot_table(index=["season", "start", "variant"], columns="strategy", values="per_gw").reset_index()
    W["diff"] = W["cand"] - W["app"]
    rng = np.random.default_rng(0)
    out = []
    for label, g in [("both seasons", W)] + [(s, W[W.season == s]) for s in SEASONS]:
        d = g["diff"].values
        bs = rng.choice(d, (5000, len(d))).mean(axis=1)
        out.append({"scope": label, "cells": len(d), "base_per_gw": round(g["app"].mean(), 3),
                    "cand_per_gw": round(g["cand"].mean(), 3), "diff": round(d.mean(), 3),
                    "ci_lo": round(np.percentile(bs, 2.5), 3), "ci_hi": round(np.percentile(bs, 97.5), 3),
                    "cand_better": f"{int((d > 0).sum())}/{len(d)}", "same": f"{int((d == 0).sum())}/{len(d)}"})
    P = pd.DataFrame(out)
    P.to_csv(OUT / "exp_ppg90_fixtures_replay.csv", index=False)
    print(P.to_string(index=False))


if __name__ == "__main__":
    main()
