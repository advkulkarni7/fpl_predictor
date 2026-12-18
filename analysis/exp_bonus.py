"""Phase 2 item 5: a BPS-based bonus estimate.

Needs the BPS model from commit 0887595 (removed from fpl_model_v2.py afterwards):
  git checkout 0887595 -- fpl_model_v2.py   (then restore it with git checkout HEAD -- fpl_model_v2.py)

  calib  predicted vs actual bonus by position on both seasons (walk-forward, production settings),
         for the old bonus rate and the BPS model: totals, mean squared error per player-fixture,
         rank correlation among players who appeared, and the fitted BPS weights per season
  cand   candidate v2 predictions (bt_v2 layout) with BONUS_MODEL = "bps"
  eval   two-season ranking test and paired replay vs current main (shared with item 4)

  .venv\\Scripts\\python analysis\\exp_bonus.py calib|cand|eval
"""
import json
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
SEASONS = ["2025-26", "2026-27"]


def rows_for(season):
    d = bt.data_for(season)
    m = mv.ModelV2(d)
    out = []
    for k in bt.SEASONS[season]["k"]:
        if k not in d.deadlines:
            continue
        r, _ = m.predict_gw(k, odds_weight=0.75)
        x = r[["player_id", "fixture", "pos", "minutes", "bonus", "pts_bonus", "p_app"]].copy()
        x["round"] = k
        out.append(x)
    return pd.concat(out, ignore_index=True)


def calib():
    res, weights = [], {}
    for season in SEASONS:
        d = bt.data_for(season)
        fit = mv.fit_bps(d, d.deadlines[max(d.deadlines)], max(d.deadlines))
        weights[season] = {k: round(float(v), 2) for k, v in fit["w"].items()} | {"sigma": round(fit["sigma"], 2)}
        for label, model in [("old rate", "rate"), ("bps", "bps")]:
            mv.BONUS_MODEL = model
            t = time.time()
            R = rows_for(season)
            for pos in ["GKP", "DEF", "MID", "FWD", "All"]:
                g = R if pos == "All" else R[R.pos == pos]
                ap = g[g.minutes > 0]
                res.append({"season": season, "model": label, "position": pos,
                            "pred_bonus": round(g.pts_bonus.sum(), 1), "actual_bonus": int(g.bonus.sum()),
                            "pred/actual": round(g.pts_bonus.sum() / max(g.bonus.sum(), 1), 3),
                            "mse": round(float(((g.pts_bonus - g.bonus) ** 2).mean()), 4),
                            "spearman_appeared": round(float(spearmanr(ap.pts_bonus, ap.bonus).correlation), 4)})
            print(f"[{season}] {label}: {time.time() - t:.0f}s", flush=True)
    mv.BONUS_MODEL = "rate"
    S = pd.DataFrame(res)
    S.to_csv(OUT / "exp_bonus_calib.csv", index=False)
    (OUT / "exp_bonus_weights.json").write_text(json.dumps(weights, indent=1))
    pd.set_option("display.width", 220)
    print(S.to_string(index=False))
    print(json.dumps(weights, indent=1))


def cand():
    mv.BONUS_MODEL = "bps"
    for season in SEASONS:
        t = time.time()
        P, _ = bt.run_v2(season, "bonus", odds_weight=0.75)
        P.to_csv(OUT / f"cand_bonus_v2_{season}.csv", index=False)
        print(f"[{season}] candidate v2: {time.time() - t:.0f}s", flush=True)
    mv.BONUS_MODEL = "rate"


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "eval":
        from exp_defcon import evaluate
        evaluate("bonus")
    else:
        {"calib": calib, "cand": cand}[what]()
