"""Phase 2 item 3: do shots on target predict keeper saves better than saves-per-xG?
Walk-forward; keepers with 60+ minutes; compares expected saves and save points with actuals."""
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
import backtest as bt  # noqa: E402


def run(season, mode):
    mv.SAVES_MODEL = mode
    d = bt.data_for(season)
    m = mv.ModelV2(d)
    out = []
    for k in bt.SEASONS[season]["k"]:
        if k not in d.deadlines:
            continue
        r, _ = m.predict_gw(k, odds_weight=0.75)
        g = r[(r.pos == "GKP") & (r.minutes >= 60)]
        out.append(g[["player_id", "round", "saves", "exp_saves", "pts_saves", "p_60"]])
    mv.SAVES_MODEL = "xg"
    return pd.concat(out)


rows = []
for season in ["2025-26", "2026-27"]:
    for mode in ["xg", "sot"]:
        g = run(season, mode)
        act_pts = (g.saves // 3).astype(float)
        pred_pts = g.pts_saves / g.p_60.clip(lower=0.05)
        rows.append({"season": season, "saves model": mode, "n": len(g),
                     "mae_saves": round(float((g.exp_saves - g.saves).abs().mean()), 3),
                     "bias": round(float((g.exp_saves - g.saves).mean()), 3),
                     "spearman": round(float(spearmanr(g.exp_saves, g.saves).correlation), 4),
                     "save_pts_mae": round(float((pred_pts - act_pts).abs().mean()), 3)})
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(HERE / "out" / "exp_saves.csv", index=False)
