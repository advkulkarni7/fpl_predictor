"""Phase 2 item 8: fixture congestion and rotation with every competition (all_comps.py, ESPN).

  accuracy  walk-forward start / 60-minute accuracy (Brier, log loss) of the minutes models with
            MIN_FEATURES_LEAN (current) vs MIN_FEATURES_CONG, for squad players (minutes in their
            last 6 matches), overall and on congested matches: festive fixtures (20 Dec - 6 Jan) and
            matches with 3 days' rest or less next to a European or cup game (within 3 days)
  cand      v2 walk-forward with MIN_FEATURES_CONG; a control run of the baseline
  eval      ranking test and paired replay vs phase2 (wrap-up committed: new-player fill)

  .venv\\Scripts\\python analysis\\exp_congestion.py accuracy|cand|eval
"""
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

OUT = HERE / "out"
CACHE = HERE / "cache"
SEASONS = ["2025-26", "2026-27"]
BASE_V2 = {s: OUT / f"cand_movers_v2_{s}.csv" for s in SEASONS}          # phase2 after the wrap-up
BASE_CELLS = OUT / "exp_movers_replay_cells.csv"


def data(season):
    d = bt.data_for(season)
    if d.other_fx is None:
        mv.attach_all_comps(d, CACHE)
    return d


def congested(f):
    ko = pd.to_datetime(f["kickoff"], utc=True)
    festive = ((ko.dt.month == 12) & (ko.dt.day >= 20)) | ((ko.dt.month == 1) & (ko.dt.day <= 6))
    tight = (f["rest_before_all"] * 7 <= 3.01) & (f["cup_near"] > 0)
    return festive | tight, festive, tight


def scores(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(np.mean((p - y) ** 2)), float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def accuracy():
    rows = []
    for s in SEASONS:
        d = data(s)
        feat = mv.minutes_features(d)
        preds = []
        for k in bt.SEASONS[s]["k"]:
            test = feat[(feat["round"] == k) & (feat["app_frac6"] > 0)]
            if test.empty:
                continue
            out = test[["player_id", "round", "kickoff", "rest_before_all", "cup_near", "y_start", "y_60"]].copy()
            for name, fs in [("current", mv.MIN_FEATURES_LEAN), ("congestion", mv.MIN_FEATURES_CONG)]:
                mm = mv.fit_minutes_models(feat, k, features=fs)
                X = test[fs].values
                out[f"start_{name}"] = mm["y_start"].predict_proba(X)[:, 1]
                out[f"m60_{name}"] = mm["y_60"].predict_proba(X)[:, 1]
            preds.append(out)
        P = pd.concat(preds, ignore_index=True)
        allc, fest, tight = congested(P)
        for label, mask in [("all", np.ones(len(P), bool)), ("congested", allc.values), ("festive", fest.values),
                            ("<=3 days rest next to Europe/cup", tight.values)]:
            g = P[mask]
            if len(g) < 30:
                continue
            r = {"season": s, "matches": label, "rows": len(g)}
            for y, col in [("start", "y_start"), ("60 min", "y_60")]:
                pre = "start" if y == "start" else "m60"
                b0, l0 = scores(g[f"{pre}_current"].values, g[col].values)
                b1, l1 = scores(g[f"{pre}_congestion"].values, g[col].values)
                r.update({f"{y} Brier current": round(b0, 4), f"{y} Brier new": round(b1, 4),
                          f"{y} logloss current": round(l0, 4), f"{y} logloss new": round(l1, 4)})
            rows.append(r)
        print(f"  [{s}] accuracy done", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "exp_congestion_accuracy.csv", index=False)
    pd.set_option("display.width", 250)
    print(R.T.to_string())


def cand():
    for s in SEASONS:
        data(s)
        t = time.time()
        mv.MINUTES_FEATURES = mv.MIN_FEATURES_LEAN
        P, _ = bt.run_v2(s, "base", odds_weight=0.75)
        b = pd.read_csv(BASE_V2[s])
        m = P.merge(b, on=["player_id", "round", "fixture"], suffixes=("", "_b"))
        print(f"  [{s}] control: max |xpts - stored baseline| = {float((m.xpts - m.xpts_b).abs().max()):.6f}", flush=True)
        mv.MINUTES_FEATURES = mv.MIN_FEATURES_CONG
        P, _ = bt.run_v2(s, "congestion", odds_weight=0.75)
        P.to_csv(OUT / f"cand_congestion_v2_{s}.csv", index=False)
        mv.MINUTES_FEATURES = mv.MIN_FEATURES_LEAN
        print(f"  [{s}] candidate: {time.time() - t:.0f}s", flush=True)


def evaluate():
    import exp_history as eh
    eh.BASE_CELLS = BASE_CELLS
    paths = {s: OUT / f"cand_congestion_v2_{s}.csv" for s in SEASONS}
    R, aff = eh.ranking(BASE_V2, paths)
    P, cells = eh.replay(paths, aff)
    pd.set_option("display.width", 220)
    print(R.to_string(index=False))
    print(P.to_string(index=False))
    R.to_csv(OUT / "exp_congestion_ranking.csv", index=False)
    P.to_csv(OUT / "exp_congestion_replay.csv", index=False)
    cells.to_csv(OUT / "exp_congestion_replay_cells.csv", index=False)


if __name__ == "__main__":
    {"accuracy": accuracy, "cand": cand, "eval": evaluate}[sys.argv[1]]()
