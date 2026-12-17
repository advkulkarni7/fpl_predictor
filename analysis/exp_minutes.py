"""Phase 2 item 2: minutes model experiments.

Walk-forward per season (fit on GWs < k, predict GW k, k = 4..end) for P(start), P(60+), P(appear):
  base        logistic, current features
  logit+new   logistic, + congestion / Europe / returns / rotation / churn
  hgb         gradient-boosted trees, current features
  hgb+new     gradient-boosted trees, all features
Scores: Brier and log loss, overall and for "decision" players (started at least once in the last 6).
Run: .venv\\Scripts\\python analysis\\exp_minutes.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
warnings.filterwarnings("ignore")
import fpl_model_v2 as mv  # noqa: E402

CONFIGS = {
    "base": (mv.MIN_FEATURES, "logit"),
    "logit+new": (mv.MIN_FEATURES + mv.MIN_FEATURES_EXTRA, "logit"),
    "hgb": (mv.MIN_FEATURES, "hgb"),
    "hgb+new": (mv.MIN_FEATURES + mv.MIN_FEATURES_EXTRA, "hgb"),
}
TARGETS = {"y_start": "start", "y_60": "60+", "y_app": "appear"}


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def logloss(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def run(season):
    d = mv.load_data() if season == "2026-27" else mv.load_vaastav_season("2025-26", "2024-25")
    feat = mv.minutes_features(d)
    last = int(feat["round"].max())
    preds = []
    for k in range(4, last + 1):
        test = feat[feat["round"] == k]
        if test.empty:
            continue
        out = test[["player_id", "round", "y_start", "y_60", "y_app", "start_frac6", "pos"]].copy()
        for name, (feats, kind) in CONFIGS.items():
            mm = mv.fit_minutes_models(feat, k, features=feats, kind=kind)
            X = test[feats].values
            for y in TARGETS:
                out[f"{name}|{y}"] = mm[y].predict_proba(X)[:, 1]
        preds.append(out)
    P = pd.concat(preds, ignore_index=True)
    rows = []
    for subset, g in [("all", P), ("decision", P[P["start_frac6"] > 0])]:
        for y, label in TARGETS.items():
            for name in CONFIGS:
                p = g[f"{name}|{y}"].values
                rows.append({"season": season, "subset": subset, "target": label, "config": name,
                             "brier": brier(p, g[y].values), "logloss": logloss(p, g[y].values), "n": len(g)})
    return pd.DataFrame(rows), P


def main():
    res = []
    for season in ["2025-26", "2026-27"]:
        r, P = run(season)
        res.append(r)
        P.to_csv(HERE / "out" / f"exp_minutes_preds_{season}.csv", index=False)
    R = pd.concat(res)
    R.to_csv(HERE / "out" / "exp_minutes.csv", index=False)
    pd.set_option("display.width", 200)
    for metric in ["brier", "logloss"]:
        t = R.pivot_table(index=["season", "subset", "target"], columns="config", values=metric)[list(CONFIGS)]
        print(f"\n== {metric} (lower is better) ==")
        print(t.round(4))


if __name__ == "__main__":
    main()
