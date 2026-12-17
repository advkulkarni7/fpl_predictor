"""Put each predictor on the actual-points scale per position before mixing.

Fitted on 2025/26, checked on 2026/27 (analysis/backtest.py tables). Compares:
  mean    actual = s * pred (ratio of means): fixes totals but over-predicts the top end
  affine  actual = a + b * pred on active players (zero projections stay zero): fixes totals
          and keeps the top end calibrated -> chosen, saved to out/affine_scales.json

Checks per season: predicted/actual totals by position, rank correlation (should not move),
active MAE, and the share and calibration of each GW's overall predicted top 50 by position.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")
from backtest import boot_diff, cell_spearman, season_table  # noqa: E402

OUT = HERE / "out"
SRC = {"old": "fixed_xpts", "v2": "v2_odds", "ppg90": "ppg90"}
MIX = {"Goalkeeper": {"v2": 1.0}, "Defender": {"v2": 0.9, "ppg90": 0.1},
       "Midfielder": {"old": 0.7, "v2": 0.3}, "Forward": {"v2": 0.8, "ppg90": 0.2}}
POS = list(MIX)


def fit(t0, method):
    sc = {}
    for pos in POS:
        g = t0[t0.position == pos]
        a = g[g.active]
        sc[pos] = {}
        for src, col in SRC.items():
            if method == "mean":
                sc[pos][src] = (0.0, float(g.total_points.mean() / g[col].mean()))
            else:
                b, c = np.polyfit(a[col].values, a.total_points.values, 1)
                sc[pos][src] = (float(c), float(b))
    return sc


def mixed(t, sc):
    out = pd.Series(0.0, index=t.index)
    for pos, mix in MIX.items():
        m = t.position == pos
        for src, w in mix.items():
            x = t.loc[m, SRC[src]]
            if sc is None:
                v = x
            else:
                a, b = sc[pos][src]
                v = np.where(t.loc[m, "active"], np.maximum(0, a + b * x), x) if a else b * x
            out[m] += w * v
    return out


def checks(t, col):
    tot = {p: round(t[t.position == p][col].sum() / t[t.position == p].total_points.sum(), 3) for p in POS}
    share, cal = [], []
    for _, g in t.groupby("round"):
        top = g.nlargest(50, col)
        share.append(top.position.value_counts(normalize=True))
        for p, gg in top.groupby("position"):
            cal.append((p, gg[col].mean(), gg.total_points.mean(), len(gg)))
    sh = pd.concat(share, axis=1).fillna(0).mean(axis=1).round(3).to_dict()
    c = pd.DataFrame(cal, columns=["p", "pred", "act", "n"]).groupby("p").apply(
        lambda d: round(np.average(d.act, weights=d.n) / np.average(d.pred, weights=d.n), 2)).to_dict()
    mae = {p: round((t[(t.position == p) & t.active][col] - t[(t.position == p) & t.active].total_points).abs().mean(), 3) for p in POS}
    return tot, sh, c, mae


def main():
    w = json.loads((OUT / "final_predictor_weights.json").read_text())
    tabs = {s: season_table(s, w["odds_weight"]) for s in ["2025-26", "2026-27"]}
    fits = {"mean": fit(tabs["2025-26"], "mean"), "affine": fit(tabs["2025-26"], "affine")}
    print("affine (a, b) on active players, 2025/26:")
    print(pd.DataFrame({p: {s: f"{v[0]:+.2f} + {v[1]:.2f}x" for s, v in d.items()} for p, d in fits["affine"].items()}).T)
    for s, t in tabs.items():
        t["raw"] = mixed(t, None)
        for name, sc in fits.items():
            t[name] = mixed(t, sc)
        act = {p: round(v, 3) for p, v in t.groupby("round").apply(
            lambda g: g.nlargest(50, "total_points").position.value_counts(normalize=True)).groupby(level=1).mean().items()}
        print(f"\n######## {s} ########  actual top-50 share {act}")
        cells = cell_spearman(t, ["raw", "mean", "affine"])
        for name in ["raw", "mean", "affine"]:
            tot, sh, c, mae = checks(t, name)
            d = boot_diff(cells, name, "raw") if name != "raw" else None
            print(f"  {name:<7} totals {tot}\n          top-50 share {sh}\n          top-50 actual/pred {c}\n"
                  f"          MAE active {mae}\n          rank corr {cells[name].mean():.4f}"
                  + (f"  (vs raw {d[0]:+.4f}, CI {d[1]:+.4f} to {d[2]:+.4f})" if d else ""))
    (OUT / "affine_scales.json").write_text(json.dumps(
        {p: {s: list(v) for s, v in d.items()} for p, d in fits["affine"].items()}, indent=1))


if __name__ == "__main__":
    main()
