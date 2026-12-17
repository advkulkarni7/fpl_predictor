"""Judge a candidate model change against the Phase 2 baseline.

  1. Two-season ranking test (main test): within-position rank correlation of the production mix
     (per-position mix of rescaled old / v2 / per-90), active players, per GW x position cell,
     paired against the baseline; bootstrap 95% intervals per position and overall, per season.
  2. Replay guardrail: the app strategy on the baseline's exact starts (with and without chips),
     paired difference in points/GW vs the baseline app, bootstrap 95% interval over cells.

A candidate supplies new v2 predictions per season (same layout as bt_v2_{season}.csv, one tag).
The v2 rescale (a + b x on active players) is refitted on 2025/26 for the candidate, the same way
the baseline's was (analysis/rescale.py).
"""
from __future__ import annotations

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
POS_LONG = sr.POS_LONG


def _table(season, v2_path=None, v2_tag="odds0.75"):
    base = pd.read_csv(OUT / f"bt_base_{season}.csv")
    v2 = pd.read_csv(v2_path or OUT / f"bt_v2_{season}.csv")
    if v2_path is None:          # the baseline file holds several odds weights
        v2 = v2[v2.tag == v2_tag]
    v2 = v2.groupby(["player_id", "round"])["xpts"].sum().rename("v2").reset_index()
    t = base.merge(v2, on=["player_id", "round"], how="left").fillna({"v2": 0.0})
    t["pos"] = t["position"].map(sr.POS_SHORT)
    return t


def fit_v2_affine(t0):
    out = {}
    for ps, long in POS_LONG.items():
        a = t0[(t0.position == long) & t0.active.astype(bool)]
        b, c = np.polyfit(a["v2"].values, a["total_points"].values, 1)
        out[ps] = (float(c), float(b))
    return out


def app_mix(t, v2_aff=None):
    act = t["active"].astype(bool).values
    one = np.ones(len(t))
    saved = {ps: mv.TO_ACTUAL[ps]["v2"] for ps in POS_LONG}
    if v2_aff:
        for ps in POS_LONG:
            mv.TO_ACTUAL[ps]["v2"] = v2_aff[ps]
    try:
        out = np.zeros(len(t))
        for ps, mix in mv.NEXT_GW_MIX.items():
            m = (t["pos"] == ps).values
            for src, w in mix.items():
                col = {"old": "fixed_xpts", "v2": "v2", "ppg90": "ppg90"}[src]
                out[m] += w * mv.to_actual(t[col].values[m], ps, src, act[m], one[m])
    finally:
        for ps in POS_LONG:
            mv.TO_ACTUAL[ps]["v2"] = saved[ps]
    return out


def ranking_test(cand_paths: dict):
    """Paired within-position rank correlation, candidate vs baseline production mix."""
    rows = []
    t0c = _table("2025-26", cand_paths["2025-26"])
    aff = fit_v2_affine(t0c)
    for season in ["2025-26", "2026-27"]:
        tb = _table(season)
        tc = _table(season, cand_paths[season])
        tb["base"] = app_mix(tb)
        tc["cand"] = app_mix(tc, aff)
        t = tb.merge(tc[["player_id", "round", "cand", "v2"]].rename(columns={"v2": "v2_cand"}),
                     on=["player_id", "round"], how="left")
        cells = cell_spearman(t, ["base", "cand", "v2", "v2_cand"])
        for pos in list(POS_LONG.values()) + ["All"]:
            c = cells if pos == "All" else cells[cells.position == pos]
            m, lo, hi, wins, n = boot_diff(c, "cand", "base")
            rows.append({"season": season, "position": pos, "base": round(c["base"].mean(), 4),
                         "cand": round(c["cand"].mean(), 4), "diff": round(m, 4), "ci_lo": round(lo, 4),
                         "ci_hi": round(hi, 4), "cand_wins": f"{wins}/{n}",
                         "v2_base": round(c["v2"].mean(), 4), "v2_cand": round(c["v2_cand"].mean(), 4)})
    return pd.DataFrame(rows), aff


def replay_test(cand_paths: dict, v2_aff: dict, seasons=("2025-26", "2026-27")):
    """App strategy on the baseline's starts with the candidate's predictions; paired vs baseline."""
    base = pd.read_csv(OUT / "replay_multistart.csv")
    base = base[base.strategy == "app"]
    saved = {ps: mv.TO_ACTUAL[ps]["v2"] for ps in POS_LONG}
    data = {}
    try:
        for ps in POS_LONG:
            mv.TO_ACTUAL[ps]["v2"] = v2_aff[ps]
        for season in seasons:
            data[season] = sr.season_data(season, v2_path=cand_paths[season])
        M = sr.multi_start(seasons=seasons, strategies={"app": {}}, data=data)
    finally:
        for ps in POS_LONG:
            mv.TO_ACTUAL[ps]["v2"] = saved[ps]
    m = M.merge(base[["season", "start", "variant", "per_gw"]].rename(columns={"per_gw": "base_per_gw"}),
                on=["season", "start", "variant"])
    m["diff"] = m["per_gw"] - m["base_per_gw"]
    rng = np.random.default_rng(0)
    rows = []
    for label, g in [("both seasons", m)] + [(s, m[m.season == s]) for s in seasons]:
        d = g["diff"].values
        bs = rng.choice(d, (5000, len(d))).mean(axis=1)
        rows.append({"scope": label, "cells": len(d), "base_per_gw": round(g["base_per_gw"].mean(), 2),
                     "cand_per_gw": round(g["per_gw"].mean(), 2), "diff": round(d.mean(), 2),
                     "ci_lo": round(np.percentile(bs, 2.5), 2), "ci_hi": round(np.percentile(bs, 97.5), 2),
                     "cand_better": f"{int((d > 0).sum())}/{len(d)}"})
    return pd.DataFrame(rows), m
