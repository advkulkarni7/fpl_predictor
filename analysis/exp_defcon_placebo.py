"""Placebo for the replay guardrail (item 4): changes of the same size as the DC candidate's, but
scrambled across players so they carry no information. Each seed's predictions go through the
same paired replay vs current main. If placebos also land clearly below zero, the replay can't
tell a change this small from noise.

  .venv\\Scripts\\python analysis\\exp_defcon_placebo.py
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
from evaluate_change import _table, fit_v2_affine  # noqa: E402

OUT = HERE / "out"
SEASONS = ["2025-26", "2026-27"]


def placebo_preds(seed):
    rng = np.random.default_rng(seed)
    paths = {}
    for s in SEASONS:
        b = pd.read_csv(OUT / f"cand_minutes_lean_v2_{s}.csv")
        c = pd.read_csv(OUT / f"cand_defcon_v2_{s}.csv")[["player_id", "round", "fixture", "xpts"]]
        m = b.merge(c.rename(columns={"xpts": "xc"}), on=["player_id", "round", "fixture"], how="left")
        d = (m["xc"] - m["xpts"]).fillna(0.0)
        # scramble: each player gets another random player's delta series
        ids = m["player_id"].unique()
        perm = dict(zip(ids, rng.permutation(ids)))
        per = d.groupby(m["player_id"]).apply(list).to_dict()
        new = np.zeros(len(m))
        for pid, idx in m.groupby("player_id").indices.items():
            src = per.get(perm[pid], [0.0])
            new[idx] = [src[i % len(src)] for i in range(len(idx))]
        m["xpts"] = m["xpts"] + new
        p = OUT / f"placebo{seed}_v2_{s}.csv"
        m.drop(columns=["xc"]).to_csv(p, index=False)
        paths[s] = p
    return paths


def run(seed):
    paths = placebo_preds(seed)
    aff = fit_v2_affine(_table("2025-26", paths["2025-26"]))
    base = pd.read_csv(OUT / "exp_gk_mix_replay_cells.csv")[["season", "start", "variant", "per_gw"]]
    saved = {ps: mv.TO_ACTUAL[ps]["v2"] for ps in aff}
    try:
        for ps in aff:
            mv.TO_ACTUAL[ps]["v2"] = aff[ps]
        data = {s: sr.season_data(s, v2_path=paths[s]) for s in SEASONS}
        M = sr.multi_start(strategies={"app": {}}, data=data)
    finally:
        for ps in saved:
            mv.TO_ACTUAL[ps]["v2"] = saved[ps]
    m = M.merge(base.rename(columns={"per_gw": "base"}), on=["season", "start", "variant"])
    d = (m["per_gw"] - m["base"]).values
    bs = np.random.default_rng(0).choice(d, (5000, len(d))).mean(axis=1)
    return {"seed": seed, "diff": round(d.mean(), 2), "ci_lo": round(np.percentile(bs, 2.5), 2),
            "ci_hi": round(np.percentile(bs, 97.5), 2), "better": f"{int((d > 0).sum())}/{len(d)}",
            "cell_sd": round(d.std(), 2)}


if __name__ == "__main__":
    rows = [run(s) for s in (1, 2, 3)]
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "exp_defcon_placebo.csv", index=False)
    print(R.to_string(index=False))
