"""Phase 2 item 4: defensive contributions (CBIT for defenders, CBIRT for midfielders/forwards).

Needs the count model from commit 0153255 (removed from fpl_model_v2.py afterwards):
  git checkout 0153255 -- fpl_model_v2.py   (then restore it with git checkout HEAD -- fpl_model_v2.py)

Walk-forward over both seasons (production settings: 75% market odds, lean minutes), one row per
player-fixture with the predicted chance of reaching the threshold (any minutes) and what happened.

  tune   on 2025/26: the shrinkage (pseudo-90s) and the negative-binomial size r by position,
         by the log-likelihood of full-match counts; opponent adjustment on/off
  calib  predicted vs actual threshold hits by position on both seasons, Brier / log loss,
         calibration by predicted band, for the old rate model and the chosen count model
  cand   write candidate v2 predictions (bt_v2 layout) for the ranking test and replay

  eval   ranking test and paired replay vs current main

  .venv\\Scripts\\python analysis\\exp_defcon.py tune|calib|cand|eval
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
warnings.filterwarnings("ignore")
import fpl_model_v2 as mv  # noqa: E402
import backtest as bt  # noqa: E402

OUT = HERE / "out"
SEASONS = ["2025-26", "2026-27"]
DEFAULTS = {k: (dict(v) if isinstance(v, dict) else v) for k, v in
            {k: getattr(mv, k, None) for k in ["DC_MODEL", "DC_PSEUDO_90S", "DC_DISPERSION", "DC_OPP", "DC_MU_SCALE"]}.items()}


def setup(**cfg):
    for k, v in DEFAULTS.items():
        setattr(mv, k, dict(v) if isinstance(v, dict) else v)
    mv.DC_MODEL = "count"
    for k, v in cfg.items():
        setattr(mv, k, v)


def rows_for(season):
    """Walk-forward player-fixture rows with predictions and outcomes."""
    d = bt.data_for(season)
    m = mv.ModelV2(d)
    out = []
    for k in bt.SEASONS[season]["k"]:
        if k not in d.deadlines:
            continue
        r, _ = m.predict_gw(k, odds_weight=0.75)
        keep = ["player_id", "fixture", "pos", "minutes", "defensive_contribution", "p_60", "p_app",
                "dc_rate", "p_dc", "xpts"] + [c for c in ["dc_mu90", "dc_rate_sub"] if c in r.columns]
        x = r[keep].copy()
        x["round"] = k
        out.append(x)
    R = pd.concat(out, ignore_index=True)
    R = R[R.pos != "GKP"]
    R["hit"] = (R["defensive_contribution"] >= R["pos"].map(mv.DC_THRESHOLD)) & (R["minutes"] > 0)
    return R


def count_loglik(R, size):
    """Mean log-likelihood of full-match (85+ min) counts given the predicted mean."""
    f = R[R.minutes >= 85]
    mu = np.clip(f["dc_mu90"].values * f["minutes"].values / 90.0, 1e-6, None)
    y = f["defensive_contribution"].values
    if size is None:
        return float(poisson.logpmf(y, mu).mean())
    return float(nbinom.logpmf(y, size, size / (size + mu)).mean())


def scores(R, label):
    rows = []
    for pos in ["DEF", "MID", "FWD", "All"]:
        g = R if pos == "All" else R[R.pos == pos]
        p = np.clip(g["p_dc"].values, 1e-6, 1 - 1e-6)
        y = g["hit"].values.astype(float)
        base = np.clip(np.full_like(p, y.mean()), 1e-6, 1 - 1e-6)
        rows.append({"model": label, "position": pos, "rows": len(g), "pred_hits": round(p.sum(), 1),
                     "actual_hits": int(y.sum()), "pred/actual": round(p.sum() / max(y.sum(), 1), 3),
                     "brier": round(float(np.mean((p - y) ** 2)), 5),
                     "logloss": round(float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), 5),
                     "logloss_const": round(float(-np.mean(y * np.log(base) + (1 - y) * np.log(1 - base))), 5)})
    return rows


def bands(R, label):
    b = pd.cut(R["p_dc"], [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 1.0], include_lowest=True)
    g = R.groupby([R.pos, b], observed=True).agg(n=("hit", "size"), pred=("p_dc", "mean"), actual=("hit", "mean"))
    g = g[g.n >= 20].round(3).reset_index().rename(columns={"p_dc": "band"})
    g.insert(0, "model", label)
    return g


def tune():
    res = []
    for k90 in [2.0, 4.0, 8.0]:
        for opp in [None, "team"]:
            setup(DC_PSEUDO_90S=k90, DC_OPP=opp)
            R = rows_for("2025-26")
            row = {"pseudo_90s": k90, "opp": opp or "none"}
            for pos in ["DEF", "MID", "FWD"]:
                g = R[R.pos == pos]
                lls = {r: count_loglik(g, r) for r in [None, 4.0, 8.0, 12.0, 20.0, 40.0]}
                best = max(lls, key=lls.get)
                row[f"{pos}_ll"] = round(lls[best], 4)
                row[f"{pos}_r"] = best
            res.append(row)
            print(row, flush=True)
    setup(DC_MODEL=DEFAULTS["DC_MODEL"])
    T = pd.DataFrame(res)
    T.to_csv(OUT / "exp_defcon_tune.csv", index=False)
    pd.set_option("display.width", 220)
    print(T.to_string(index=False))


def calib(cfg):
    allrows, allbands = [], []
    for season in SEASONS:
        for label, c in [("old rate", {"DC_MODEL": "rate"}), ("count", cfg)]:
            setup(**c)
            t = time.time()
            R = rows_for(season)
            for row in scores(R, label):
                allrows.append({"season": season, **row})
            bb = bands(R, label)
            bb.insert(0, "season", season)
            allbands.append(bb)
            print(f"[{season}] {label}: {time.time() - t:.0f}s", flush=True)
    setup()
    S, B = pd.DataFrame(allrows), pd.concat(allbands)
    S.to_csv(OUT / "exp_defcon_calib.csv", index=False)
    B.to_csv(OUT / "exp_defcon_bands.csv", index=False)
    pd.set_option("display.width", 220)
    print(S.to_string(index=False))
    print(B.to_string(index=False))


def cand(cfg):
    setup(**cfg)
    for season in SEASONS:
        t = time.time()
        P, T = bt.run_v2(season, "defcon", odds_weight=0.75)
        P.to_csv(OUT / f"cand_defcon_v2_{season}.csv", index=False)
        print(f"[{season}] candidate v2: {time.time() - t:.0f}s", flush=True)
    setup(DC_MODEL="rate")
    for season in SEASONS:   # baseline re-run with today's code, to check it matches the stored one
        P, _ = bt.run_v2(season, "base", odds_weight=0.75)
        P.to_csv(OUT / f"base_now_v2_{season}.csv", index=False)
    setup()


def evaluate(tag="defcon"):
    """Two-season ranking test and paired replay, candidate (analysis/out/cand_{tag}_v2_*.csv) vs
    current main (lean-minutes v2, production mix). Each side's v2 rescale is fitted on 2025/26
    the same way. Also used by item 5 (exp_bonus.py)."""
    import season_replay as sr
    from backtest import boot_diff, cell_spearman
    from evaluate_change import _table, app_mix, fit_v2_affine
    base_p = {s: OUT / f"cand_minutes_lean_v2_{s}.csv" for s in SEASONS}
    cand_p = {s: OUT / f"cand_{tag}_v2_{s}.csv" for s in SEASONS}
    aff_b = fit_v2_affine(_table("2025-26", base_p["2025-26"]))
    aff_c = fit_v2_affine(_table("2025-26", cand_p["2025-26"]))
    prod = {ps: mv.TO_ACTUAL[ps]["v2"] for ps in aff_b}
    print("v2 rescale (a, b): production", prod, "\n  baseline refit", aff_b, "\n  candidate refit", aff_c)
    rows = []
    for s in SEASONS:
        tb, tc = _table(s, base_p[s]), _table(s, cand_p[s])
        tb["base"] = app_mix(tb, aff_b)
        tc["cand"] = app_mix(tc, aff_c)
        t = tb.merge(tc[["player_id", "round", "cand"]], on=["player_id", "round"], how="left")
        cells = cell_spearman(t, ["base", "cand"])
        for pos in ["Goalkeeper", "Defender", "Midfielder", "Forward", "All"]:
            c = cells if pos == "All" else cells[cells.position == pos]
            m, lo, hi, wins, n = boot_diff(c, "cand", "base")
            rows.append({"season": s, "position": pos, "base": round(c.base.mean(), 4), "cand": round(c.cand.mean(), 4),
                         "diff": round(m, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "cand_wins": f"{wins}/{n}"})
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print("\n== Two-season ranking test (production mix, active players) ==")
    print(R.to_string(index=False))

    base = pd.read_csv(OUT / "exp_gk_mix_replay_cells.csv")[["season", "start", "variant", "per_gw"]]   # current main
    saved = dict(prod)
    try:
        for ps in aff_c:
            mv.TO_ACTUAL[ps]["v2"] = aff_c[ps]
        data = {s: sr.season_data(s, v2_path=cand_p[s]) for s in SEASONS}
        M = sr.multi_start(strategies={"app": {}}, data=data)
    finally:
        for ps in saved:
            mv.TO_ACTUAL[ps]["v2"] = saved[ps]
    m = M.merge(base.rename(columns={"per_gw": "base_per_gw"}), on=["season", "start", "variant"])
    m["diff"] = m["per_gw"] - m["base_per_gw"]
    rng = np.random.default_rng(0)
    rep = []
    for label, g in [("both seasons", m)] + [(s, m[m.season == s]) for s in SEASONS]:
        d = g["diff"].values
        bs = rng.choice(d, (5000, len(d))).mean(axis=1)
        rep.append({"scope": label, "cells": len(d), "base": round(g.base_per_gw.mean(), 2), "cand": round(g.per_gw.mean(), 2),
                    "diff": round(d.mean(), 2), "ci_lo": round(np.percentile(bs, 2.5), 2),
                    "ci_hi": round(np.percentile(bs, 97.5), 2), "cand_better": f"{int((d > 0).sum())}/{len(d)}"})
    P = pd.DataFrame(rep)
    print("\n== Replay guardrail (app, paired vs current main, pts/GW) ==")
    print(P.to_string(index=False))
    R.to_csv(OUT / f"exp_{tag}_ranking.csv", index=False)
    P.to_csv(OUT / f"exp_{tag}_replay.csv", index=False)
    m.to_csv(OUT / f"exp_{tag}_replay_cells.csv", index=False)
    (OUT / f"exp_{tag}_affine.json").write_text(json.dumps({"base": aff_b, "cand": aff_c, "production": prod}, indent=1))


def picks(tag="defcon"):
    """What the replay does differently with the count model: per start x variant, transfers,
    hits, chips, captain points, XI shape and points by position, and the players each side held."""
    import season_replay as sr
    aff = json.loads((OUT / f"exp_{tag}_affine.json").read_text())
    paths = {"base": {s: OUT / f"cand_minutes_lean_v2_{s}.csv" for s in SEASONS},
             "count": {s: OUT / f"cand_{tag}_v2_{s}.csv" for s in SEASONS}}
    saved = {ps: mv.TO_ACTUAL[ps]["v2"] for ps in sr.POS_LONG}
    cells, held = [], []
    for s in SEASONS:
        D = {}
        for lab in paths:
            for ps in sr.POS_LONG:
                mv.TO_ACTUAL[ps]["v2"] = tuple(aff["base" if lab == "base" else "cand"][ps])
            D[lab] = sr.season_data(s, v2_path=paths[lab][s])
        for ps in saved:
            mv.TO_ACTUAL[ps]["v2"] = saved[ps]
        starts, end = sr.STARTS[s]
        pts, pos = D["base"]["pts"], D["base"]["pos"]
        for st in starts:
            for variant, used in [("chips", None), ("no chips", sr.NO_CHIPS)]:
                L = {lab: sr.replay(D[lab], "app", st, end, chips_used=used) for lab in D}
                row = {"season": s, "start": st, "variant": variant}
                for lab, df in L.items():
                    xi_pos = {p: 0.0 for p in sr.SQUAD}
                    xi_n = {p: 0 for p in sr.SQUAD}
                    for _, r in df.iterrows():
                        for i in r.xi:
                            xi_pos[pos[i]] += float(pts[r.gw].get(i, 0))
                            xi_n[pos[i]] += 1
                        for i in r.squad:
                            held.append({"season": s, "start": st, "variant": variant, "model": lab, "gw": r.gw,
                                         "player_id": i, "pos": pos[i], "pts": float(pts[r.gw].get(i, 0)),
                                         "in_xi": i in r.xi})
                    n = len(df)
                    row.update({f"{lab}_per_gw": round(df.points.mean(), 2), f"{lab}_transfers": int(df.transfers[df.transfers < 15].sum()),
                                f"{lab}_hits": int(df.hits.sum()), f"{lab}_chips": " ".join(f"{c}{g}" for c, g in zip(df.chip, df.gw) if c),
                                f"{lab}_cap_pts": round(df.cap_pts.mean(), 2)})
                    for p in sr.SQUAD:
                        row[f"{lab}_{p[:3]}_xi"] = round(xi_n[p] / n, 2)
                        row[f"{lab}_{p[:3]}_pts"] = round(xi_pos[p] / n, 2)
                same = [a == b for a, b in zip(L["base"].squad, L["count"].squad)]
                row["first_diff_gw"] = int(L["base"].gw.iloc[same.index(False)]) if False in same else None
                row["same_squad_gws"] = f"{sum(same)}/{len(same)}"
                cells.append(row)
                print(row, flush=True)
    C, H = pd.DataFrame(cells), pd.DataFrame(held)
    C.to_csv(OUT / "exp_defcon_picks_cells.csv", index=False)
    H.to_csv(OUT / "exp_defcon_picks_held.csv", index=False)
    pd.set_option("display.width", 250)
    num = [c for c in C.columns if C[c].dtype != object and c not in ("start", "first_diff_gw")]
    print(C.groupby("season")[num].mean().round(2).T.to_string())
    # players one side held much more than the other (GW counts), with their points per GW held
    g = H.groupby(["model", "player_id", "pos"]).agg(gws=("gw", "size"), pts=("pts", "sum")).reset_index()
    w = g.pivot_table(index=["player_id", "pos"], columns="model", values=["gws", "pts"], fill_value=0)
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w["d_gws"] = w["gws_count"] - w["gws_base"]
    w = w.reset_index()
    for side, asc in [("held more by count", False), ("held more by base", True)]:
        t = w.sort_values("d_gws", ascending=asc).head(12)
        t = t.assign(pts_per_gw_count=(t.pts_count / t.gws_count.clip(lower=1)).round(2),
                     pts_per_gw_base=(t.pts_base / t.gws_base.clip(lower=1)).round(2))
        print(f"\n{side}:")
        print(t[["player_id", "pos", "gws_base", "gws_count", "d_gws", "pts_per_gw_base", "pts_per_gw_count"]].to_string(index=False))


if __name__ == "__main__":
    what = sys.argv[1]
    cfg = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    if "DC_DISPERSION" in cfg:
        cfg["DC_DISPERSION"] = {k: (None if v is None else float(v)) for k, v in cfg["DC_DISPERSION"].items()}
    {"tune": lambda: tune(), "calib": lambda: calib(cfg), "cand": lambda: cand(cfg),
     "eval": lambda: evaluate(), "picks": lambda: picks()}[what]()
