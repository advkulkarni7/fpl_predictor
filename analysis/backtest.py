"""Two-season walk-forward: v2 (+ market odds, + calibration, + per-90 blend) vs the fixed old
model and points per 90. Parameters are chosen on 2025/26 and checked on 2026/27.

  stage 1  fixed old model + baselines per season          -> out/bt_base_{season}.csv
  stage 2  v2 with odds weights 0, .25, .5, .75, 1         -> out/bt_v2_{season}.csv, bt_team_{season}.csv
  stage 3  choose odds weight + calibration on 2025/26, rerun v2 final on both seasons
  stage 4  per-position blend weights on 2025/26; metrics + bootstrap on both seasons

Run: .venv\\Scripts\\python analysis\\backtest.py [stage ...]   (default: all)
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")
import walk_forward as wf  # noqa: E402
import model_v2 as mv  # noqa: E402
from odds import market_lambdas  # noqa: E402

OUT = HERE / "out"
SEASONS = {"2025-26": {"k": range(4, 39), "fd": "2526"}, "2026-27": {"k": range(4, 16), "fd": "2627"}}
ODDS_WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]
POS_LONG = {"GKP": "Goalkeeper", "DEF": "Defender", "MID": "Midfielder", "FWD": "Forward"}
_DATA = {}


def data_for(season):
    if season not in _DATA:
        d = mv.load_data() if season == "2026-27" else mv.load_vaastav_season("2025-26", "2024-25")
        d.odds = market_lambdas(SEASONS[season]["fd"], d.fixtures, d.team_names)
        _DATA[season] = d
    return _DATA[season]


# ── stage 1: fixed old model + baselines ─────────────────────────────────────

def stage1(season):
    d = data_for(season)
    pm = d.pm.copy()
    pm["kickoff_time"] = pm["kickoff"]
    frames = []
    for pid, h in pm.groupby("player_id"):
        h = wf.engineer(h.copy())
        frames.append(h)
    df = pd.concat(frames, ignore_index=True)
    df["position"] = df["pos"].map(POS_LONG)
    rows_out = []
    for k in SEASONS[season]["k"]:
        avail = df[df["round"] < k].copy()
        opp = avail.groupby("opponent_team")["goals_scored"].mean().to_dict()
        avail["opp_strength"] = avail["opponent_team"].map(opp).fillna(1.0)
        models = wf.train_position_models(avail)
        rk = df[df["round"] == k].copy()
        if rk.empty:
            continue
        rk["opp_strength"] = rk["opponent_team"].map(opp).fillna(1.0)
        pr = wf.predict(models, rk)
        res = rk[["player_id", "position", "round", "total_points"]].copy()
        res["active"] = rk["roll3_mins"].fillna(0).values > 0
        res["fixed_xpts"], res["fixed_lo"], res["fixed_hi"] = pr["xpts"].values, pr["lo"].values, pr["hi"].values
        res = wf.baselines(df[df["round"] < k], res, d.deadlines[k])
        rows_out.append(res.groupby(["player_id", "position", "round"], as_index=False).agg(
            total_points=("total_points", "sum"), active=("active", "max"), fixed_xpts=("fixed_xpts", "sum"),
            fixed_lo=("fixed_lo", "sum"), fixed_hi=("fixed_hi", "sum"), last5=("last5", "sum"),
            ppg90=("ppg90", "sum"), fplform=("fplform", "sum")))
        print(f"  [{season}] stage1 GW{k}", flush=True)
    out = pd.concat(rows_out, ignore_index=True)
    out.to_csv(OUT / f"bt_base_{season}.csv", index=False)
    return out


# ── stage 2/3: v2 variants ───────────────────────────────────────────────────

def run_v2(season, tag, **kw):
    d = data_for(season)
    m = mv.ModelV2(d)
    players, teams = [], []
    for k in SEASONS[season]["k"]:
        if k not in d.deadlines:
            continue
        r, lam = m.predict_gw(k, **kw)
        r["round"] = k
        players.append(r[["player_id", "round", "fixture", "xpts", "lo", "hi", "p_goal", "goals_scored",
                          "share_xg", "lam_for", "p_60", "p_app", "total_points"]])
        fin = d.fixtures[(d.fixtures.event == k) & (d.fixtures.finished == True)].set_index("id")
        for _, f in lam.iterrows():
            if f.id in fin.index:
                g = fin.loc[f.id]
                for side, opp in [("h", "a"), ("a", "h")]:
                    teams.append({"round": k, "fixture": f.id, "lam": f[f"lam_{side}"],
                                  "lam_model": f[f"lam_{side}_model"], "lam_opp": f[f"lam_{opp}"],
                                  "goals": g[f"team_{side}_score"], "conceded": g[f"team_{opp}_score"]})
    P = pd.concat(players, ignore_index=True)
    T = pd.DataFrame(teams)
    P["tag"], T["tag"] = tag, tag
    return P, T


def stage2(season):
    Ps, Ts = [], []
    for w in ODDS_WEIGHTS:
        t = time.time()
        P, T = run_v2(season, f"odds{w}", odds_weight=w)
        Ps.append(P)
        Ts.append(T)
        print(f"  [{season}] v2 odds_weight={w}: {time.time() - t:.0f}s", flush=True)
    pd.concat(Ps).to_csv(OUT / f"bt_v2_{season}.csv", index=False)
    pd.concat(Ts).to_csv(OUT / f"bt_team_{season}.csv", index=False)


def poisson_dev(lam, y):
    lam = np.clip(lam, 1e-6, None)
    return float(np.mean(lam - y * np.log(lam)))


def fit_cs_cal(T):
    cs = np.clip(np.exp(-T["lam_opp"].values), 1e-4, 1 - 1e-4)
    x = np.log(cs / (1 - cs))
    y = (T["conceded"].values == 0).astype(float)

    def nll(p):
        q = 1 / (1 + np.exp(-(p[0] + p[1] * x)))
        q = np.clip(q, 1e-6, 1 - 1e-6)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
    return tuple(minimize(nll, [0.0, 1.0], method="Nelder-Mead").x)


def fit_xg_cal(P):
    """goals ~ Poisson(c * x**d * m) with x = share_xg * lam_for (per-90 xG), m = expected minutes / 90."""
    x = (P["share_xg"] * P["lam_for"]).clip(lower=1e-6).values
    m = ((P["p_60"] * 87 + (P["p_app"] - P["p_60"]).clip(lower=0) * 25) / 90).values
    y = P["goals_scored"].values

    def nll(p):
        lam = np.exp(p[0]) * x ** p[1] * m
        return float(np.mean(lam - y * np.log(np.clip(lam, 1e-9, None))))
    r = minimize(nll, [0.0, 1.0], method="Nelder-Mead")
    return float(np.exp(r.x[0])), float(r.x[1])


def stage3():
    """Choose the odds weight and calibration on 2025/26; run the final v2 on both seasons."""
    T = pd.read_csv(OUT / "bt_team_2025-26.csv")
    dev = T.groupby("tag").apply(lambda g: poisson_dev(g["lam"].values, g["goals"].values))
    best_tag = dev.idxmin()
    w = float(best_tag.replace("odds", ""))
    Tb = T[T.tag == best_tag]
    Pb = pd.read_csv(OUT / "bt_v2_2025-26.csv")
    Pb = Pb[Pb.tag == best_tag]
    cs_cal = fit_cs_cal(Tb)
    xg_cal = fit_xg_cal(Pb)
    params = {"odds_weight": w, "team_deviance_by_weight": dev.round(5).to_dict(),
              "cs_cal": cs_cal, "xg_cal": xg_cal}
    (OUT / "bt_params.json").write_text(json.dumps(params, indent=2))
    print("  chosen on 2025/26:", params, flush=True)
    for season in SEASONS:
        P, T2 = run_v2(season, "final", odds_weight=w, cs_cal=cs_cal, xg_cal=xg_cal)
        P.to_csv(OUT / f"bt_v2final_{season}.csv", index=False)
        T2.to_csv(OUT / f"bt_teamfinal_{season}.csv", index=False)
        print(f"  [{season}] v2 final done", flush=True)


# ── stage 4: blend + metrics ─────────────────────────────────────────────────

def season_table(season, w_odds):
    base = pd.read_csv(OUT / f"bt_base_{season}.csv")
    v2 = pd.read_csv(OUT / f"bt_v2_{season}.csv")
    fin = pd.read_csv(OUT / f"bt_v2final_{season}.csv")
    agg = lambda P, name: P.groupby(["player_id", "round"]).agg(
        **{f"{name}": ("xpts", "sum"), f"{name}_lo": ("lo", "sum"), f"{name}_hi": ("hi", "sum")}).reset_index()
    t = base.merge(agg(v2[v2.tag == "odds0.0"], "v2"), on=["player_id", "round"], how="left")
    t = t.merge(agg(v2[v2.tag == f"odds{w_odds}"], "v2_odds"), on=["player_id", "round"], how="left")
    t = t.merge(agg(fin, "v2_final"), on=["player_id", "round"], how="left")
    for c in ["v2", "v2_odds", "v2_final"]:
        t[c] = t[c].fillna(0.0)
    return t


def cell_spearman(t, preds):
    a = t[t.active]
    rows = []
    for (k, pos), g in a.groupby(["round", "position"]):
        if len(g) < 8:
            continue
        r = {"round": k, "position": pos}
        for p in preds:
            rho = spearmanr(g[p], g["total_points"]).correlation
            r[p] = rho if rho == rho else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def boot_diff(cells, a, b, n=4000, seed=0):
    d = (cells[a] - cells[b]).dropna().values
    rng = np.random.default_rng(seed)
    bs = rng.choice(d, (n, len(d))).mean(axis=1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), int((d > 0).sum()), len(d)


def stage4():
    params = json.loads((OUT / "bt_params.json").read_text())
    w = params["odds_weight"]
    tabs = {s: season_table(s, w) for s in SEASONS}
    # per-position blend weights on 2025/26
    grid = np.round(np.arange(0, 1.01, 0.1), 2)
    blend_w = {}
    t0 = tabs["2025-26"]
    for pos in POS_LONG.values():
        best = None
        for b in grid:
            tt = t0[t0.position == pos].copy()
            tt["blend"] = b * tt["v2_final"] + (1 - b) * tt["ppg90"]
            score = cell_spearman(tt, ["blend"])["blend"].mean()
            if best is None or score > best[1]:
                best = (b, score)
        blend_w[pos] = float(best[0])
    params["blend_v2_weight"] = blend_w
    (OUT / "bt_params.json").write_text(json.dumps(params, indent=2))
    preds = ["fixed_xpts", "ppg90", "last5", "v2", "v2_odds", "v2_final", "blend"]
    summary = {}
    for s, t in tabs.items():
        t["blend"] = t["position"].map(blend_w) * t["v2_final"] + (1 - t["position"].map(blend_w)) * t["ppg90"]
        cells = cell_spearman(t, preds)
        cells.to_csv(OUT / f"bt_cells_{s}.csv", index=False)
        by_pos = cells.groupby("position")[preds].mean()
        by_pos.loc["All"] = cells[preds].mean()
        mae = t[t.active].groupby("position").apply(lambda g: pd.Series({p: (g[p] - g.total_points).abs().mean() for p in preds}))
        mae.loc["All"] = pd.Series({p: (t[t.active][p] - t[t.active].total_points).abs().mean() for p in preds})
        cov = {}
        for v in ["fixed", "v2", "v2_final"]:
            a = t[t.active]
            cov[v] = a.groupby("position").apply(lambda g: ((g.total_points >= g[f"{v}_lo"]) & (g.total_points <= g[f"{v}_hi"])).mean()).round(3).to_dict()
        top = {}
        for p in preds:
            hits = []
            for k, g in t.groupby("round"):
                at = set(g.nlargest(20, "total_points").player_id)
                hits.append(len(set(g.nlargest(20, p).player_id) & at) / 20)
            top[p] = float(np.mean(hits))
        boots = {}
        for a in ["v2", "v2_odds", "v2_final", "blend"]:
            for b in ["fixed_xpts", "ppg90"]:
                boots[f"{a} - {b}"] = [round(x, 3) if isinstance(x, float) else x for x in boot_diff(cells, a, b)]
            for pos in POS_LONG.values():
                c = cells[cells.position == pos]
                for b in ["fixed_xpts", "ppg90"]:
                    boots[f"{a} - {b} [{pos}]"] = [round(x, 3) if isinstance(x, float) else x for x in boot_diff(c, a, b)]
        summary[s] = {"spearman": by_pos.round(3), "mae": mae.round(3), "coverage": cov, "top20": top, "boot": boots}

    # calibration (v2 base vs final) per season
    calib = {}
    for s in SEASONS:
        T = pd.read_csv(OUT / f"bt_team_{s}.csv")
        Tf = pd.read_csv(OUT / f"bt_teamfinal_{s}.csv")
        P = pd.read_csv(OUT / f"bt_v2_{s}.csv")
        Pf = pd.read_csv(OUT / f"bt_v2final_{s}.csv")
        res = {}
        for name, TT in [("v2", T[T.tag == "odds0.0"]), (f"v2_odds{w}", T[T.tag == f"odds{w}"]), ("v2_final", Tf)]:
            cs = np.exp(-TT.lam_opp.values)
            y = (TT.conceded.values == 0).astype(float)
            res[name] = {"cs_brier": float(np.mean((cs - y) ** 2)), "league_rate_brier": float(np.mean((y.mean() - y) ** 2)),
                         "goal_dev": poisson_dev(TT.lam.values, TT.goals.values),
                         "cs_bins": _bins(cs, y)}
        for name, PP in [("v2", P[P.tag == "odds0.0"]), ("v2_final", Pf)]:
            y = (PP.goals_scored.values > 0).astype(float)
            p = PP.p_goal.values
            if name == "v2_final":   # p_goal is recomputed inside expected_points from calibrated shares
                pass
            res[name + "_goal"] = {"brier": float(np.mean((p - y) ** 2)), "bins": _bins(p, y, (0, .05, .1, .2, .3, .4, 1))}
        calib[s] = res
    return summary, calib, params


def _bins(p, y, edges=(0, .1, .2, .3, .4, .5, 1)):
    df = pd.DataFrame({"p": p, "y": y})
    df["b"] = pd.cut(df.p, edges, include_lowest=True)
    g = df.groupby("b", observed=True).agg(n=("y", "size"), pred=("p", "mean"), obs=("y", "mean")).round(3)
    return {str(k): v for k, v in g.to_dict("index").items()}


def main(stages):
    if "1" in stages:
        for s in SEASONS:
            stage1(s)
    if "2" in stages:
        for s in SEASONS:
            stage2(s)
    if "3" in stages:
        stage3()
    if "4" in stages:
        summary, calib, params = stage4()
        pd.set_option("display.width", 220)
        print("\nPARAMS", json.dumps(params, indent=1))
        for s, r in summary.items():
            print(f"\n######## {s} ########")
            print("Spearman (active) by position:\n", r["spearman"])
            print("MAE (active):\n", r["mae"])
            print("Top-20 hit rate:", {k: round(v, 3) for k, v in r["top20"].items()})
            print("Coverage q10-q90 (active):", r["coverage"])
            print("Bootstrap (mean diff, CI lo, CI hi, wins, cells):")
            for k, v in r["boot"].items():
                print(f"   {k:<40} {v}")
        print("\nCALIBRATION", json.dumps(calib, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1:] or ["1", "2", "3", "4"])
