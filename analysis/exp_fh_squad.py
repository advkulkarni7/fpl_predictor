"""Free Hit squad, item 3: which Free Hit pick scores more on past weeks, with actual points.

For every GW the season replay covers (2025/26 GW4-38, 2026/27 GW4-15; the frozen data/projections
snapshots, 2026/27 GW16 and GW17, weren't finished weeks yet), a Free Hit squad is picked from that
week's projections (the replay's walk-forward app prediction, pred_app) and prices, with £100.0M:

  pick   chip_planner.free_hit_pick as the app uses it: the best XI by projected points (players
         over 0.5, within £100.0M less the £17.0M bench reserve, 3 per club), the best bench the
         money left buys, Home's captain and vice-captain, the bench in autosub order.
  joint  all 15 in one solve (the fh-squad branch's item 1, commit b1a606a: the XI's points with the
         captain twice plus the bench at the planner's 0.1 weight); run with --code pointing at a
         folder holding that commit's chip_planner.py.

Each is scored with actual points: the XI, the captain once more (the vice-captain if the captain
played 0 minutes), and FPL's autosubs (tm.autosubs: a starter with 0 minutes is replaced by the first
bench player who played and keeps a legal formation; the bench goalkeeper for the goalkeeper). Start
chance: the minutes model's chance of 60+ minutes (p_60 in cand_movers_v2; a double's higher one),
given as p_plays_full.

Result (20 Dec 2026, 47 GWs, three runs at a time, no solve at a time limit): joint - pick = -0.34
pts/GW (95% interval -2.49 to +1.81; 2025/26 -0.29, 2026/27 -0.50; joint better in 14 GWs, pick in
17); the control (pick vs pick) 0 in every GW. The joint solve's XI scored ~0.7 less, its autosubs
~0.3 more, so the app keeps "pick". (The first run, -0.32 (-2.44 to +1.81), had one illegal "pick"
week: 2025/26 GW5's bench went over budget, £104.5M, because no bench fit the £17.0M the XI left and
the solver's status wasn't checked; free_hit_pick now leaves £0.5M more until one fits.)

  .venv\\Scripts\\python analysis\\exp_fh_squad.py LABEL SEASON OUT_CSV [--code DIR]
  .venv\\Scripts\\python analysis\\exp_fh_squad.py compare A.csv B.csv     (B - A per GW, 95% interval)
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
BUDGET = 100.0                       # a fresh squad's money in FPL
if "--code" in sys.argv:             # another chip_planner.py (the joint solve's) before this repo's
    sys.path.insert(0, sys.argv[sys.argv.index("--code") + 1])
sys.path.insert(1, str(HERE))
sys.path.insert(2, str(HERE.parent))
warnings.filterwarnings("ignore")
import chip_planner as cp  # noqa: E402
import season_replay as sr  # noqa: E402
import transfer_maths as tm  # noqa: E402


def week_pool(D: dict, k: int, start: pd.Series) -> pd.DataFrame:
    """Every player with a price and club in GW k: projected points (pred_app), price, club, position,
    the chance of 60+ minutes."""
    pk = D["pred"][D["pred"]["round"] == k].set_index("player_id")["pred_app"]
    P = pd.DataFrame({"player_id": D["price"].index, "price": D["price"][k].values, "team_name": D["team"][k].values})
    P["position"] = P["player_id"].map(D["pos"])
    P = P.dropna(subset=["position", "team_name", "price"]).reset_index(drop=True)
    P["player_name"] = P["player_id"].astype(str)
    P["expected_pts"] = P["player_id"].map(pk).fillna(0.0)
    P["p_plays_full"] = [float(start.get((p, k), 0.0)) for p in P["player_id"]]
    return P


def pick(P: pd.DataFrame, k: int) -> dict:
    """chip_planner.free_hit_pick (whichever chip_planner was imported) for GW k with £100.0M."""
    p = cp.free_hit_pick(P, k, k, BUDGET)
    return {"xi": p.xi, "bench": p.bench, "captain": p.captain["player_id"], "vice": p.vice["player_id"],
            "proj": p.total, "cost": p.cost, "hit_limit": bool(getattr(p, "hit_time_limit", False))}


def actual_score(xi: pd.DataFrame, bench: pd.DataFrame, cap, vice, pts: pd.Series, mins: pd.Series) -> tuple[float, int, bool]:
    """(points scored, autosubs made, whether the captain played): the XI, FPL's autosubs, the captain
    once more or the vice-captain if the captain played 0 minutes."""
    ids, b_ids = xi["player_id"].tolist(), bench["player_id"].tolist()
    absent = [float(mins.get(i, 0)) <= 0 for i in ids]
    plays = [float(mins.get(j, 0)) > 0 for j in b_ids]
    on = tm.autosubs(xi["position"].tolist(), absent, bench["position"].tolist(), plays)
    total = sum(float(pts.get(i, 0)) for i, a in zip(ids, absent) if not a)
    total += sum(float(pts.get(j, 0)) for j, o in zip(b_ids, on) if o)
    cap_played = float(mins.get(cap, 0)) > 0
    if cap_played:
        total += float(pts.get(cap, 0))
    elif float(mins.get(vice, 0)) > 0:
        total += float(pts.get(vice, 0))
    return total, int(sum(on)), cap_played


def run(label: str, season: str, out_csv: str) -> pd.DataFrame:
    D = sr.season_data(season, v2_path=OUT / f"cand_movers_v2_{season}.csv")
    v2 = pd.read_csv(OUT / f"cand_movers_v2_{season}.csv", usecols=["player_id", "round", "p_60"])
    start = v2.groupby(["player_id", "round"])["p_60"].max()
    first, end = sr.STARTS[season][0][0], sr.STARTS[season][1]
    rows = []
    for k in range(first, end + 1):
        if k not in D["price"].columns:
            continue
        P = week_pool(D, k, start)
        t = time.time()
        r = pick(P, k)
        secs = time.time() - t
        act, n_auto, cap_played = actual_score(r["xi"], r["bench"], r["captain"], r["vice"], D["pts"][k], D["mins"][k])
        rows.append({"season": season, "gw": k, "method": label, "actual": act, "projected": round(r["proj"], 3),
                     "cost": round(r["cost"], 1), "captain": r["captain"], "vice": r["vice"],
                     "captain_played": cap_played, "autosubs": n_auto, "hit_time_limit": r["hit_limit"],
                     "xi": " ".join(map(str, r["xi"]["player_id"])), "bench": " ".join(map(str, r["bench"]["player_id"])),
                     "seconds": round(secs, 2)})
        print(f"  [{season} {label}] GW{k}: {act:.0f} pts (projected {r['proj']:.1f}), {secs:.1f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df


def compare(a_csv: str, b_csv: str) -> pd.DataFrame:
    """B - A per GW, paired: mean, 95% interval (t), per season and both."""
    from scipy import stats
    a, b = pd.read_csv(a_csv), pd.read_csv(b_csv)
    m = a.merge(b, on=["season", "gw"], suffixes=("_a", "_b"))
    m["diff"] = m["actual_b"] - m["actual_a"]
    m["proj_diff"] = m["projected_b"] - m["projected_a"]
    out = []
    for scope, g in [*m.groupby("season"), ("both", m)]:
        n, mean, sd = len(g), g["diff"].mean(), g["diff"].std(ddof=1)
        half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 and sd > 0 else 0.0
        out.append({"scope": scope, "gws": n, "a_per_gw": round(g["actual_a"].mean(), 2),
                    "b_per_gw": round(g["actual_b"].mean(), 2), "diff_per_gw": round(mean, 2),
                    "lo": round(mean - half, 2), "hi": round(mean + half, 2),
                    "b_better_gws": int((g["diff"] > 0).sum()), "a_better_gws": int((g["diff"] < 0).sum()),
                    "proj_diff_per_gw": round(g["proj_diff"].mean(), 2)})
    res = pd.DataFrame(out)
    print(res.to_string(index=False))
    print(f"time-limit hits: A {int(a['hit_time_limit'].sum())}, B {int(b['hit_time_limit'].sum())}; "
          f"max |diff| {m['diff'].abs().max():.2f}")
    return res


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        run(sys.argv[1], sys.argv[2], sys.argv[3])
