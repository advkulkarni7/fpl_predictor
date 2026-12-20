"""Is the chip planner's Free Hit halving (_FH_SHRINK = 0.5) still needed?

Picking the top projected XI from ~700 players favours the most over-projected ones, so the predicted
Free Hit gain overstates the real one. For each XI-GW of the season replay (app strategy, every
start, no chips; both seasons): the Free Hit XI is the XI of chip_planner.free_hit_pick (since the
fh-squad branch the full 15 within the squad's value + bank; the recorded ratio 1.03 used the old
XI-only pick, which kept £17M back for a bench), 3 per club; the own XI is the squad's best XI;
captains (top predicted) count twice on both sides. Ratio = actual gain / predicted gain, summed over
XI-GWs: the shrink the planner should use.

  .venv\\Scripts\\python analysis\\exp_fh_shrink.py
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
import chip_planner as cp  # noqa: E402
import season_replay as sr  # noqa: E402
import transfer_maths as tm  # noqa: E402

OUT = HERE / "out"
SEASONS = ["2025-26", "2026-27"]


def xi_value(xi, pts, act):
    cap = xi.loc[xi[pts].idxmax()]
    return float(xi[pts].sum() + cap[pts]), float(xi[act].sum() + cap[act])


def main():
    rows = []
    for s in SEASONS:
        D = sr.season_data(s, v2_path=OUT / f"cand_movers_v2_{s}.csv")
        pred = D["pred"].set_index(["player_id", "round"])["pred_app"]
        starts, end = sr.STARTS[s]
        seen = set()
        for st in starts:
            log = sr.replay(D, "app", st, end, chips_used=sr.NO_CHIPS)
            for _, r in log.iterrows():
                k = r.gw
                if (k, r.squad) in seen:
                    continue
                seen.add((k, r.squad))
                P = pd.DataFrame({"player_id": D["price"].index, "price": D["price"][k].values,
                                  "team_name": D["team"][k].values})
                P["position"] = P["player_id"].map(D["pos"])
                P = P.dropna(subset=["position", "team_name"])
                P["pred"] = [float(pred.get((p, k), 0.0)) for p in P.player_id]
                P["act"] = [float(D["pts"][k].get(p, 0.0)) for p in P.player_id]
                squad = P[P.player_id.isin(r.squad)].rename(columns={"pred": "expected_pts"})
                own_xi, _ = tm.lineup(squad, "expected_pts")
                own_pred, own_act = xi_value(own_xi, "expected_pts", "act")
                budget = float(squad.price.sum()) + float(r.bank)
                fh = cp.free_hit_pick(P.rename(columns={"pred": "expected_pts"}), k, k, budget).xi
                if len(fh) < 11:
                    continue
                fh_pred, fh_act = xi_value(fh, "_p", "act")
                rows.append({"season": s, "gw": k, "pred_gain": fh_pred - own_pred, "actual_gain": fh_act - own_act})
        print(f"  [{s}] {sum(1 for x in rows if x['season'] == s)} XI-GWs", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "exp_fh_shrink.csv", index=False)
    out = []
    for scope, g in [("2025-26", R[R.season == "2025-26"]), ("2026-27", R[R.season == "2026-27"]), ("both", R)]:
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(g), (2000, len(g)))
        ratios = g.actual_gain.values[idx].sum(1) / g.pred_gain.values[idx].sum(1)
        out.append({"scope": scope, "xi_gws": len(g), "mean_pred_gain": round(g.pred_gain.mean(), 2),
                    "mean_actual_gain": round(g.actual_gain.mean(), 2),
                    "ratio": round(g.actual_gain.sum() / g.pred_gain.sum(), 3),
                    "ratio_ci": f"{np.percentile(ratios, 2.5):.2f} to {np.percentile(ratios, 97.5):.2f}"})
    S = pd.DataFrame(out)
    S.to_csv(OUT / "exp_fh_shrink_summary.csv", index=False)
    print(S.to_string(index=False))


if __name__ == "__main__":
    main()
