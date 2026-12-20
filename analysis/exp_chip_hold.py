"""What is a second-half chip worth if you hold it? (chip_planner hold values)

The chip planner sees 8 projected GWs. A chip that doesn't expire inside them can be held, and holding
is worth what the chip will typically gain when played at a good week later in the half. Estimated
from 2025/26's second half (GW20-38): for every XI-GW of the season replay (app strategy, every
start, no chips) the predicted gain of each chip on that squad:

  Bench Boost     predicted points of the 4 bench players (best XI by prediction)
  Triple Captain  predicted points of the top XI player (the extra captain multiple)
  Free Hit        chip_planner.free_hit_pick's XI with its captain counted twice, minus the squad's
                  own best XI with captain (HOLD_VALUE was made with the old XI-only pick, within
                  the squad's value + bank less a £17M bench reserve; since fh-squad the pick is the
                  full 15 within the whole value + bank)

Hold value with n unseen weeks left (optimal stopping on those gains, each week a draw from the
empirical distribution): V_0 = 0, V_n = E[max(X, V_{n-1})]. Play a chip in a visible week only if
that week's gain beats V_n; V_n falls as the half runs out.

  .venv\\Scripts\\python analysis\\exp_chip_hold.py
Writes analysis/out/exp_chip_hold.csv (gains per XI-GW) and exp_chip_hold.json (V_n per chip).
"""
import json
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
SEASON = "2025-26"
FIRST_GW, LAST_GW = 20, 38
MAX_N = LAST_GW - FIRST_GW + 1


def hold_values(x: np.ndarray, n_max: int = MAX_N) -> list[float]:
    """V_0 = 0, V_n = E[max(X, V_{n-1})] over the empirical draws x."""
    v = [0.0]
    for _ in range(n_max):
        v.append(float(np.maximum(x, v[-1]).mean()))
    return v


def main():
    D = sr.season_data(SEASON, v2_path=OUT / f"cand_movers_v2_{SEASON}.csv")
    pred = D["pred"].set_index(["player_id", "round"])["pred_app"]
    starts, end = sr.STARTS[SEASON]
    rows, seen = [], set()
    for st in starts:
        log = sr.replay(D, "app", st, end, chips_used=sr.NO_CHIPS)
        for _, r in log.iterrows():
            k = int(r.gw)
            if k < FIRST_GW or (k, r.squad) in seen:
                continue
            seen.add((k, r.squad))
            P = pd.DataFrame({"player_id": D["price"].index, "price": D["price"][k].values,
                              "team_name": D["team"][k].values})
            P["position"] = P["player_id"].map(D["pos"])
            P = P.dropna(subset=["position", "team_name"])
            P["expected_pts"] = [float(pred.get((p, k), 0.0)) for p in P.player_id]
            squad = P[P.player_id.isin(r.squad)]
            xi, _ = tm.lineup(squad, "expected_pts")
            bench = squad[~squad.player_id.isin(xi.player_id)]
            cap = float(xi["expected_pts"].max())
            own = float(xi["expected_pts"].sum()) + cap
            budget = float(squad.price.sum()) + float(r.bank)
            fh = cp.free_hit_pick(P, k, k, budget)     # the full 15 since fh-squad (HOLD_VALUE used the XI-only pick)
            fh_gain = (fh.points - own) if len(fh.xi) == 11 else np.nan
            rows.append({"gw": k, "start": st, "Bench Boost": float(bench["expected_pts"].sum()),
                         "Triple Captain": cap, "Free Hit": max(0.0, fh_gain)})
        print(f"  start GW{st}: {len(rows)} XI-GWs so far", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "exp_chip_hold.csv", index=False)

    out = {"season": SEASON, "gws": [FIRST_GW, LAST_GW], "xi_gws": int(len(R)), "chips": {}}
    for chip in ["Bench Boost", "Triple Captain", "Free Hit"]:
        x = R[chip].dropna().values
        v = hold_values(x)
        out["chips"][chip] = {"mean": round(float(x.mean()), 2),
                              "p50": round(float(np.percentile(x, 50)), 2),
                              "p90": round(float(np.percentile(x, 90)), 2),
                              "max": round(float(x.max()), 2),
                              "hold_value": [round(t, 2) for t in v]}
        print(f"{chip:15s} mean {x.mean():.2f}  p50 {np.percentile(x, 50):.2f}  p90 {np.percentile(x, 90):.2f}"
              f"  V_n (n=1,2,4,8,12,18): {[round(v[n], 1) for n in (1, 2, 4, 8, 12, 18)]}")
    (OUT / "exp_chip_hold.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
