"""Coverage of the Season Tracker's "likely" range for the starting XI's total (transfer_maths.xi_total_range).

XIs: the season replay's app strategy (every start, no chips) on both seasons, so each GW's XI and
captain are chosen as the app would. For each XI-GW: expected points per player from the production
mix (season_replay pred_app), low / high from v2's simulation (the app's pts_low / pts_high), the
80% range of the total; actual = the XI's actual points with the captain doubled (no autosubs, which
is what the range describes). About 8 in 10 actual totals should land inside.

  .venv\\Scripts\\python analysis\\exp_xi_range.py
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
import season_replay as sr  # noqa: E402
import transfer_maths as tm  # noqa: E402

OUT = HERE / "out"
SEASONS = ["2025-26", "2026-27"]


def main():
    rows = []
    for s in SEASONS:
        v2_path = OUT / f"cand_movers_v2_{s}.csv"
        D = sr.season_data(s, v2_path=v2_path)
        v2 = pd.read_csv(v2_path).groupby(["player_id", "round"])[["lo", "hi"]].sum()
        pred = D["pred"].set_index(["player_id", "round"])["pred_app"]
        starts, end = sr.STARTS[s]
        seen = set()
        for st in starts:
            df = sr.replay(D, "app", st, end, chips_used=sr.NO_CHIPS)
            for _, r in df.iterrows():
                key = (r.gw, r.xi, r.captain)
                if key in seen:
                    continue
                seen.add(key)
                xi = pd.DataFrame({"player_id": list(r.xi)})
                xi["expected_pts"] = [float(pred.get((p, r.gw), 0.0)) for p in xi.player_id]
                xi["pts_low"] = [float(v2["lo"].get((p, r.gw), 0.0)) for p in xi.player_id]
                xi["pts_high"] = [float(v2["hi"].get((p, r.gw), 0.0)) for p in xi.player_id]
                xi["captain"] = xi.player_id == r.captain
                lo, hi = tm.xi_total_range(xi, sims=4000)
                mult = np.where(xi.captain, 2, 1)
                actual = float((np.array([float(D["pts"][r.gw].get(p, 0)) for p in xi.player_id]) * mult).sum())
                rows.append({"season": s, "gw": r.gw, "expected": float((xi.expected_pts * mult).sum()),
                             "lo": lo, "hi": hi, "actual": actual})
        print(f"  [{s}] {sum(1 for x in rows if x['season'] == s)} distinct XI-GWs", flush=True)
    R = pd.DataFrame(rows)
    R["inside"] = (R.actual >= R.lo) & (R.actual <= R.hi)
    R["below"], R["above"] = R.actual < R.lo, R.actual > R.hi
    R.to_csv(OUT / "exp_xi_range.csv", index=False)
    summary = R.groupby("season").agg(xi_gws=("inside", "size"), inside=("inside", "mean"), below=("below", "mean"),
                                      above=("above", "mean"), mean_expected=("expected", "mean"),
                                      mean_actual=("actual", "mean"), mean_width=("hi", "mean"))
    summary["mean_width"] = (R.groupby("season").hi.mean() - R.groupby("season").lo.mean())
    allrow = pd.DataFrame([{"xi_gws": len(R), "inside": R.inside.mean(), "below": R.below.mean(), "above": R.above.mean(),
                            "mean_expected": R.expected.mean(), "mean_actual": R.actual.mean(),
                            "mean_width": (R.hi - R.lo).mean()}], index=["both"])
    S = pd.concat([summary, allrow]).round(3)
    S.to_csv(OUT / "exp_xi_range_summary.csv")
    print(S.to_string())


if __name__ == "__main__":
    main()
