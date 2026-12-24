"""Honest multi-week projections for the planner replay: as of EVERY GW k (data cut at k's deadline,
no later matches), v2's projections for weeks k .. k+H-1, put on production's scale the way
precompute does: week 1 = the production next-GW mix (season_replay's pred_app), later weeks = v2
rescaled (to_actual) x the scale per week ahead (HORIZON_SCALE). Odds are not used (as in
exp_horizon.py); week 1 comes from the replay's own predictions, which used them.

  .venv\\Scripts\\python analysis\\exp_planner_horizon.py
Writes analysis/out/planner_horizon_{season}.csv: player_id, as_of, gw, h (1..H), pts.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
warnings.filterwarnings("ignore")
import backtest as bt  # noqa: E402
import exp_horizon as eh  # noqa: E402
import fpl_model_v2 as mv  # noqa: E402
import season_replay as sr  # noqa: E402

OUT = HERE / "out"
H = 6                                   # weeks per as_of: the planner's horizon
RANGES = {"2025-26": (4, 38), "2026-27": (4, 15)}


def run(season: str, f3: str | None = None) -> pd.DataFrame:
    """f3: a model of analysis/exp_finish3_model.py (its settings and rescale; week 1 from its walk-forward)."""
    d = bt.data_for(season)
    v2_path = OUT / f"cand_movers_v2_{season}.csv"
    if f3:
        import exp_finish3_model as e3
        e3.apply(f3, rescale=True)
        v2_path = e3.path(f3, season)
    D = sr.season_data(season, v2_path=v2_path)
    week1 = D["pred"].set_index(["player_id", "round"])["pred_app"]
    first, last = RANGES[season]
    last_gw = int(d.fixtures["event"].max())
    rows = []
    for k in range(first, last + 1):
        t = time.time()
        c = eh.cut(d, k)
        m = mv.ModelV2(c)
        mm = mv.fit_minutes_models(m.feat, k)
        recent = set(c.pm[(c.pm["round"] >= k - 3) & (c.pm["minutes"] > 0)]["player_id"].unique())
        for h in range(1, H + 1):
            g = k + h - 1
            if g > last_gw:
                break
            if h == 1:
                x = week1[week1.index.get_level_values(1) == g].reset_index()
                x = x.rename(columns={"pred_app": "pts"})[["player_id", "pts"]]
            else:
                r, _ = m.predict_gw(g, live=True, minutes_models=mm, as_of_gw=k, odds_weight=0.0)
                x = r.groupby(["player_id", "pos"])["xpts"].sum().reset_index()
                pts = np.zeros(len(x))
                for ps in sr.POS_LONG:
                    msk = (x["pos"] == ps).values
                    act = x["player_id"].isin(recent).values[msk]
                    pts[msk] = mv.to_actual(x["xpts"].values[msk], ps, "v2", act, np.ones(msk.sum()))
                x["pts"] = pts * mv.HORIZON_SCALE.get(h, 1.0)
                x = x[["player_id", "pts"]]
            x["as_of"], x["gw"], x["h"] = k, g, h
            rows.append(x)
        print(f"  [{season}] as of GW{k}: {time.time() - t:.0f}s", flush=True)
    R = pd.concat(rows, ignore_index=True)
    R.to_csv(OUT / (f"planner_horizon_f3{f3.replace('+', '_')}_{season}.csv" if f3 else f"planner_horizon_{season}.csv"),
             index=False)
    return R


if __name__ == "__main__":
    args = sys.argv[1:]
    f3 = args[args.index("--f3") + 1] if "--f3" in args else None     # python exp_planner_horizon.py 2026-27 --f3 base
    seasons = [a for a in args if a in RANGES] or list(RANGES)
    for s in seasons:
        run(s, f3)
