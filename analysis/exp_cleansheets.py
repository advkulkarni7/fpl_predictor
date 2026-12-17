"""Phase 2 item 3: team-level screen of clean-sheet fixes (fast: team model only).

For each GW k (walk-forward, 75% market-odds blend as in production), each config gives every
team's expected goals against and a clean-sheet chance. Scores per season:
  cs_brier   Brier of the clean-sheet chance (lower is better)
  rate_brier Brier of the league-average clean-sheet rate from earlier GWs (the no-skill bar)
  cs_skill   1 - cs_brier / rate_brier (above 0 = better than the league rate)
  goal_dev   Poisson deviance of expected vs actual goals (lower is better)
  low_band   predicted vs observed clean-sheet rate for teams given < 20%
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
import backtest as bt  # noqa: E402

CONFIGS = {
    "current": {},
    "memory 180d": {"HALF_LIFE_DAYS": 180},
    "def shrink 4": {"DEF_SHRINK": 4.0},
    "def shrink 10": {"DEF_SHRINK": 10.0},
    "negbin r=10": {"CS_DISPERSION": 10.0},
    "negbin r=5": {"CS_DISPERSION": 5.0},
    "shrink 4 + negbin 10": {"DEF_SHRINK": 4.0, "CS_DISPERSION": 10.0},
    "memory 180 + shrink 4": {"HALF_LIFE_DAYS": 180, "DEF_SHRINK": 4.0},
}
DEFAULTS = {k: getattr(mv, k) for k in ["HALF_LIFE_DAYS", "DEF_SHRINK", "CS_DISPERSION"]}


def team_rows(season):
    d = bt.data_for(season)
    prior = mv.last_season_prior(d)
    rows = []
    for k in bt.SEASONS[season]["k"]:
        if k not in d.deadlines:
            continue
        model = mv.fit_team_model(d, d.deadlines[k], prior)
        fx = d.fixtures[(d.fixtures.event == k) & (d.fixtures.finished == True)]
        lam = mv.fixture_lambdas(model, fx)
        mk = d.odds.reindex(lam["id"]).values
        for j, col in enumerate(["lam_h", "lam_a"]):
            v, m = lam[col].values.copy(), mk[:, j]
            ok = ~np.isnan(m)
            v[ok] = np.exp(0.25 * np.log(v[ok]) + 0.75 * np.log(m[ok]))
            lam[col] = v
        prev = d.tm[d.tm.event < k]
        rate = float((prev.conceded == 0).mean()) if len(prev) else 0.3
        f = fx.set_index("id")
        for _, r in lam.iterrows():
            g = f.loc[r.id]
            rows.append({"k": k, "lam_against": r.lam_a, "lam_for": r.lam_h, "conceded": g.team_a_score,
                         "scored": g.team_h_score, "rate": rate})
            rows.append({"k": k, "lam_against": r.lam_h, "lam_for": r.lam_a, "conceded": g.team_h_score,
                         "scored": g.team_a_score, "rate": rate})
    return pd.DataFrame(rows)


def score(T):
    cs = mv.cs_prob(T.lam_against.values)
    y = (T.conceded.values == 0).astype(float)
    b = float(np.mean((cs - y) ** 2))
    rb = float(np.mean((T.rate.values - y) ** 2))
    lam = np.clip(T.lam_for.values, 1e-6, None)
    low = cs < 0.2
    return {"cs_brier": round(b, 4), "rate_brier": round(rb, 4), "cs_skill": round(1 - b / rb, 4),
            "goal_dev": round(float(np.mean(lam - T.scored.values * np.log(lam))), 4),
            "low_band": f"{cs[low].mean():.2f} pred vs {y[low].mean():.2f} obs (n={int(low.sum())})"}


def main():
    out = []
    for name, cfg in CONFIGS.items():
        for k, v in DEFAULTS.items():
            setattr(mv, k, v)
        for k, v in cfg.items():
            setattr(mv, k, v)
        for season in ["2025-26", "2026-27"]:
            T = team_rows(season)
            out.append({"config": name, "season": season, **score(T)})
        print(f"  {name} done", flush=True)
    for k, v in DEFAULTS.items():
        setattr(mv, k, v)
    R = pd.DataFrame(out)
    R.to_csv(HERE / "out" / "exp_cleansheets.csv", index=False)
    pd.set_option("display.width", 220)
    print(R.to_string(index=False))


if __name__ == "__main__":
    main()
