"""Market odds -> each team's expected goals per fixture.

Source: football-data.co.uk E0 CSVs (cached in analysis/cache/odds/). Uses the market-average
pre-closing odds (AvgH/AvgD/AvgA and Avg>2.5/Avg<2.5), collected around a day before the match,
so they are (almost always) available before the FPL deadline.

For each match: remove the bookmaker margin by normalising, then find home/away Poisson rates
(lam_h, lam_a) that best reproduce P(home win), P(away win) and P(over 2.5 goals).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

CACHE = Path(__file__).resolve().parent / "cache" / "odds"
FD_TO_FPL = {"Man United": "Man Utd", "Tottenham": "Spurs", "Coventry": "Coventry City",
             "Hull": "Hull City", "Ipswich": "Ipswich Town", "Nott'm Forest": "Nott'm Forest"}
_G = np.arange(11)


def _probs(lh, la):
    ph, pa = poisson.pmf(_G, lh), poisson.pmf(_G, la)
    grid = np.outer(ph, pa)
    home = np.tril(grid, -1).sum()
    away = np.triu(grid, 1).sum()
    tot = _G[:, None] + _G[None, :]
    over = grid[tot >= 3].sum()
    return home, away, over


def implied_lambdas(p_home, p_away, p_over):
    def loss(x):
        h, a, o = _probs(np.exp(x[0]), np.exp(x[1]))
        return (h - p_home) ** 2 + (a - p_away) ** 2 + (o - p_over) ** 2
    res = minimize(loss, x0=np.log([1.4, 1.1]), method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-9})
    return float(np.exp(res.x[0])), float(np.exp(res.x[1]))


def market_lambdas(fd_code: str, fixtures: pd.DataFrame, team_names: dict) -> pd.DataFrame:
    """Per fixture id: lam_h_mkt, lam_a_mkt (NaN where no odds row matched)."""
    d = pd.read_csv(CACHE / f"E0_{fd_code}.csv")
    name_to_id = {v: k for k, v in team_names.items()}
    rows = []
    for _, r in d.iterrows():
        h = name_to_id.get(FD_TO_FPL.get(r.HomeTeam, r.HomeTeam))
        a = name_to_id.get(FD_TO_FPL.get(r.AwayTeam, r.AwayTeam))
        if h is None or a is None or pd.isna(r.get("AvgH")) or pd.isna(r.get("Avg>2.5")):
            continue
        inv = np.array([1 / r.AvgH, 1 / r.AvgD, 1 / r.AvgA])
        ph, _, pa = inv / inv.sum()
        ou = np.array([1 / r["Avg>2.5"], 1 / r["Avg<2.5"]])
        po = ou[0] / ou.sum()
        lh, la = implied_lambdas(ph, pa, po)
        rows.append({"team_h": h, "team_a": a, "lam_h_mkt": lh, "lam_a_mkt": la})
    mk = pd.DataFrame(rows)
    out = fixtures[["id", "team_h", "team_a"]].merge(mk, on=["team_h", "team_a"], how="left")
    return out.set_index("id")[["lam_h_mkt", "lam_a_mkt"]]
