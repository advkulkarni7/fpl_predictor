"""The new odds path (AI news step, item 5): match-result odds only (The Odds API's h2h, one region), for the
next 1-2 GWs, against no odds and the tested blend (match result + over/under, 75%), on the two-season
ranking test.

  next GW (the main test): v2 walk-forward on both seasons (backtest.run_v2) for the three versions, each
    turned into the app's production mix (evaluate_change: the per-position mix, v2's rescale refitted on
    2025/26 for each version), then within-position rank correlation per GW x position cell, active
    players, paired bootstrap 95% intervals.
  2 weeks ahead: exp_horizon's data cut at each start GW k, the live path, GW k+1 made as of GW k (the
    week the API's odds cover beyond the next), raw v2 ranked per start x position cell, the same pairs.
  Odds: football-data's history (market averages, a day before each match) for both odds versions; the
    new path uses the match result alone (fpl_model_v2.no_margin + market_lambdas without over/under).
    Two weeks ahead this uses odds a little fresher than the API would have had a week before.

  .venv\\Scripts\\python analysis\\exp_odds_path.py            (the ranking test)
  .venv\\Scripts\\python analysis\\exp_odds_path.py --replay   (the paired replay: the app's strategy with
                                                             each version's predictions, the same starts)
"""
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
warnings.filterwarnings("ignore")
import fpl_model_v2 as mv  # noqa: E402
import backtest as bt  # noqa: E402
import evaluate_change as ev  # noqa: E402
import exp_horizon as eh  # noqa: E402
import odds as od  # noqa: E402

OUT = HERE / "out"
VERSIONS = ("none", "blend", "new")       # no odds; match result + over/under (tested); match result only
PAIRS = (("new", "none"), ("new", "blend"))
WORKERS = 4                               # at most 4 heavy jobs at once (the brief)


def odds_1x2(fd_code: str, fixtures: pd.DataFrame, team_names: dict) -> pd.DataFrame:
    """Per fixture id: lam_h_mkt, lam_a_mkt from the match result alone, on the same matches as the blend's."""
    d = pd.read_csv(od.CACHE / f"E0_{fd_code}.csv")
    ids = {v: k for k, v in team_names.items()}
    rows = []
    for _, r in d.iterrows():
        h, a = ids.get(od.FD_TO_FPL.get(r.HomeTeam, r.HomeTeam)), ids.get(od.FD_TO_FPL.get(r.AwayTeam, r.AwayTeam))
        p = mv.no_margin([r.get("AvgH"), r.get("AvgD"), r.get("AvgA")])
        if h is None or a is None or p is None or pd.isna(r.get("Avg>2.5")):
            continue
        lh, la = mv.market_lambdas(p[0], p[2], None)
        rows.append({"team_h": h, "team_a": a, "lam_h_mkt": lh, "lam_a_mkt": la})
    out = fixtures[["id", "team_h", "team_a"]].merge(pd.DataFrame(rows), on=["team_h", "team_a"], how="left")
    return out.set_index("id")[["lam_h_mkt", "lam_a_mkt"]]


def _odds_for(season: str, d) -> dict:
    """{version: (odds frame or None, weight)}, built afresh (a worker reuses the season's data across jobs)."""
    fd = bt.SEASONS[season]["fd"]
    return {"none": (None, 0.0), "blend": (od.market_lambdas(fd, d.fixtures, d.team_names), mv.ODDS_WEIGHT),
            "new": (odds_1x2(fd, d.fixtures, d.team_names), mv.ODDS_WEIGHT)}


def next_gw_job(season: str, version: str) -> Path:
    """One season x version of the walk-forward (next GW); the predictions are saved for the ranking test."""
    t = time.time()
    d = bt.data_for(season)
    frame, w = _odds_for(season, d)[version]
    d.odds = frame
    P, _ = bt.run_v2(season, version, odds_weight=w)
    path = OUT / f"exp_odds_path_v2_{version}_{season}.csv"
    P.to_csv(path, index=False)
    print(f"  [{season}] next GW, {version}: {time.time() - t:.0f}s", flush=True)
    return path


def two_weeks_job(season: str) -> pd.DataFrame:
    """GW k+1 as of GW k for every start: raw v2 for each version, with actual points and activity."""
    d = bt.data_for(season)
    versions = _odds_for(season, d)
    act = eh.actual_points(d)
    last_gw = int(d.fixtures["event"].max())
    rows = []
    for k in eh.STARTS[season]:
        g = k + 1
        if g > last_gw:
            continue
        t = time.time()
        c = eh.cut(d, k)
        m = mv.ModelV2(c)
        mm = mv.fit_minutes_models(m.feat, k)
        recent = c.pm[(c.pm["round"] >= k - 3) & (c.pm["minutes"] > 0)]["player_id"].unique()
        x = None
        for version, (frame, w) in versions.items():
            m.data.odds = frame
            r, _ = m.predict_gw(g, live=True, minutes_models=mm, as_of_gw=k, odds_weight=w)
            v = r.groupby(["player_id", "pos"])["xpts"].sum().rename(version)
            x = v.to_frame() if x is None else x.join(v, how="outer")
        x = x.reset_index()
        x["actual"] = [act.get((p, g), 0.0) for p in x.player_id]
        x["active"], x["start"], x["season"] = x.player_id.isin(recent), k, season
        rows.append(x)
        print(f"  [{season}] two weeks ahead, start GW{k}: {time.time() - t:.0f}s", flush=True)
    return pd.concat(rows, ignore_index=True)


def _pairs_table(cells: pd.DataFrame, season: str, by: str, label: str) -> list[dict]:
    out = []
    for pos in sorted(cells[by].unique()) + ["All"]:
        c = cells if pos == "All" else cells[cells[by] == pos]
        row = {"test": label, "season": season, "position": pos, "cells": len(c),
               **{v: round(c[v].mean(), 4) for v in VERSIONS}}
        for a, b in PAIRS:
            m, lo, hi, wins, n = bt.boot_diff(c, a, b)
            row[f"{a}-{b}"] = f"{m:+.4f} ({lo:+.4f} to {hi:+.4f}), {wins}/{n}"
        out.append(row)
    return out


def next_gw_ranking(paths: dict) -> list[dict]:
    """The production mix for each version (v2's rescale refitted on 2025/26 per version), ranked per cell."""
    aff = {v: ev.fit_v2_affine(ev._table("2025-26", paths[(v, "2025-26")])) for v in VERSIONS}
    out = []
    for season in bt.SEASONS:
        t = None
        for v in VERSIONS:
            tv = ev._table(season, paths[(v, season)])
            tv[v] = ev.app_mix(tv, aff[v])
            t = tv if t is None else t.merge(tv[["player_id", "round", v]], on=["player_id", "round"], how="left")
        out += _pairs_table(bt.cell_spearman(t, list(VERSIONS)), season, "position", "next GW (production mix)")
    return out


def two_weeks_ranking(R: pd.DataFrame) -> list[dict]:
    out = []
    for season, g in R[R.active].groupby("season"):
        cells = [{"start": k, "pos": pos, **{v: eh.rho(c[v].values, c.actual.values) for v in VERSIONS}}
                 for (k, pos), c in g.groupby(["start", "pos"])]
        out += _pairs_table(pd.DataFrame(cells), season, "pos", "2 weeks ahead (v2)")
    return out


def replay_job(version: str, season: str, path: Path, aff: dict) -> pd.DataFrame:
    """The app's strategy on season_replay's starts (fresh squad each, with and without chips), with this
    version's predictions and its v2 rescale."""
    import season_replay as sr
    t = time.time()
    for ps in ev.POS_LONG:
        mv.TO_ACTUAL[ps]["v2"] = aff[ps]
    M = sr.multi_start(seasons=(season,), strategies={"app": {}}, data={season: sr.season_data(season, v2_path=path)})
    M["version"] = version
    print(f"  [{season}] replay, {version}: {time.time() - t:.0f}s", flush=True)
    return M


def replay():
    """The paired replay, for when the ranking test has a position worse (the predictions from main())."""
    paths = {(v, s): OUT / f"exp_odds_path_v2_{v}_{s}.csv" for v in VERSIONS for s in bt.SEASONS}
    aff = {v: ev.fit_v2_affine(ev._table("2025-26", paths[(v, "2025-26")])) for v in VERSIONS}
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futs = [pool.submit(replay_job, v, s, paths[(v, s)], aff[v]) for s in bt.SEASONS for v in VERSIONS]
        M = pd.concat([f.result() for f in futs], ignore_index=True)
    M.to_csv(OUT / "exp_odds_path_replay_cells.csv", index=False)
    piv = M.pivot_table(index=["season", "start", "variant"], columns="version", values="per_gw").reset_index()
    rng = np.random.default_rng(0)
    rows = []
    for label, g in [("both seasons", piv)] + [(s, piv[piv.season == s]) for s in bt.SEASONS]:
        row = {"scope": label, "cells": len(g), **{v: round(g[v].mean(), 2) for v in VERSIONS}}
        for a, b in PAIRS:
            d = (g[a] - g[b]).values
            bs = rng.choice(d, (5000, len(d))).mean(axis=1)
            row[f"{a}-{b}"] = (f"{d.mean():+.2f} ({np.percentile(bs, 2.5):+.2f} to {np.percentile(bs, 97.5):+.2f}),"
                               f" {int((d > 0).sum())}/{len(d)}")
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "exp_odds_path_replay.csv", index=False)
    pd.set_option("display.width", 220)
    print(table.to_string(index=False))


def main():
    jobs = [(s, v) for s in bt.SEASONS for v in VERSIONS]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        nxt = {job: pool.submit(next_gw_job, *job) for job in jobs}
        two = [pool.submit(two_weeks_job, s) for s in bt.SEASONS]
        paths = {(v, s): f.result() for (s, v), f in nxt.items()}
        R = pd.concat([f.result() for f in two], ignore_index=True)
    R.to_csv(OUT / "exp_odds_path_two_weeks_rows.csv", index=False)
    table = pd.DataFrame(next_gw_ranking(paths) + two_weeks_ranking(R))
    table.to_csv(OUT / "exp_odds_path.csv", index=False)
    pd.set_option("display.width", 260, "display.max_colwidth", 60)
    print(table.to_string(index=False))


if __name__ == "__main__":
    replay() if "--replay" in sys.argv else main()
