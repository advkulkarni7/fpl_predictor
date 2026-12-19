"""Paired season replay: the multi-week planner's transfer calls vs the current one-week rule.

Both strategies follow season_replay.replay on identical data and predictions (the app's next-GW
mix), with the same chip rules; only next GW's transfers differ:
  base     season_replay's marginal rule (an extra free transfer if it adds >= 1.0 predicted pts,
           a -4 hit if >= 5.0), one week at a time
  planner  planner.roll_or_use on honest projections made as of that GW (no look-ahead:
           analysis/out/planner_horizon_{season}.csv from exp_planner_horizon.py), first week's moves
The planner plans transfers only here (chips {}): the replay's own chip rules play the chips for both.
The planner's horizon stops at the replay's last GW (2026/27 ends at GW15): weeks the replay doesn't
score would otherwise pull its moves towards them.
Per start week and chips variant, the paired difference in points per GW, bootstrap 95% interval.

  .venv\\Scripts\\python analysis\\exp_planner_replay.py [ft_end_value ...] [--season 2026-27] [--margin 4]
Writes analysis/out/exp_planner_replay_{ft_end_value}_{season}.csv (cells) and prints the summary; with
--margin (planner.HIT_MARGIN: a hit next GW must gain that many points over the horizon on the best
plan without one), analysis/out/exp_planner_margin_{margin}_{season}.csv.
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
import planner  # noqa: E402
import season_replay as sr  # noqa: E402

OUT = HERE / "out"
SEASONS = ("2025-26", "2026-27")


def planner_frame(horizon: pd.DataFrame, end_gw: int):
    """frame(gw, P): the replay's players as the app's data for that GW: expected_pts = the replay's own
    prediction, proj_gw{g} = the projections made as of that GW for the later weeks up to end_gw."""
    by_as_of = {k: g.pivot(index="player_id", columns="gw", values="pts") for k, g in horizon.groupby("as_of")}

    def frame(k, P):
        wide = by_as_of.get(k)
        df = P.rename(columns={"pos": "position", "team": "team_name"}).copy()
        df["player_name"] = df["player_id"].astype(str)
        df["expected_pts"] = df["pred"]                       # week 1: the replay's own prediction
        for g in (wide.columns if wide is not None else []):
            if k < g <= end_gw:
                df[f"proj_gw{g}"] = df["player_id"].map(wide[g]).fillna(0.0)
        return df
    return frame


def planner_rule(horizon: pd.DataFrame, ft_end_value: float, end_gw: int, hit_margin: float | None = None):
    """season_replay transfer_rule: the planner's moves for next GW on the projections as of that GW
    (weeks up to end_gw). rule.no_plan counts the GWs the planner gave no plan (then it rolls): a
    run is only valid with none (a solver that ran out of memory returns no plan)."""
    frame = planner_frame(horizon, end_gw)

    def rule(k, squad, sell, bank, ft, P):
        df = frame(k, P)
        sq = df[df["player_id"].isin(squad)].copy()
        sq["sell_price"] = sq["player_id"].map(sell)
        r = planner.roll_or_use(sq, df[~df["player_id"].isin(squad)], float(bank), int(ft), {}, int(k),
                                ft_end_value=ft_end_value, hit_margin=hit_margin)
        plan = planner.best_plan(r)
        if plan is None:
            rule.no_plan += 1
            return set(squad)
        return (set(squad) - {o for o, _ in plan.first.moves}) | {i for _, i in plan.first.moves}
    rule.no_plan = 0
    return rule


def out_name(ft_end_value: float, season: str, hit_margin: float | None = None) -> Path:
    if hit_margin is None:
        return OUT / f"exp_planner_replay_{ft_end_value:g}_{season}.csv"
    return OUT / f"exp_planner_margin_{hit_margin:g}_{season}.csv"


def run(ft_end_value: float, seasons=SEASONS, hit_margin: float | None = None) -> None:
    for season in seasons:
        t = time.time()
        D = sr.season_data(season, v2_path=OUT / f"cand_movers_v2_{season}.csv")
        H = pd.read_csv(OUT / f"planner_horizon_{season}.csv")
        rule = planner_rule(H, ft_end_value, sr.STARTS[season][1], hit_margin)
        M = sr.multi_start(seasons=(season,), data={season: D},
                           strategies={"base": {"predictor": "app"},
                                       "planner": {"predictor": "app", "transfer_rule": rule}})
        M.to_csv(out_name(ft_end_value, season, hit_margin), index=False)
        print(f"[{season}] {time.time() - t:.0f}s; GWs without a plan: {rule.no_plan}", flush=True)


def load(ft_end_value: float, hit_margin: float | None = None) -> pd.DataFrame:
    return pd.concat([pd.read_csv(out_name(ft_end_value, s, hit_margin)) for s in SEASONS], ignore_index=True)


def summary(M: pd.DataFrame) -> pd.DataFrame:
    W = M.pivot_table(index=["season", "start", "variant"], columns="strategy", values="per_gw").reset_index()
    W["diff"] = W["planner"] - W["base"]
    rng = np.random.default_rng(0)
    out = []
    scopes = [("all", W)] + [(f"{s} {v}", g) for (s, v), g in W.groupby(["season", "variant"])] \
        + [(v, g) for v, g in W.groupby("variant")]
    for label, g in scopes:
        d = g["diff"].values
        bs = rng.choice(d, (5000, len(d))).mean(axis=1)
        out.append({"scope": label, "cells": len(d), "base_per_gw": round(g["base"].mean(), 3),
                    "planner_per_gw": round(g["planner"].mean(), 3), "diff": round(d.mean(), 3),
                    "ci_lo": round(np.percentile(bs, 2.5), 3), "ci_hi": round(np.percentile(bs, 97.5), 3),
                    "planner_better": f"{int((d > 0).sum())}/{len(d)}"})
    return pd.DataFrame(out)


if __name__ == "__main__":
    args = sys.argv[1:]
    seasons = (args[args.index("--season") + 1],) if "--season" in args else SEASONS
    margin = float(args.pop(args.index("--margin") + 1)) if "--margin" in args else None
    values = [float(a) for a in args if a.replace(".", "").isdigit()] or [planner.FT_END_VALUE]
    for v in values:
        run(v, seasons, margin)
        if all(out_name(v, s, margin).exists() for s in SEASONS):
            print(f"== ft_end_value {v:g}, hit margin {margin}\n{summary(load(v, margin)).to_string(index=False)}", flush=True)
