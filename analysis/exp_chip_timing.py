"""Chip timing in the season replay: the app's chip logic vs the replay's fixed chip rules.

Both strategies make their transfers with the planner (planner.roll_or_use, HIT_MARGIN, on honest
projections as of each GW: analysis/out/planner_horizon_{season}.csv). They differ only in chips:
  fixed   the replay's fixed thresholds (Wildcard / Free Hit on the one-week squad gain, Bench Boost /
          Triple Captain on predicted bench / captain points, each forced near the half's end)
  app     what the app does: chip_planner.plan_chips schedules the Free Hit, Bench Boost and Triple
          Captain on the same projections, planner.plan_team plays or holds each in its week (the
          Wildcard next GW or in its one later week) along with the transfers; the replay plays the
          chip the called plan plays next GW
  free    offline only: the planner may play every chip in any week of its horizon (no schedule),
          with a longer time limit; reported with its solve time, not wired into the app
Chips on only (the no-chips variant has nothing to time). The replay's last GW is the chips'
deadline for every strategy (2026/27 stops at GW15, before the half ends at GW19: otherwise a
strategy that keeps chips for later loses them uncounted). Per start, the paired difference in
points per GW against fixed, bootstrap 95% interval over the 10 starts.

  .venv\\Scripts\\python analysis\\exp_chip_timing.py fixed|app|free [--season 2026-27]
Writes analysis/out/exp_chip_timing_{strategy}_{season}.csv (one row per start, with the chips played).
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
import chip_planner  # noqa: E402
import exp_planner_replay as epr  # noqa: E402
import planner  # noqa: E402
import season_replay as sr  # noqa: E402

OUT = HERE / "out"
NAMES = {"wildcard": "Wildcard", "freehit": "Free Hit", "bboost": "Bench Boost", "3xc": "Triple Captain"}
REPLAY_NAME = {v: k for k, v in NAMES.items()}
FREE_TIME_LIMIT_S = 60.0    # the free version's solves: chips in any week make each 3-10x slower


def chip_rule(horizon: pd.DataFrame, end_gw: int, free: bool = False):
    """season_replay chip_rule: the app's chips and transfers next GW (free: chips in any week)."""
    frame = epr.planner_frame(horizon, end_gw)

    def rule(k, squad, sell, bank, ft, P, chips_left, half_end):
        df = frame(k, P)
        sq = df[df["player_id"].isin(squad)].copy()
        sq["sell_price"] = sq["player_id"].map(sell)
        pool = df[~df["player_id"].isin(squad)]
        have = {NAMES[c]: int(half_end) for c in chips_left}
        t = time.time()
        if free:
            r = planner.roll_or_use(sq, pool, float(bank), int(ft), have, int(k), time_limit=FREE_TIME_LIMIT_S)
        else:
            info = {"available_chips": list(have), "chip_expiry": have, "chip_target_gw": int(k)}
            schedule = chip_planner.plan_chips(sq, df, info, int(k) - 1, float(bank))
            r = planner.plan_team(sq, pool, float(bank), int(ft), info, schedule, int(k))
        rule.seconds.append(time.time() - t)
        plan = planner.best_plan(r)
        if plan is None:
            rule.no_plan += 1
            return set(squad), None
        w = plan.first
        new = (set(squad) - {o for o, _ in w.moves}) | {i for _, i in w.moves}
        return new, REPLAY_NAME.get(w.chip)
    rule.no_plan, rule.seconds = 0, []
    return rule


def run(strategy: str, seasons=epr.SEASONS) -> pd.DataFrame:
    rows = []
    for season in seasons:
        D = sr.season_data(season, v2_path=OUT / f"cand_movers_v2_{season}.csv")
        H = pd.read_csv(OUT / f"planner_horizon_{season}.csv")
        starts, end = sr.STARTS[season]
        if strategy == "fixed":
            rule = epr.planner_rule(H, planner.FT_END_VALUE, end)
            kw = {"transfer_rule": rule}
        else:
            rule = chip_rule(H, end, free=(strategy == "free"))
            kw = {"chip_rule": rule}
        for s in starts:
            t = time.time()
            df = sr.replay(D, "app", s, end, chip_deadline=end, **kw)
            rows.append({"season": season, "start": s, "strategy": strategy, "gws": len(df),
                         "per_gw": df.points.mean(), "chips": " ".join(f"{c}@{g}" for g, c in zip(df.gw, df.chip) if c)})
            print(f"  [{season}] start GW{s}: {df.points.mean():.2f}/GW, {rows[-1]['chips']} ({time.time() - t:.0f}s)", flush=True)
        secs = getattr(rule, "seconds", None)
        print(f"[{season}] GWs without a plan: {rule.no_plan}"
              + (f"; planner {np.mean(secs):.1f} s a GW (max {max(secs):.1f})" if secs else ""), flush=True)
        out = pd.DataFrame([r for r in rows if r["season"] == season])
        out.to_csv(OUT / f"exp_chip_timing_{strategy}_{season}.csv", index=False)
    return pd.DataFrame(rows)


def summary(strategy: str) -> pd.DataFrame:
    """Paired against the fixed chip rules, per start."""
    A = pd.concat([pd.read_csv(OUT / f"exp_chip_timing_{strategy}_{s}.csv") for s in epr.SEASONS])
    F = pd.concat([pd.read_csv(OUT / f"exp_chip_timing_fixed_{s}.csv") for s in epr.SEASONS])
    M = A.merge(F[["season", "start", "per_gw"]], on=["season", "start"], suffixes=("", "_fixed"))
    d = (M["per_gw"] - M["per_gw_fixed"]).values
    bs = np.random.default_rng(0).choice(d, (5000, len(d))).mean(axis=1)
    return pd.DataFrame([{"strategy": strategy, "starts": len(d), "fixed_per_gw": round(M.per_gw_fixed.mean(), 3),
                          "per_gw": round(M.per_gw.mean(), 3), "diff": round(d.mean(), 3),
                          "ci_lo": round(np.percentile(bs, 2.5), 3), "ci_hi": round(np.percentile(bs, 97.5), 3),
                          "better": f"{int((d > 0).sum())}/{len(d)}"}])


if __name__ == "__main__":
    args = sys.argv[1:]
    strategy = args[0]
    seasons = (args[args.index("--season") + 1],) if "--season" in args else epr.SEASONS
    run(strategy, seasons)
    if strategy != "fixed" and all((OUT / f"exp_chip_timing_{k}_{s}.csv").exists()
                                   for k in (strategy, "fixed") for s in epr.SEASONS):
        print(summary(strategy).to_string(index=False), flush=True)
