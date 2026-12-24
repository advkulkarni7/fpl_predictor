"""Finish phase 3, planner items: the paired season replay of the app's decision logic (exp_chip_timing's app rule:
chip_planner.plan_chips + planner.plan_team, each week's first moves and chip) with planner settings changed, against
today's settings on the same data, predictions, starts and chip deadlines (the 10 standard starts: 2025/26 GW4-24 to
GW38, 2026/27 GW4-10 to GW15; the replay's last GW is the chips' deadline).

  run SEASON START VARIANT   one start (one process each, so several can run at once)
  summary VARIANT [BASE]     per season and both: average points per GW of each, the paired difference per GW with
                             its 95% bootstrap interval over the starts, the starts better / the same, and the solver
                             time-limit hits and GWs without a plan of both runs (a valid comparison has none)

VARIANT: planner settings joined with "+" (SETTINGS; base: none), optionally "@MODEL": a model of exp_finish3_model.py (its settings and v2 rescale, its
walk-forward predictions, and the planner's projections from exp_planner_horizon.py --f3 MODEL); without it, today's
walk-forward (cand_f3base) and planner_horizon_{season}.
Writes analysis/out/finish3_replay/{variant}_{season}_{start}.csv (git-ignored): per GW points, chip, captain, moves.

  .venv\\Scripts\\python analysis\\exp_finish3_replay.py run 2026-27 4 fh_bench
"""
import logging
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
import exp_chip_timing as ect  # noqa: E402
import exp_finish3_model as e3  # noqa: E402
import planner  # noqa: E402
import season_replay as sr  # noqa: E402

OUT = HERE / "out"
RUNS = OUT / "finish3_replay"
LIFTED_LIMIT_S = 3600.0   # every solve runs to its gap (the app's 20 s safety net lifted, as the 20 Dec decision checks
                          # did): a run is valid only with no solve stopped early, and three at a time share the CPU
# Planner settings to compare. The two tested on 24 Dec (planner.FH_BENCH, a Free Hit week counting its bench, and
# planner.PLACE_ALL_CHIPS, every chip in the placement search) were dropped with their code (commit a0c06b4 has
# both): to retest one, put its setting back in planner.py and here.
SETTINGS = {"base": {}}
SEASONS = ("2025-26", "2026-27")
BOOTSTRAP_DRAWS = 5000


class _LimitCounter(logging.Handler):
    """Counts the planner's 'stopped at the ... s limit' warnings: a valid run has none."""
    def __init__(self):
        super().__init__(logging.WARNING)
        self.hits = 0

    def emit(self, record):
        if "s limit" in record.getMessage():
            self.hits += 1


def out_path(variant: str, season: str, start: int) -> Path:
    return RUNS / f"{variant.replace('+', '_').replace('@', '_at_')}_{season}_{start}.csv"


def run_one(season: str, start: int, variant: str) -> None:
    settings, _, model = variant.partition("@")
    for part in settings.split("+"):
        for k, v in SETTINGS[part].items():
            setattr(planner, k, v)
    counter = _LimitCounter()
    logging.getLogger(planner.__name__).addHandler(counter)
    solve = planner.plan_weeks

    def lifted(*a, **k):
        k.setdefault("time_limit", LIFTED_LIMIT_S)
        return solve(*a, **k)
    planner.plan_weeks = lifted                  # planner's own calls look it up at call time
    if model:
        e3.apply(model, rescale=True)          # its settings and v2 rescale (exp_finish3_model.py)
    D = sr.season_data(season, v2_path=e3.path(model or "base", season))
    H = pd.read_csv(OUT / (f"planner_horizon_f3{model.replace('+', '_')}_{season}.csv" if model
                           else f"planner_horizon_{season}.csv"))
    _, end = sr.STARTS[season]
    rule = ect.chip_rule(H, end)
    t = time.time()
    df = sr.replay(D, "app", int(start), end, chip_deadline=end, chip_rule=rule)
    df = df.assign(season=season, start=int(start), variant=variant, time_limit_hits=counter.hits,
                   no_plan=rule.no_plan, seconds=round(time.time() - t), plan_secs_max=round(max(rule.seconds or [0]), 1))
    RUNS.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path(variant, season, start), index=False)
    print(f"[{variant} {season} GW{start}] {df.points.mean():.2f}/GW, limit hits {counter.hits}, no plan {rule.no_plan}, "
          f"{time.time() - t:.0f}s", flush=True)


def summary(variant: str, base: str = "base") -> pd.DataFrame:
    rows = []
    for season in SEASONS:
        for s in sr.STARTS[season][0]:
            new, cur = out_path(variant, season, s), out_path(base, season, s)
            if not (new.exists() and cur.exists()):
                continue
            a, b = pd.read_csv(new), pd.read_csv(cur)
            rows.append({"season": season, "start": s, "new": a.points.mean(), "current": b.points.mean(),
                         "hits": int(a.time_limit_hits.iloc[0]) + int(b.time_limit_hits.iloc[0]),
                         "no_plan": int(a.no_plan.iloc[0]) + int(b.no_plan.iloc[0])})
    W = pd.DataFrame(rows)
    out = []
    for scope, g in [(s, W[W.season == s]) for s in SEASONS] + [("both seasons", W)]:
        if g.empty:
            continue
        d = (g["new"] - g["current"]).values
        bs = np.random.default_rng(0).choice(d, (BOOTSTRAP_DRAWS, len(d))).mean(axis=1)
        out.append({"variant": variant, "base": base, "scope": scope, "starts": len(d),
                    "base_per_gw": round(g.current.mean(), 2), "new_per_gw": round(g.new.mean(), 2),
                    "diff": round(d.mean(), 2), "ci_lo": round(np.percentile(bs, 2.5), 2),
                    "ci_hi": round(np.percentile(bs, 97.5), 2), "better": f"{int((d > 1e-9).sum())}/{len(d)}",
                    "same": f"{int((np.abs(d) < 1e-9).sum())}/{len(d)}", "time_limit_hits": int(g.hits.sum()),
                    "no_plan": int(g.no_plan.sum())})
    return pd.DataFrame(out)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run":
        run_one(a[1], int(a[2]), a[3])
    else:
        pd.set_option("display.width", 220)
        print(summary(a[1], a[2] if len(a) > 2 else "base").to_string(index=False))
