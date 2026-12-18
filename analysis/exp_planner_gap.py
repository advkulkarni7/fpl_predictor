"""Roll vs use precision: does the solver's stopping gap change the planner's call?

Records the planner's inputs along two season replays (2025-26 and 2026-27, from GW4, the planner
playing the transfers: exp_planner_replay.planner_rule), takes 20 of them evenly spread, and solves
each one's use and roll plans three ways: stopping within 0.5% (the overnight setting), within 0.2
points (planner.GAP_ABS) and fully optimal. Reports how often the call differs from the optimal one,
the use - roll margin and the seconds per case (both plans, one after the other).

Then (stages) the same cases through planner.roll_or_use as the app runs it, with planner.HIT_MARGIN:
fast first (FAST_GAP), solved again to GAP_ABS only when the bounds can't settle the call, against
precise-only and fully optimal solves: the call, the seconds and how often the re-solve was needed.

  .venv\\Scripts\\python analysis\\exp_planner_gap.py [record] [stages]
Writes analysis/cache/planner_gap_cases.pkl (record), analysis/out/exp_planner_gap.csv and
analysis/out/exp_planner_stages.csv (stages).
"""
import pickle
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
warnings.filterwarnings("ignore")
import pulp  # noqa: E402

import exp_planner_replay as epr  # noqa: E402
import planner  # noqa: E402
import season_replay as sr  # noqa: E402

CASES = HERE / "cache" / "planner_gap_cases.pkl"
SETTINGS = [("rel 0.5%", 0.005, 1e-6), ("abs 0.2", 0.0, 0.2), ("optimal", 0.0, 1e-6)]


def record() -> None:
    cases = []
    orig = planner.roll_or_use

    def rec(*a, **k):
        cases.append((a, k))
        return orig(*a, **k)
    planner.roll_or_use = rec
    for season in epr.SEASONS:
        D = sr.season_data(season, v2_path=epr.OUT / f"cand_movers_v2_{season}.csv")
        H = pd.read_csv(epr.OUT / f"planner_horizon_{season}.csv")
        sr.replay(D, "app", 4, sr.STARTS[season][1], transfer_rule=epr.planner_rule(H, 1.0, sr.STARTS[season][1]))
    planner.roll_or_use = orig
    CASES.parent.mkdir(exist_ok=True)
    pickle.dump(cases, open(CASES, "wb"))


def compare() -> pd.DataFrame:
    cases = pickle.load(open(CASES, "rb"))
    highs = pulp.HiGHS
    rows = []
    for n, j in enumerate(round(i * (len(cases) - 1) / 19) for i in range(20)):
        a, k = cases[j]
        row = {"case": n, "gw": a[5], "free_transfers": a[3], "bank": a[2]}
        for name, rel, ab in SETTINGS:
            pulp.HiGHS = lambda rel=rel, ab=ab, **kw: highs(**{**kw, "gapRel": rel, "gapAbs": ab})
            t = time.perf_counter()
            r = planner.roll_or_use(*a, **{**k, "time_limit": 120})
            row[f"{name} s"] = round(time.perf_counter() - t, 1)
            row[f"{name} call"] = r["call"]
            row[f"{name} use-roll"] = round(r["use"].objective - r["roll"].objective, 2)
        rows.append(row)
    pulp.HiGHS = highs
    df = pd.DataFrame(rows)
    df.to_csv(epr.OUT / "exp_planner_gap.csv", index=False)
    return df


def stages() -> pd.DataFrame:
    """Fast first vs precise only vs optimal, through roll_or_use with planner.HIT_MARGIN."""
    cases = pickle.load(open(CASES, "rb"))
    fast_gap, gap_abs = planner.FAST_GAP, planner.GAP_ABS
    rows = []
    for n, j in enumerate(round(i * (len(cases) - 1) / 19) for i in range(20)):
        a, k = cases[j]
        row = {"case": n, "gw": a[5], "free_transfers": a[3]}
        for name, fg, ga in [("fast first", fast_gap, gap_abs), ("precise", 0.0, gap_abs), ("optimal", 0.0, 1e-6)]:
            planner.FAST_GAP, planner.GAP_ABS = fg, ga
            t = time.perf_counter()
            r = planner.roll_or_use(*a, **{**k, "time_limit": 120})
            row[f"{name} s"] = round(time.perf_counter() - t, 1)
            row[f"{name} call"] = r["call"] + (" (hit)" if r["call"] == "use" and r["use"].first.hit else "")
            row[f"{name} close"] = r["close"]
            if name == "fast first":
                row["resolved"] = "+".join(r["resolved"])
        rows.append(row)
    planner.FAST_GAP, planner.GAP_ABS = fast_gap, gap_abs
    df = pd.DataFrame(rows)
    df.to_csv(epr.OUT / "exp_planner_stages.csv", index=False)
    return df


if __name__ == "__main__":
    if "record" in sys.argv[1:] or not CASES.exists():
        record()
    if "stages" in sys.argv[1:]:
        d = stages()
        for name in ("fast first", "precise"):
            print(f"{name}: call differs from optimal in {int((d[f'{name} call'] != d['optimal call']).sum())}/20; "
                  f"{d[f'{name} s'].mean():.1f} s a case (max {d[f'{name} s'].max():.1f})")
        print(f"optimal: {d['optimal s'].mean():.1f} s a case; re-solved in {int((d['resolved'] != '').sum())}/20 "
              f"({', '.join(d.loc[d['resolved'] != '', 'resolved'])})")
        sys.exit(0)
    df = compare()
    for name, _, _ in SETTINGS[:2]:
        err = (df[f"{name} use-roll"] - df["optimal use-roll"]).abs()
        print(f"{name}: call differs from optimal in {int((df[f'{name} call'] != df['optimal call']).sum())}/20; "
              f"margin off by up to {err.max():.2f} pts; {df[f'{name} s'].mean():.1f} s a case (max {df[f'{name} s'].max():.1f})")
    print(f"optimal: {df['optimal s'].mean():.1f} s a case (max {df['optimal s'].max():.1f})")
