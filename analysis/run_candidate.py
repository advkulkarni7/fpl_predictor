"""Run a Phase 2 candidate end to end: v2 walk-forward on both seasons with the change applied,
then the two-season ranking test and the replay guardrail against the baseline.

  .venv\\Scripts\\python analysis\\run_candidate.py minutes
"""
import json
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
warnings.filterwarnings("ignore")
import fpl_model_v2 as mv  # noqa: E402
import backtest as bt  # noqa: E402
import evaluate_change as ev  # noqa: E402

OUT = HERE / "out"


def apply(name):
    """Switch the candidate change on (module-level settings)."""
    if name == "minutes":
        mv.MINUTES_FEATURES = mv.MIN_FEATURES + mv.MIN_FEATURES_EXTRA
        mv.MINUTES_KIND = "logit"
    elif name == "minutes_lean":   # only the features that helped in the ablation
        mv.MINUTES_FEATURES = mv.MIN_FEATURES + ["zero_streak", "returning", "mins_last1", "sub_frac6"]
        mv.MINUTES_KIND = "logit"
    else:
        raise SystemExit(f"unknown candidate {name}")


def main(name, reuse=False):
    apply(name)
    paths = {}
    for season in ["2025-26", "2026-27"]:
        if reuse and (OUT / f"cand_{name}_v2_{season}.csv").exists():
            paths[season] = OUT / f"cand_{name}_v2_{season}.csv"
            continue
        t = time.time()
        P, T = bt.run_v2(season, name, odds_weight=0.75)
        paths[season] = OUT / f"cand_{name}_v2_{season}.csv"
        P.to_csv(paths[season], index=False)
        T.to_csv(OUT / f"cand_{name}_team_{season}.csv", index=False)
        print(f"[{season}] v2 with {name}: {time.time() - t:.0f}s", flush=True)
    rank, aff = ev.ranking_test(paths)
    rank.to_csv(OUT / f"cand_{name}_ranking.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n== Two-season ranking test (production mix, active players) ==")
    print(rank.to_string(index=False))
    rep, cells = ev.replay_test(paths, aff)
    rep.to_csv(OUT / f"cand_{name}_replay.csv", index=False)
    cells.to_csv(OUT / f"cand_{name}_replay_cells.csv", index=False)
    print("\n== Replay guardrail (app, paired vs baseline, points/GW) ==")
    print(rep.to_string(index=False))
    (OUT / f"cand_{name}_v2_affine.json").write_text(json.dumps(aff, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], reuse="--reuse" in sys.argv)
