"""Finish phase 3, model items: each change alone against the current model, two-season ranking test
(docs/MODEL_CHECK.md: within-position rank correlation of the production mix per GW x position cell, paired,
bootstrap 95% intervals). Kept only if at least as accurate in both seasons.

  run NAME    v2 walk-forward on both seasons with NAME's settings (one process each, so several can run at once)
  rank NAME   ranking test of NAME against "base" (the current model)

NAME: base (the settings as they are; the runs of 24 Dec had all three off, and the three are on since they were kept,
so to repeat those runs set them back first), club_outfield (A5-01: a club-match's outfield start chances scaled to 10),
club_keepers (A5-02: its keepers' to 1), saves6 (A5-03: 6 xG of pseudo-exposure for the save rate),
saves6_last (A5-03 as PLAN proposes: 6 xG and last season's saves at W_LAST), or several joined with "+".
Writes analysis/out/cand_f3{name}_v2_{season}.csv and exp_finish3_{name}_ranking.csv.

  .venv\\Scripts\\python analysis\\exp_finish3_model.py run club_outfield
"""
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
warnings.filterwarnings("ignore")
import backtest as bt  # noqa: E402
import exp_history as eh  # noqa: E402
import fpl_model_v2 as mv  # noqa: E402

OUT = HERE / "out"
SETTINGS = {"base": {}, "club_outfield": {"CLUB_OUTFIELD_STARTERS": 10.0}, "club_keepers": {"CLUB_KEEPERS": 1.0},
            "saves6": {"SAVE_PSEUDO_XG": 6.0}, "saves6_last": {"SAVE_PSEUDO_XG": 6.0, "SAVE_LAST_SEASON": True}}


def path(name: str, season: str) -> Path:
    return OUT / f"cand_f3{name.replace('+', '_')}_v2_{season}.csv"


def apply(name: str, rescale: bool = False) -> None:
    """NAME's settings in fpl_model_v2; rescale: with v2's points rescale refitted on NAME's 2025/26 walk-forward, as
    the ranking test does and production's TO_ACTUAL is (its v2 values are the refit on today's model)."""
    for part in name.split("+"):
        for k, v in SETTINGS[part].items():
            setattr(mv, k, v)
    if rescale and name != "base":
        for ps, a in eh.affine_keep_kink(path(name, "2025-26")).items():
            mv.TO_ACTUAL[ps]["v2"] = a


def run(name: str) -> None:
    apply(name)
    for s in eh.SEASONS:
        t = time.time()
        P, _ = bt.run_v2(s, name, odds_weight=0.75)
        P.to_csv(path(name, s), index=False)
        print(f"[{s}] {name}: {time.time() - t:.0f}s", flush=True)


def rank(name: str) -> None:
    R, _ = eh.ranking({s: path("base", s) for s in eh.SEASONS}, {s: path(name, s) for s in eh.SEASONS})
    pd.set_option("display.width", 200)
    print(name)
    print(R.to_string(index=False))
    R.to_csv(OUT / f"exp_finish3_{name.replace('+', '_')}_ranking.csv", index=False)


if __name__ == "__main__":
    {"run": run, "rank": rank}[sys.argv[1]](sys.argv[2])
