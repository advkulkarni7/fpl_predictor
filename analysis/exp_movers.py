"""Wrap-up item 6: new arrivals in v2 (fill_new_players: position priors instead of 0).

Ranking test and paired replay vs phase2 after item 6 (exp_history.ranking / replay, kink kept).
A mover adjustment (shares and minutes pulled towards the position for a player's first 3 matches at
a new club) was tested alongside and removed: forwards 2025/26 -0.0017 (-0.0036 to -0.0001), replay
-0.09 (-0.20 to 0.00). Results of both in docs/MODEL_CHECK.md, "Wrap-up".

  .venv\\Scripts\\python analysis\\exp_movers.py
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

OUT = HERE / "out"


def main():
    paths = {}
    for s in eh.SEASONS:
        t = time.time()
        P, _ = bt.run_v2(s, "movers", odds_weight=0.75)
        paths[s] = OUT / f"cand_movers_v2_{s}.csv"
        P.to_csv(paths[s], index=False)
        print(f"[{s}] v2 with new-player fill: {time.time() - t:.0f}s", flush=True)
    R, aff = eh.ranking(eh.BASE_V2, paths)
    P, cells = eh.replay(paths, aff)
    pd.set_option("display.width", 220)
    print(R.to_string(index=False))
    print(P.to_string(index=False))
    R.to_csv(OUT / "exp_movers_ranking.csv", index=False)
    P.to_csv(OUT / "exp_movers_replay.csv", index=False)
    cells.to_csv(OUT / "exp_movers_replay_cells.csv", index=False)


if __name__ == "__main__":
    main()
