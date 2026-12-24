"""Price watch backtest: can tonight's FPL price changes be called from the data we already save?

FPL's bootstrap has no predicted-change field (only cost_change_event / cost_change_start, which
are past changes), so the predictor uses the net transfers since the last daily snapshot relative to
ownership: the flow FPL's (unpublished) algorithm reacts to.

History: every commit of the projections (precompute runs, several a day: data/fpl_predictions.csv, then
data/player_fixture_scores.csv once the first was dropped in Dec 2026) gives a snapshot
of price, selected_pct and the GW's transfers in / out. Prices change once a day at ~01:30 UK time.
For each change night: the last snapshot before it and the first one after it (both within a day).

  flow  = (net transfers this GW at the snapshot before) - (net at the snapshot before the previous
          night), the GW's counts restarting at a deadline; ratio = flow / selected_pct (per 1% owned)
  since = the player's flow summed since his last price change
Two checks: thresholds on ratio fitted on the first 60% of nights (best recall with precision >= 70%)
and scored on the rest; and precision / recall of the strongest k calls by each signal (all nights).

  .venv\\Scripts\\python analysis\\exp_price_watch.py
Writes analysis/out/exp_price_watch.csv (thresholds, precision, recall). Snapshots are cached in
analysis/cache/price_snapshots.csv (gitignored).
"""
import subprocess
import sys
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = HERE / "cache" / "price_snapshots.csv"
OUT = HERE / "out"
COLS = ["player_id", "price", "selected_pct", "transfers_in_event", "transfers_out_event"]
CHANGE_HOUR_UK = 1.5            # FPL's daily price update, ~01:30 Europe/London
TARGET_PRECISION = 0.70         # the brief: show Price watch only at about 70% precision or more
TRAIN_SHARE = 0.6


OLD_CSV, NEW_CSV = "data/fpl_predictions.csv", "data/player_fixture_scores.csv"   # the second only, after the first went


def _commits(path: str) -> list[tuple[str, pd.Timestamp]]:
    """(sha, time in UTC) of each commit that changed path, newest first."""
    log = subprocess.run(["git", "log", "--format=%H %aI", "--", path], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout.split()
    return [(sha, pd.Timestamp(when).tz_convert("UTC")) for sha, when in zip(log[::2], log[1::2])]


def _show(sha: str, path: str) -> str:
    return subprocess.run(["git", "show", f"{sha}:{path}"], cwd=ROOT,
                          capture_output=True, text=True, encoding="utf-8").stdout


def snapshots() -> pd.DataFrame:
    """Every committed snapshot: fpl_predictions.csv while it was written, then player_fixture_scores.csv (the same
    columns and more). COLS + time (UTC), cached."""
    if CACHE.exists():
        return pd.read_csv(CACHE, parse_dates=["time"])
    old = _commits(OLD_CSV)
    last = old[0][1] if old else pd.Timestamp.min.tz_localize("UTC")
    rows = []
    for sha, when in old + [(s, w) for s, w in _commits(NEW_CSV) if w > last]:
        csv = _show(sha, OLD_CSV) or _show(sha, NEW_CSV)   # the commit that removed the old copy has only the new
        try:
            df = pd.read_csv(StringIO(csv))
        except (pd.errors.ParserError, pd.errors.EmptyDataError):
            continue
        if not set(COLS).issubset(df.columns):
            continue
        rows.append(df[COLS].assign(time=when))
    S = pd.concat(rows, ignore_index=True)
    CACHE.parent.mkdir(exist_ok=True)
    S.to_csv(CACHE, index=False)
    return S


def nights(S: pd.DataFrame) -> pd.DataFrame:
    """One row per player and change night: price before / after, the flow and ownership before."""
    times = sorted(S["time"].unique())
    uk = pd.DatetimeIndex(times).tz_convert("Europe/London")
    # the night a snapshot belongs to: the next 01:30 UK after it
    change = (uk - pd.Timedelta(hours=CHANGE_HOUR_UK)).normalize() + pd.Timedelta(days=1, hours=CHANGE_HOUR_UK)
    night_of = pd.Series(change, index=times)
    out = []
    prev_net = None
    for night in sorted(night_of.unique()):
        before = [t for t in times if night_of[t] == night]
        after = [t for t in times if night_of[t] == night + pd.Timedelta(days=1)]
        if not before or not after:
            prev_net = None
            continue
        pre = S[S["time"] == before[-1]].set_index("player_id")
        post = S[S["time"] == after[0]].set_index("player_id")
        net = pre["transfers_in_event"] - pre["transfers_out_event"]
        gross = pre["transfers_in_event"] + pre["transfers_out_event"]
        if prev_net is not None:
            # a deadline restarts the GW's counts: then the whole count is the flow
            restarted = gross < prev_net[1].reindex(gross.index).fillna(0)
            flow = net - prev_net[0].reindex(net.index).fillna(0)
            flow = flow.where(~restarted, net)
            j = pre.index.intersection(post.index)
            out.append(pd.DataFrame({"night": night, "player_id": j, "price": pre.loc[j, "price"],
                                     "own": pre.loc[j, "selected_pct"], "flow": flow.loc[j],
                                     "change": (post.loc[j, "price"] - pre.loc[j, "price"]).round(1)}))
        prev_net = (net, gross)
    N = pd.concat(out, ignore_index=True).sort_values(["player_id", "night"], ignore_index=True)
    N["ratio"] = N["flow"] / N["own"].clip(lower=0.1)
    N["since"] = 0.0
    for _, idx in N.groupby("player_id").groups.items():
        acc = 0.0
        for i in idx:
            acc += N.at[i, "flow"]
            N.at[i, "since"] = acc
            if N.at[i, "change"] != 0:
                acc = 0.0
    return N


def score(N: pd.DataFrame, rise: float, fall: float) -> dict:
    up, down = N["ratio"] >= rise, N["ratio"] <= -fall
    real_up, real_down = N["change"] > 0, N["change"] < 0
    prec = lambda call, real: float((call & real).sum() / call.sum()) if call.sum() else float("nan")
    rec = lambda call, real: float((call & real).sum() / real.sum()) if real.sum() else float("nan")
    return {"rise_precision": prec(up, real_up), "rise_recall": rec(up, real_up), "rises": int(real_up.sum()),
            "rise_calls": int(up.sum()), "fall_precision": prec(down, real_down),
            "fall_recall": rec(down, real_down), "falls": int(real_down.sum()), "fall_calls": int(down.sum())}


def fit(N: pd.DataFrame, side: str) -> float:
    """The lowest threshold (best recall) with precision >= TARGET_PRECISION on N."""
    grid = np.round(np.geomspace(100, 200000, 120), 0)
    for t in grid:
        s = score(N, t, 1e18) if side == "rise" else score(N, 1e18, t)
        if s[f"{side}_precision"] >= TARGET_PRECISION and s[f"{side}_calls"] >= 10:
            return float(t)
    return float("nan")


def top_calls(N: pd.DataFrame, signal: str, ks=(50, 100, 200, 400)) -> pd.DataFrame:
    """Precision and recall of the k strongest rise (and fall) calls by one signal."""
    rows = []
    for side, s, real in [("rise", N[signal], N["change"] > 0), ("fall", -N[signal], N["change"] < 0)]:
        for k in ks:
            top = s.nlargest(k).index
            rows.append({"signal": signal, "side": side, "k": k, "precision": round(float(real.loc[top].mean()), 3),
                         "recall": round(float(real.loc[top].sum() / real.sum()), 3)})
    return pd.DataFrame(rows)


def main() -> pd.DataFrame:
    S = snapshots()
    N = nights(S)
    T = pd.concat([top_calls(N, "ratio"), top_calls(N, "since")], ignore_index=True)
    T.to_csv(OUT / "exp_price_watch_top.csv", index=False)
    print(T.to_string(index=False))
    ns = sorted(N["night"].unique())
    cut = ns[int(len(ns) * TRAIN_SHARE)]
    train, test = N[N["night"] < cut], N[N["night"] >= cut]
    rise, fall = fit(train, "rise"), fit(train, "fall")
    rows = []
    for label, part in [("train", train), ("test", test)]:
        rows.append({"part": label, "nights": part["night"].nunique(), "rise_threshold": rise,
                     "fall_threshold": fall, **score(part, rise, fall)})
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "exp_price_watch.csv", index=False)
    print(f"snapshots {S['time'].nunique()}, nights {len(ns)} (test from {cut:%Y-%m-%d})")
    print(R.round(3).to_string(index=False))
    return R


if __name__ == "__main__":
    sys.exit(main() is None)
