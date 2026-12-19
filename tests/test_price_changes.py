"""precompute's price-change history (data/price_changes.csv): append-only, only values that changed."""
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import precompute

ROOT = Path(__file__).resolve().parents[1]


def element(pid, cost=60, pct="-17.9", likelihoods=(-1, -1, 0), locked=None):
    return {"id": pid, "now_cost": cost, "price_change_percent": pct, "price_change_hourly_rate": 39,
            "price_change_locked_until": locked, "price_change_calibrating": False,
            "price_change_projections": [{"offset": k, "projected_percent": "0.0", "likelihood": lk}
                                         for k, lk in enumerate(likelihoods)]}


def at(hour):
    return datetime(2026, 12, 18, hour, 5, tzinfo=timezone.utc)


def test_first_run_writes_every_player_with_all_values(tmp_path):
    path = tmp_path / "price_changes.csv"
    n = precompute.append_price_changes({"elements": [element(1), element(2, pct="0.2")]}, path, at(9))
    assert n == 2
    df = pd.read_csv(path)
    assert list(df.columns) == ["run", "player_id", "cost", "pct", "l0", "l1", "l2", "locked"]
    assert df.iloc[0].tolist() == [2612180905, 1, 60, -18, -1, -1, 0, 0]
    assert df.iloc[1]["pct"] == 0                                # whole percent


def test_later_runs_append_only_the_values_that_changed(tmp_path):
    path = tmp_path / "price_changes.csv"
    precompute.append_price_changes({"elements": [element(1), element(2)]}, path, at(9))
    # player 1: progress -17.9 -> -24.6 and tonight's likelihood -1 -> -2; player 2 unchanged
    n = precompute.append_price_changes({"elements": [element(1, pct="-24.6", likelihoods=(-2, -1, 0)), element(2)]},
                                        path, at(15))
    assert n == 1
    lines = path.read_text().splitlines()
    assert lines[-1] == "2612181505,1,,-25,-2,,,"
    # nothing new: nothing written
    assert precompute.append_price_changes({"elements": [element(1, pct="-24.6", likelihoods=(-2, -1, 0)),
                                                         element(2)]}, path, at(20)) == 0
    # a price change and a lock; a new player gets a full row
    precompute.append_price_changes({"elements": [element(1, cost=59, pct="0.0", likelihoods=(-2, -1, 0),
                                                          locked="2026-12-19T14:30:05Z"), element(2), element(3)]},
                                    path, at(21))
    df = pd.read_csv(path)
    now = df.groupby("player_id")[precompute.PRICE_FIELDS].ffill().assign(player_id=df["player_id"])
    last = now.groupby("player_id").last()
    assert last.loc[1].tolist() == [59, 0, -2, -1, 0, 1]
    assert last.loc[2].tolist() == [60, -18, -1, -1, 0, 0]
    assert last.loc[3].tolist() == [60, -18, -1, -1, 0, 0]
    assert len(df) == 5


def test_missing_fields_are_not_written_as_changes(tmp_path):
    path = tmp_path / "price_changes.csv"
    precompute.append_price_changes({"elements": [element(1)]}, path, at(9))
    bare = {"id": 1, "now_cost": 60}                             # FPL dropped the new fields
    assert precompute.append_price_changes({"elements": [bare]}, path, at(15)) == 0


def test_the_workflow_commits_the_file():
    wf = (ROOT / ".github" / "workflows" / "precompute.yaml").read_text(encoding="utf-8")
    commit = wf[wf.index("- name: Commit updated artifacts"):]
    adds = next(line for line in commit.splitlines() if line.strip().startswith("for f in data/"))
    assert "data/price_changes.csv" in adds
