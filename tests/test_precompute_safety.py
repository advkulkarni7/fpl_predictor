"""Precompute data safety (audit item 8): a failed player fetch keeps his cached rows, many failures
stop the run, and a failed model v2 run doesn't overwrite recent v2 data."""
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

import fpl_phase1_model as p1
import precompute
from test_history_cache import boot, history

FX = pd.DataFrame({"id": [1, 2, 3], "event": [1, 2, 3], "finished": [True, True, True],
                   "kickoff_time": ["2026-09-01T15:00:00Z", "2026-09-02T15:00:00Z", "2026-09-03T15:00:00Z"],
                   "team_h": [1, 1, 1], "team_a": [3, 3, 2]})


def _api(monkeypatch, rounds, down=()):
    """Fake element-summary: None (a failed request) for the players in `down`."""
    monkeypatch.setattr(p1, "fetch_player_history",
                        lambda pid, retries=1: None if pid in down else history(pid, rounds[pid]))
    monkeypatch.setattr(p1.time, "sleep", lambda s: None)


def test_a_failed_fetch_keeps_the_players_cached_rows(monkeypatch):
    rounds = {1: [1, 2], 2: [1, 2], 3: [1, 2], 4: [1, 2]}
    _api(monkeypatch, rounds)
    cached = p1._fetch_fresh_history(boot())
    # GW3: club A (players 1, 2) and B (3) played; player 2's request fails
    rounds.update({1: [1, 2, 3], 2: [1, 2, 3], 3: [1, 2, 3]})
    _api(monkeypatch, rounds, down={2})
    full, _ = p1.update_history_incremental(cached, boot(), FX)
    assert sorted(full["player_id"].unique()) == [1, 2, 3, 4], "nobody drops out of the data"
    assert full[full.player_id == 2]["round"].tolist() == [1, 2]       # his cached rows
    assert full[full.player_id == 1]["round"].tolist() == [1, 2, 3]    # the others updated


def test_failed_fetch_is_none_not_an_empty_history(monkeypatch):
    def boom(*a, **k):
        raise TimeoutError("FPL slow")
    monkeypatch.setattr(p1, "_request_json", boom)
    monkeypatch.setattr(p1.time, "sleep", lambda s: None)
    assert p1.fetch_player_history(1, retries=1) is None


def test_many_failed_fetches_stop_the_run(monkeypatch):
    b = boot()
    b["elements"] = [dict(b["elements"][0], id=i) for i in range(1, 41)]
    _api(monkeypatch, {i: [1, 2] for i in range(1, 41)}, down=set(range(1, 13)))   # 12 of 40 fail
    with pytest.raises(p1.HistoryFetchError):
        p1._fetch_fresh_history(b)


NOW = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)


def meta(hours_old, v2="ok"):
    return {"generated_at": (NOW - timedelta(hours=hours_old)).isoformat(), "model_v2": {"status": v2}}


def test_failed_v2_keeps_recent_v2_data():
    keep, why = precompute.keep_previous_data("failed: boom", meta(6), NOW)
    assert keep and "v2" in why


def test_failed_v2_writes_when_the_old_data_is_old_or_already_backup():
    assert not precompute.keep_previous_data("failed: boom", meta(30), NOW)[0]
    assert not precompute.keep_previous_data("failed: boom", meta(2, v2="failed: x"), NOW)[0]
    assert not precompute.keep_previous_data("failed: boom", None, NOW)[0]
    assert not precompute.keep_previous_data("ok", meta(2), NOW)[0]
