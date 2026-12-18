"""Weekly accuracy tracking: snapshots, scoring, flags."""
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

import tracking


@pytest.fixture
def tmp_tracking(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "PROJ_DIR", tmp_path / "projections")
    monkeypatch.setattr(tracking, "TRACKING_CSV", tmp_path / "model_tracking.csv")
    return tmp_path


def boot(deadline="2026-12-19T11:00:00Z", finished=False, checked=False, first="2026-08-21T17:30:00Z"):
    return {"events": [{"id": 1, "deadline_time": first, "finished": True, "data_checked": True},
                       {"id": 16, "deadline_time": deadline, "finished": finished, "data_checked": checked}]}


def pred(n=40, seed=0):
    rng = np.random.default_rng(seed)
    pos = (["Goalkeeper", "Defender", "Midfielder", "Forward"] * (n // 4 + 1))[:n]
    x = rng.uniform(0, 6, n)
    return pd.DataFrame({"player_id": range(1, n + 1), "player_name": [f"P{i}" for i in range(n)], "position": pos,
                         "team_name": "T", "expected_pts": x, "pts_low": 0, "pts_high": 9, "xpts_old": x * 0.9,
                         "xpts_v2": x, "ppg90": x * 1.1, "xpts_source": "mix", "chance_of_playing": 100,
                         "roll3_mins": 90})


def test_snapshot_written_before_deadline_only(tmp_tracking):
    before = datetime(2026, 12, 18, tzinfo=timezone.utc)
    after = datetime(2026, 12, 19, 12, tzinfo=timezone.utc)
    assert tracking.save_snapshot(pred(), boot(), 16, now=before).name == "gw16.csv"
    first = pd.read_csv(tracking.PROJ_DIR / "2026-27" / "gw16.csv")
    assert tracking.save_snapshot(pred(seed=1), boot(), 16, now=after) is None
    # the file written before the deadline is untouched
    assert pd.read_csv(tracking.PROJ_DIR / "2026-27" / "gw16.csv").equals(first)
    assert {"expected_pts", "active", "season", "gw", "generated_at"} <= set(first.columns)


def test_score_gw_metrics_by_position():
    p = pred()
    snap = p.assign(active=True)
    actual = pd.Series(p["expected_pts"].values, index=p["player_id"])   # perfect prediction
    s = tracking.score_gw(snap, actual, 16).set_index("position")
    assert (s["rank_final"] == 1.0).all()
    assert (s["mae_active"] == 0.0).all()
    assert (s["pred_vs_actual"] == 1.0).all()
    assert s.loc["Midfielder", "two_season_avg"] == tracking.TWO_SEASON_AVG["Midfielder"]


def test_flag_after_three_gws_below_average():
    rows = []
    for gw, r in zip([16, 17, 18, 19], [0.6, 0.1, 0.1, 0.1]):
        rows.append({"gw": gw, "position": "Goalkeeper", "rank_final": r, "two_season_avg": 0.339})
    t = tracking.add_flags(pd.DataFrame(rows)).set_index("gw")
    assert not t.loc[18, "flag_below_avg"]          # only 2 below so far
    assert t.loc[19, "flag_below_avg"]              # 17, 18, 19 below
    assert tracking.flagged_positions(t.reset_index()) == ["Goalkeeper"]


def test_score_finished_scores_each_gw_once(tmp_tracking):
    p = pred()
    tracking.save_snapshot(p, boot(), 16, now=datetime(2026, 12, 18, tzinfo=timezone.utc))
    hist = pd.DataFrame({"player_id": p["player_id"], "round": 16, "total_points": np.round(p["expected_pts"])})
    assert tracking.score_finished(hist, boot(finished=True, checked=False)) == []   # bonus not confirmed yet
    assert tracking.score_finished(hist, boot(finished=True, checked=True)) == [16]
    assert tracking.score_finished(hist, boot(finished=True, checked=True)) == []    # already scored
    t = pd.read_csv(tracking.TRACKING_CSV)
    assert sorted(t["position"]) == sorted(tracking.POSITIONS) and (t["gw"] == 16).all()
    assert (t["season"] == "2026-27").all()


def test_new_season_gws_are_tracked_separately(tmp_tracking):
    """GW numbers restart each season: next season's GW16 is not 'already scored'."""
    p = pred()
    hist = pd.DataFrame({"player_id": p["player_id"], "round": 16, "total_points": np.round(p["expected_pts"])})
    tracking.save_snapshot(p, boot(), 16, now=datetime(2026, 12, 18, tzinfo=timezone.utc))
    assert tracking.score_finished(hist, boot(finished=True, checked=True)) == [16]
    nxt = dict(deadline="2027-12-18T11:00:00Z", first="2027-08-20T17:30:00Z")
    tracking.save_snapshot(p, boot(**nxt), 16, now=datetime(2027, 12, 17, tzinfo=timezone.utc))
    assert (tracking.PROJ_DIR / "2027-28" / "gw16.csv").exists()
    assert tracking.score_finished(hist, boot(finished=True, checked=True, **nxt)) == [16]
    t = pd.read_csv(tracking.TRACKING_CSV)
    assert sorted(t["season"].unique()) == ["2026-27", "2027-28"] and len(t) == 8


def test_legacy_snapshots_move_into_the_season_folder(tmp_tracking):
    tracking.PROJ_DIR.mkdir(parents=True)
    pred().assign(gw=16, generated_at="2026-12-17T22:20:00+00:00").to_csv(tracking.PROJ_DIR / "gw16.csv", index=False)
    assert tracking.migrate_legacy_snapshots(boot()) == ["2026-27/gw16.csv"]
    assert (tracking.PROJ_DIR / "2026-27" / "gw16.csv").exists() and not (tracking.PROJ_DIR / "gw16.csv").exists()


def test_gw_plus4_projection_is_saved_and_scored(tmp_tracking):
    p = pred().assign(proj_gw19=lambda d: d["expected_pts"] * 0.8)
    b = {"events": [{"id": 1, "deadline_time": "2026-08-21T17:30:00Z", "finished": True, "data_checked": True}]
         + [{"id": g, "deadline_time": f"2026-12-{10 + g}T11:00:00Z", "finished": False, "data_checked": False}
            for g in (16, 17, 18, 19)]}
    tracking.save_snapshot(p, b, 16, now=datetime(2026, 12, 18, tzinfo=timezone.utc))
    snap = pd.read_csv(tracking.PROJ_DIR / "2026-27" / "gw16.csv")
    assert snap["plus4_gw"].iloc[0] == 19 and "proj_plus4" in snap.columns
    for e in b["events"]:
        if e["id"] in (16, 19):
            e.update(finished=True, data_checked=True)
    hist = pd.concat([pd.DataFrame({"player_id": p["player_id"], "round": g, "total_points": np.round(p["expected_pts"])})
                      for g in (16, 19)])
    assert tracking.score_finished(hist, b) == [16]
    t = pd.read_csv(tracking.TRACKING_CSV)
    assert sorted(t["horizon"].unique()) == [1, 4]
    p4 = t[t.horizon == 4]
    assert (p4.gw == 19).all() and (p4.two_season_avg == p4.position.map(tracking.TWO_SEASON_AVG_PLUS4)).all()
    assert not t[t.horizon == 4]["flag_below_avg"].any()
