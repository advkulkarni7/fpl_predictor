"""precompute.py end to end on a small synthetic season, offline: FPL's API and last season's files
are faked at the lowest level (bootstrap, fixtures, per-player history, the vaastav download), and
everything else is the real pipeline (history features, old model, v2, tracking, fixture scores,
writing data/). Checks the files the app reads."""
import json
import warnings

import pandas as pd
import pytest

import captain_view
import fpl_model_v2
import fpl_phase1_model as p1
import photos
import precompute
import tracking
from test_transfers_dgw import _synthetic_season


def _fake_fpl(tmp_path):
    boot, fx, hist, prior = _synthetic_season(tmp_path)
    boot["element_types"] = [{"id": i, "singular_name": n} for i, n in
                             [(1, "Goalkeeper"), (2, "Defender"), (3, "Midfielder"), (4, "Forward")]]
    for t in boot["teams"]:
        t["short_name"] = f"C{t['id']}"
    for e in boot["elements"]:
        e.update({"web_name": f"P{e['second_name']}", "now_cost": 50 + e["element_type"] * 5,
                  "selected_by_percent": "5.0", "news": "", "chance_of_playing_this_round": None,
                  "transfers_in_event": 0, "transfers_out_event": 0, "form": "2.0", "points_per_game": "2.0"})
    for ev in boot["events"]:
        ev.update({"is_current": ev["id"] == 3, "is_next": ev["id"] == 4,
                   "finished": ev["id"] <= 3, "data_checked": ev["id"] <= 3})
    fx = fx.assign(team_h_difficulty=3, team_a_difficulty=3)
    opp = {}
    for r in fx.itertuples():
        opp[(r.id, r.team_h)], opp[(r.id, r.team_a)] = r.team_a, r.team_h
    team_of = {e["id"]: e["team"] for e in boot["elements"]}
    hist = hist.assign(opponent_team=[opp[(f, team_of[p])] for f, p in zip(hist.fixture, hist.player_id)],
                       value=55, threat="10.0", creativity="10.0", influence="10.0", element=hist.player_id)
    by_player = {pid: g.drop(columns="player_id").to_dict("records") for pid, g in hist.groupby("player_id")}
    return boot, fx, by_player, prior


def _preseason(boot, fx, by_player):
    """The same season before GW1: nothing played, no history, GW1 next."""
    for ev in boot["events"]:
        ev.update({"is_current": False, "is_next": ev["id"] == 1, "finished": False, "data_checked": False})
    fx = fx.assign(finished=False, team_h_score=None, team_a_score=None)
    return boot, fx, {}


def _january_signing(boot, fx, by_player):
    """A midfielder who just joined club 1: in bootstrap, no Premier League history yet."""
    new = dict(next(e for e in boot["elements"] if e["team"] == 1 and e["element_type"] == 3),
               id=99, second_name="New", web_name="PNew")
    boot["elements"].append(new)
    return boot, fx, by_player


def _run(tmp_path, monkeypatch, variant=None):
    """Run precompute.main() on the synthetic season (optionally changed by variant); returns
    (exit code, data dir)."""
    warnings.filterwarnings("ignore")
    boot, fx, by_player, prior = _fake_fpl(tmp_path)
    if variant:
        boot, fx, by_player = variant(boot, fx, by_player)
    monkeypatch.chdir(tmp_path)                       # the history cache file is written here
    monkeypatch.setattr(precompute, "fetch_bootstrap", lambda: boot)
    monkeypatch.setattr(precompute, "fetch_fixtures", lambda: fx.copy())
    monkeypatch.setattr(p1, "fetch_player_history", lambda pid, retries=1: by_player.get(pid, []))
    monkeypatch.setattr(p1.time, "sleep", lambda s: None)
    monkeypatch.setattr(fpl_model_v2, "fetch_prior", lambda season, dest: prior)
    # football-data too (it was fetched live, and its real clubs aren't the synthetic ones); no Odds API key
    monkeypatch.setattr(fpl_model_v2, "_football_data_text", lambda: "Div,Date,Time,HomeTeam,AwayTeam\n")
    monkeypatch.delenv("ODDS_API_KEY", raising=False)
    monkeypatch.setattr(photos, "check_urls", lambda urls: {k: True for k in urls})   # FPL's image server: not here
    data = tmp_path / "data"
    data.mkdir()
    for name, f in [("PREDICTIONS_CSV", "fpl_predictions.csv"), ("FIXTURE_SCORES_CSV", "player_fixture_scores.csv"),
                    ("PIPELINE_META_JSON", "pipeline_meta.json"), ("MODEL_METRICS_CSV", "model_metrics.csv"),
                    ("MODEL_METRICS_JSON", "model_metrics.json"), ("TEAM_DIFFICULTY_JSON", "team_difficulty.json"),
                    ("PRICE_CHANGES_CSV", "price_changes.csv"), ("ODDS_JSON", "odds.json"),
                    ("FIXTURE_DETAILS_CSV", "fixture_details.csv"), ("PHOTOS_JSON", "photos.json")]:
        monkeypatch.setattr(precompute, name, data / f)
    monkeypatch.setattr(tracking, "DATA_DIR", data)
    monkeypatch.setattr(tracking, "PROJ_DIR", data / "projections")
    monkeypatch.setattr(tracking, "TRACKING_CSV", data / "model_tracking.csv")

    return precompute.main(), data


def test_precompute_writes_the_files_the_app_reads(tmp_path, monkeypatch):
    code, data = _run(tmp_path, monkeypatch)
    assert code == 0

    meta = json.loads((data / "pipeline_meta.json").read_text())
    assert meta["current_gw"] == 3
    assert meta["model_v2"]["status"] == "ok", meta["model_v2"]
    scores = pd.read_csv(data / "player_fixture_scores.csv")
    assert len(scores) == 20 and scores["player_id"].is_unique
    weeks = sorted(int(c[7:]) for c in scores.columns if c.startswith("proj_gw"))
    assert weeks == [4]                                     # the synthetic season ends at GW4
    assert any(c.startswith("start_gw") for c in scores.columns)
    assert scores["expected_pts"].notna().all() and (scores["expected_pts"] >= 0).all()
    # week 1 of the weekly projections is the next-GW number the app shows
    assert (scores["proj_gw4"] - scores["expected_pts"]).abs().max() < 0.011
    # GW4: club 1 plays twice
    club = scores.set_index("team_name")
    assert club.loc["Club1", "proj_gw4"].mean() > club.loc["Club2", "proj_gw4"].mean()
    assert "error" not in meta["tracking"], meta["tracking"]   # (no snapshot: the synthetic GW4 deadline has passed)
    assert len(pd.read_csv(data / "price_changes.csv")) == 20  # first run: every player
    assert json.loads((data / "odds.json").read_text())["next_gw"] == 4   # here, never the repo's data/
    assert meta["model_v2"]["odds_checks"] == {"used": 0, "failed": []}     # the odds checks reach the meta
    # the newer outputs also land here, never in the repo's data/ (a run used to write them there)
    details = pd.read_csv(data / "fixture_details.csv")
    assert sorted(details["gw"].unique()) == [4] and set(details["player_id"]) <= set(scores["player_id"])
    assert set(captain_view.DETAIL_COLUMNS) <= set(details.columns)          # everything the pages read
    parts = details[list(fpl_model_v2.POINT_PARTS)].sum(axis=1)
    assert (parts - details["xpts"]).abs().max() < 0.01                    # the parts add up to the model's figure
    assert (details.groupby("player_id").size() == 2).loc[lambda s: s].index.isin(
        scores.loc[scores["team_name"] == "Club1", "player_id"]).all()     # two rows only for club 1's double
    assert "photos_ok" in json.loads((data / "photos.json").read_text())   # (the synthetic players have no photos)


def _with_codes(boot, fx, by_player):
    """The same season with FPL's photo codes on the players and clubs (the photo check needs them)."""
    for e in boot["elements"]:
        e["code"] = 1000 + e["id"]
    for t in boot["teams"]:
        t["code"] = t["id"]
    return boot, fx, by_player


def test_the_meta_records_the_photo_check_and_the_fixture_details(tmp_path, monkeypatch):
    """pipeline_meta.json: what the photo check found and what fixture_details.csv holds; a later run whose photo
    check fails keeps the last photos note, and a size cap that cuts players says so."""
    code, data = _run(tmp_path, monkeypatch, _with_codes)
    assert code == 0
    meta = json.loads((data / "pipeline_meta.json").read_text())
    ph = meta["photos"]
    assert (ph["photos_checked"], ph["full_check"], ph["photos_loaded"], ph["photos_missing"], ph["logos_loaded"]) == \
        (20, True, 20, 0, 4)                          # the first run checks everyone; every image loads here
    assert ph["last_full_check"] == json.loads((data / "photos.json").read_text())["full_check"]
    details = pd.read_csv(data / "fixture_details.csv")
    fd = meta["fixture_details"]
    assert (fd["rows"], fd["players"], fd["bytes"]) == \
        (len(details), details["player_id"].nunique(), (data / "fixture_details.csv").stat().st_size)
    assert fd["capped"] is False and fd["players_left_out"] == 0 and fd["cap_bytes"] == precompute.FIXTURE_DETAILS_MAX_BYTES

    def no_check(*a, **k):
        raise OSError("FPL's image server is down")
    monkeypatch.setattr(photos, "refresh", no_check)
    monkeypatch.setattr(precompute, "FIXTURE_DETAILS_MAX_BYTES", 1500)
    assert precompute.main() == 0
    again = json.loads((data / "pipeline_meta.json").read_text())
    assert again["photos"] == ph                                       # kept when the projections rewrite the file
    fd = again["fixture_details"]
    assert fd["capped"] is True and fd["players_left_out"] > 0 and fd["bytes"] <= 1500 + fd["rows"] + 1
    assert fd["players"] == details["player_id"].nunique() - fd["players_left_out"]


def test_a_blank_next_gw_projects_zero(tmp_path, monkeypatch):
    """Audit #11: the per-90 share follows the fixture count, so a blanking player projects 0."""
    code, data = _run(tmp_path, monkeypatch)
    scores = pd.read_csv(data / "player_fixture_scores.csv").set_index("team_name")
    assert (scores.loc["Club4", "proj_gw4"] == 0).all()     # club 4 has no GW4 fixture


def test_a_season_start_run_with_no_history_writes_valid_files(tmp_path, monkeypatch):
    """Audit #21: before GW1 there is no history; train_models used to crash and precompute exit 1."""
    code, data = _run(tmp_path, monkeypatch, _preseason)
    assert code == 0
    meta = json.loads((data / "pipeline_meta.json").read_text())
    assert meta["current_gw"] == 0 and meta["model_v2"]["status"] == "ok", meta["model_v2"]
    scores = pd.read_csv(data / "player_fixture_scores.csv")
    assert len(scores) == 20, "every player is in the files"
    assert scores["expected_pts"].notna().all() and (scores["expected_pts"] > 0).all()   # v2's priors
    assert "proj_gw1" in scores.columns and scores["proj_gw1"].notna().all()


def test_a_january_signing_gets_v2s_prior_for_his_position(tmp_path, monkeypatch):
    """Audit #21: a player with no history rows was dropped before v2's priors reached the app."""
    code, data = _run(tmp_path, monkeypatch, _january_signing)
    assert code == 0
    scores = pd.read_csv(data / "player_fixture_scores.csv").set_index("player_id")
    assert 99 in scores.index, "the new signing is in the files"
    new = scores.loc[99]
    assert new["xpts_source"] != "old" and new["expected_pts"] > 0
    assert new["proj_gw4"] > 0 and pd.notna(new.get("start_gw4", 0))
    # his projection is v2's alone: no share from the old model or per-90, which know nothing about him
    mids = scores[(scores.position == "Midfielder") & (scores.index != 99) & (scores.team_name == "Club1")]
    assert new["expected_pts"] > 0.25 * mids["expected_pts"].mean()
