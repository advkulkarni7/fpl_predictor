"""The FPL history cache refetches only players whose club played since the last run."""
import pandas as pd

import fpl_phase1_model as p1


def boot(team_of_3=2, checked=True):
    return {"teams": [{"id": 1, "name": "A"}, {"id": 2, "name": "B"}, {"id": 3, "name": "C"}],
            "element_types": [{"id": 3, "singular_name": "Midfielder"}],
            "events": [{"id": g, "deadline_time": f"2026-08-{20 + g}T17:30:00Z", "data_checked": checked or g < 3}
                       for g in (1, 2, 3, 4)],
            "elements": [{"id": i, "first_name": "P", "second_name": str(i), "element_type": 3, "team": t,
                          "now_cost": 55, "status": "a", "selected_by_percent": "1.0"}
                         for i, t in [(1, 1), (2, 1), (3, team_of_3), (4, 3)]]}


def history(pid, rounds):
    return [{"round": r, "kickoff_time": f"2026-09-{r:02d}T15:00:00Z", "total_points": pid + r, "minutes": 90,
             "goals_scored": 0, "assists": 0, "clean_sheets": 0, "bonus": 0, "threat": "1", "creativity": "1",
             "influence": "1", "saves": 0, "yellow_cards": 0, "was_home": True, "value": 55,
             "opponent_team": 3, "fixture": r} for r in rounds]


def test_incremental_update_fetches_only_clubs_that_played(monkeypatch):
    calls = []
    rounds = {1: [1, 2], 2: [1, 2], 3: [1, 2], 4: [1, 2]}
    monkeypatch.setattr(p1, "fetch_player_history", lambda pid, retries=1: calls.append(pid) or history(pid, rounds[pid]))
    monkeypatch.setattr(p1.time, "sleep", lambda s: None)
    cached = p1._fetch_fresh_history(boot())
    assert sorted(calls) == [1, 2, 3, 4]
    # GW3: only club A (players 1, 2) has played; player 3 moved to club C, player 5 is new
    calls.clear()
    rounds.update({1: [1, 2, 3], 2: [1, 2, 3]})
    b = boot(team_of_3=3)
    b["elements"].append({"id": 5, "first_name": "P", "second_name": "5", "element_type": 3, "team": 2,
                          "now_cost": 45, "status": "a", "selected_by_percent": "0.1"})
    rounds[5] = []
    # fixtures 1-2 are in the cache; fixture 3 (A v B) is new; fixture 4 isn't finished yet
    fx = pd.DataFrame({"id": [1, 2, 3, 4], "event": [1, 2, 3, 4], "finished": [True, True, True, False],
                       "kickoff_time": ["2026-09-01T15:00:00Z", "2026-09-02T15:00:00Z", "2026-09-03T15:00:00Z",
                                        "2026-09-04T15:00:00Z"],
                       "team_h": [1, 1, 1, 3], "team_a": [3, 3, 2, 2]})
    full, n = p1.update_history_incremental(cached, b, fx)
    assert sorted(calls) == [1, 2, 5]       # A's players, B had no players left, and the new player
    assert n == 3
    assert full[full.player_id == 1]["round"].tolist() == [1, 2, 3]
    assert full[full.player_id == 4]["round"].tolist() == [1, 2]       # club C didn't play: cached rows
    # the club each cached match was played for (fixtures 1 and 2: A v C, against C), not today's (audit F07)
    assert set(full[full.player_id == 3]["team_name"]) == {"A"}


def test_cache_from_an_earlier_season_is_not_reused():
    old = pd.DataFrame({"kickoff_time": ["2026-05-20T15:00:00Z"]})
    new = pd.DataFrame({"kickoff_time": ["2026-09-20T15:00:00Z"]})
    assert not p1._cache_from_this_season(old, boot())
    assert p1._cache_from_this_season(new, boot())


def _fake_api(monkeypatch, rounds, calls):
    monkeypatch.setattr(p1, "fetch_player_history", lambda pid, retries=1: calls.append(pid) or history(pid, rounds[pid]))
    monkeypatch.setattr(p1.time, "sleep", lambda s: None)


def _fixtures(state3):
    """Fixtures 1-2 finished; fixture 3 (A v B, GW3) 'upcoming', 'provisional' (finished_provisional only)
    or 'finished'."""
    played = {"started": True, "team_h_score": 1, "team_a_score": 0, "stats": [{"identifier": "goals_scored"}]}
    f3 = (played if state3 != "upcoming"
          else {"started": False, "team_h_score": None, "team_a_score": None, "stats": []})
    return pd.DataFrame([{"id": 1, "event": 1, "team_h": 1, "team_a": 3, "kickoff_time": "2026-09-01T15:00:00Z",
                          "finished": True, "finished_provisional": True, **played},
                         {"id": 2, "event": 2, "team_h": 2, "team_a": 3, "kickoff_time": "2026-09-02T15:00:00Z",
                          "finished": True, "finished_provisional": True, **played},
                         {"id": 3, "event": 3, "team_h": 1, "team_a": 2, "kickoff_time": "2026-09-03T15:00:00Z",
                          "finished": state3 == "finished", "finished_provisional": state3 != "upcoming", **f3}])


def test_clubs_refetched_when_a_fixture_first_counts_and_once_more_when_finished(monkeypatch, tmp_path):
    """A club's players are fetched when its match turns finished_provisional, and once more when FPL marks it
    finished; not on the runs in between, nor after (data_checked or not)."""
    calls = []
    rounds = {1: [1, 2], 2: [1, 2], 3: [1, 2], 4: [1, 2]}
    _fake_api(monkeypatch, rounds, calls)
    monkeypatch.setattr(p1, "CACHE_FILE", str(tmp_path / "player_history_cache.csv"))
    monkeypatch.setattr(p1, "check_cache_staleness", lambda *a: False)
    monkeypatch.setattr(p1, "fetch_current_gw", lambda b: 3)
    p1.build_player_history_df(boot(), fixtures_df=_fixtures("upcoming"))     # first run: everyone
    rounds.update({1: [1, 2, 3], 2: [1, 2, 3], 3: [1, 2, 3]})
    per_run = []
    for state, checked in [("provisional", False), ("provisional", False), ("finished", False),
                           ("finished", False), ("finished", True)]:
        calls.clear()
        p1.build_player_history_df(boot(checked=checked), fixtures_df=_fixtures(state))
        per_run.append(sorted(calls))
    assert per_run == [[1, 2, 3], [], [1, 2, 3], [], []]   # A (players 1, 2) and B (3); C (4) never


def test_a_fixture_only_a_new_players_rows_hold_still_refetches_its_clubs(monkeypatch):
    """Main's cache on 21 Dec: three players new mid-gameweek were fetched with one row each of two provisional
    GW16 fixtures; the clubs' other players had none. Rows of a fixture don't mean its clubs were fetched."""
    calls = []
    rounds = {1: [1, 2], 2: [1, 2], 3: [1, 2], 4: [1, 2], 5: [3]}
    _fake_api(monkeypatch, rounds, calls)
    b = boot()
    b["elements"].append({"id": 5, "first_name": "P", "second_name": "5", "element_type": 3, "team": 2,
                          "now_cost": 45, "status": "a", "selected_by_percent": "0.1"})
    cached = p1._fetch_fresh_history(b)                # player 5 (club B) holds fixture 3; nobody else does
    calls.clear()
    rounds.update({1: [1, 2, 3], 2: [1, 2, 3], 3: [1, 2, 3]})
    full, n = p1.update_history_incremental(cached, b, _fixtures("provisional"))
    assert sorted(calls) == [1, 2, 3, 5]               # clubs A (1, 2) and B (3, 5)
    assert full[full.fixture == 3]["player_id"].nunique() == 4


def test_everyone_refetched_when_the_last_full_fetch_is_a_week_old(monkeypatch, tmp_path):
    calls = []
    rounds = {1: [1, 2], 2: [1, 2], 3: [1, 2], 4: [1, 2]}
    _fake_api(monkeypatch, rounds, calls)
    monkeypatch.setattr(p1, "CACHE_FILE", str(tmp_path / "player_history_cache.csv"))
    monkeypatch.setattr(p1, "check_cache_staleness", lambda *a: False)
    monkeypatch.setattr(p1, "fetch_current_gw", lambda b: 2)
    fx = pd.DataFrame({"id": [1, 2], "event": [1, 2], "finished": [True, True],
                       "kickoff_time": ["2026-09-01T15:00:00Z", "2026-09-02T15:00:00Z"],
                       "team_h": [1, 1], "team_a": [3, 3]})      # against C, as every row of history() is
    b = boot()
    p1.build_player_history_df(b, fixtures_df=fx)      # no cache: full fetch, meta written
    assert sorted(calls) == [1, 2, 3, 4]
    calls.clear()
    p1.build_player_history_df(b, fixtures_df=fx)      # fresh, nothing new, all checked: no calls
    assert calls == []
    p1._mark_full_fetch(pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=8))
    p1.build_player_history_df(b, fixtures_df=fx)      # last full fetch 8 days ago: everyone
    assert sorted(calls) == [1, 2, 3, 4]
