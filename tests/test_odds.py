"""Bookmaker odds (item 5): football-data first; The Odds API (match result, one region) only when football-data
has no odds for the next GW, at most once every 6 hours, with the credits left kept; the AI Analyst gets the
next GW's chances. Fixed answers; no network."""
import json
import logging

import numpy as np
import pandas as pd
import pytest

import fpl_model_v2 as v2

TEAMS = {1: "Arsenal", 6: "Chelsea", 15: "Man Utd", 19: "Spurs"}
FIXTURES = pd.DataFrame([
    {"id": 101, "event": 16, "team_h": 1, "team_a": 15, "finished": False},     # this GW, not kicked off
    {"id": 201, "event": 17, "team_h": 6, "team_a": 19, "finished": False},     # the next GW
    {"id": 202, "event": 17, "team_h": 15, "team_a": 1, "finished": False},
])
NOW = pd.Timestamp("2026-12-21T12:00:00Z")

FD_GW16 = ("Div,Date,Time,HomeTeam,AwayTeam,AvgH,AvgD,AvgA,Avg>2.5,Avg<2.5\n"
           "E0,20/12/2026,16:30,Arsenal,Man United,1.36,5.28,7.09,1.42,2.72\n"
           "E1,20/12/2026,15:00,Leeds,Hull,2.0,3.4,3.6,1.9,1.9\n")
FD_GW17 = FD_GW16 + "E0,26/12/2026,12:30,Chelsea,Tottenham,1.95,3.76,3.56,1.58,2.29\n"
API_EVENTS = [{"home_team": "Manchester United", "away_team": "Arsenal", "bookmakers": [
    {"markets": [{"key": "h2h", "outcomes": [{"name": "Manchester United", "price": 4.0},
                                              {"name": "Arsenal", "price": 1.8}, {"name": "Draw", "price": 3.8}]}]},
    {"markets": [{"key": "h2h", "outcomes": [{"name": "Manchester United", "price": 4.2},
                                              {"name": "Arsenal", "price": 1.85}, {"name": "Draw", "price": 3.6}]}]}]},
    {"home_team": "Chelsea", "away_team": "Tottenham Hotspur", "bookmakers": [
        {"markets": [{"key": "h2h", "outcomes": [{"name": "Chelsea", "price": 2.0},
                                                  {"name": "Tottenham Hotspur", "price": 3.5},
                                                  {"name": "Draw", "price": 3.6}]}]}]}]


class FakeAPI:
    def __init__(self, fail=None):
        self.calls, self.fail = [], fail

    def __call__(self, key, ids):
        self.calls.append(key)
        if self.fail:
            raise self.fail
        return v2.odds_api_rows(API_EVENTS, ids), {"credits_left": 487, "credits_used": 13, "credits_last": 1}


def run(fd_text, key="k", saved=None, api=None, now=NOW):
    api = api or FakeAPI()
    out = v2.upcoming_market_lambdas(FIXTURES, TEAMS, 17, key, saved, now, lambda: fd_text, api)
    return (*out, api)


def test_the_expected_goals_reproduce_the_markets_chances():
    """From the match result alone (2 chances, 2 unknowns) the fit is exact; with over/under as a third
    target it is the closest compromise (the app's football-data fit, unchanged)."""
    g = np.arange(11)
    for args, tol in (((0.55, 0.20, None), 0.002), ((0.55, 0.20, 0.58), 0.02)):
        lh, la = v2.market_lambdas(*args)
        grid = np.outer(v2.poisson.pmf(g, lh), v2.poisson.pmf(g, la))
        assert abs(np.tril(grid, -1).sum() - args[0]) < tol and abs(np.triu(grid, 1).sum() - args[1]) < tol


def test_football_data_with_the_next_gws_odds_is_used_alone():
    odds, source, record, api = run(FD_GW17)
    assert not api.calls and source == "football-data"
    assert record["odds_api"]["why"] == "football-data has the next GW's odds"
    assert odds.loc[201, "lam_h_mkt"] > odds.loc[201, "lam_a_mkt"] and odds.loc[101, "lam_h_mkt"] > 0
    assert pd.isna(odds.loc[202, "lam_h_mkt"])                         # football-data hasn't priced it
    assert [(f["gw"], f["team_h"], f["team_a"]) for f in record["fixtures"]] == [(17, 6, 19)]


def test_without_the_next_gw_the_odds_api_is_called_once_for_the_match_result():
    odds, source, record, api = run(FD_GW16)
    assert api.calls == ["k"] and source == "football-data + the-odds-api"
    a = record["odds_api"]
    assert a["called"] and a["credits_left"] == 487 and a["last_call"] == NOW.isoformat()
    assert {(f["team_h"], f["team_a"]) for f in record["fixtures"]} == {(6, 19), (15, 1)}
    f = next(f for f in record["fixtures"] if f["team_h"] == 15)
    assert f["p_away"] > f["p_home"] and abs(f["p_home"] + f["p_draw"] + f["p_away"] - 1) < 0.01
    assert odds.loc[202, "lam_a_mkt"] > odds.loc[202, "lam_h_mkt"]


def test_at_most_one_call_every_six_hours_reusing_the_last_calls_prices():
    _, _, first, _ = run(FD_GW16)
    saved = json.loads(json.dumps(first))                               # as data/odds.json
    odds, source, record, api = run(FD_GW16, saved=saved, now=NOW + pd.Timedelta(hours=5))
    assert not api.calls and source == "football-data + the-odds-api" and not pd.isna(odds.loc[202, "lam_h_mkt"])
    assert record["odds_api"]["credits_left"] == 487 and "under 6 h ago" in record["odds_api"]["why"]
    _, _, _, api = run(FD_GW16, saved=saved, now=NOW + pd.Timedelta(hours=6))
    assert api.calls == ["k"]


def test_without_a_key_nothing_is_called_and_the_projections_keep_football_datas_odds():
    odds, source, record, api = run(FD_GW16, key=None)
    assert not api.calls and source == "football-data" and record["odds_api"]["why"] == "no ODDS_API_KEY"
    assert pd.isna(odds.loc[201, "lam_h_mkt"])


def test_a_failed_call_is_recorded_without_the_key(caplog, capsys):
    import requests
    with caplog.at_level(logging.INFO):
        odds, source, record, api = run(FD_GW16, key="SECRETKEY",
                                        api=FakeAPI(fail=requests.ConnectionError("https://x?apiKey=SECRETKEY")))
    assert record["odds_api"]["why"] == "call failed (ConnectionError)" and not record["odds_api"]["called"]
    assert "SECRETKEY" not in capsys.readouterr().out + caplog.text + json.dumps(record)
    assert source == "football-data"


def test_no_odds_anywhere_gives_none():
    odds, source, record, _ = run("Div,HomeTeam,AwayTeam\n", key=None)
    assert odds is None and source == "none" and record["fixtures"] == []


def test_the_call_asks_for_one_market_and_one_region_and_reads_the_credits(monkeypatch):
    import requests
    seen = {}

    class Resp:
        headers = {"x-requests-remaining": "487", "x-requests-used": "13", "x-requests-last": "1"}

        def raise_for_status(self):
            pass

        def json(self):
            return API_EVENTS

    def get(url, params=None, timeout=None):
        seen.update(params)
        return Resp()
    monkeypatch.setattr(requests, "get", get)
    rows, credits = v2._odds_api_call("k", v2._club_ids(TEAMS))
    assert seen["markets"] == "h2h" and seen["regions"] == "uk"
    assert credits == {"credits_left": 487, "credits_used": 13, "credits_last": 1} and len(rows) == 2


def test_the_monthly_budget():
    per_call = len(v2.ODDS_API_MARKETS.split(",")) * len(v2.ODDS_API_REGIONS.split(","))
    assert per_call == 1
    worst_month = 31 * (24 // int(v2.ODDS_API_MIN_HOURS)) * per_call
    assert worst_month == 124 and worst_month < 400


def _event(home, away, prices, when=None):
    return {"home_team": home, "away_team": away, "commence_time": when, "bookmakers": [
        {"markets": [{"key": "h2h", "outcomes": [{"name": home, "price": h}, {"name": away, "price": a},
                                                  {"name": "Draw", "price": d}]}]} for h, d, a in prices]}


def test_each_bookmakers_margin_comes_off_before_the_chances_are_averaged():
    """Two bookmakers with different margins; a third with prices adding up to 286% is skipped."""
    [row] = v2.odds_api_rows([_event("Chelsea", "Tottenham Hotspur", [(2.0, 3.6, 3.5), (1.8, 3.9, 4.4),
                                                                      (1.05, 1.05, 1.05)])], v2._club_ids(TEAMS))
    one = lambda *p: (1 / np.array(p)) / (1 / np.array(p)).sum()
    want = (one(2.0, 3.6, 3.5) + one(1.8, 3.9, 4.4)) / 2
    assert row["bookmakers"] == 2 and np.allclose([row["p_home"], row["p_draw"], row["p_away"]], want)
    assert (row["team_h"], row["team_a"]) == (6, 19) and abs(row["p_home"] + row["p_draw"] + row["p_away"] - 1) < 1e-9
    assert v2.no_margin([1.36, 5.28, 7.09]) is not None                   # football-data's averages: 107%
    for bad in ([2.0, 2.0, 2.0], [None, 3.0, 3.0], [1.0, 9.0, 9.0], ["x", 2.0, 2.0]):
        assert v2.no_margin(bad) is None, bad


TIMED = FIXTURES.assign(kickoff_time=["2026-12-21T20:00:00Z", "2026-12-26T12:30:00Z", "2026-12-26T15:00:00Z"])


def test_a_fixture_that_fails_a_check_gets_no_odds_and_is_listed():
    fd = ("Div,Date,Time,HomeTeam,AwayTeam,AvgH,AvgD,AvgA,Avg>2.5,Avg<2.5\n"
          "E0,26/12/2026,12:30,Chelsea,Tottenham,1.95,3.76,3.56,1.58,2.29\n"     # fine: 12:30 UK is 12:30 UTC
          "E0,26/12/2026,15:00,Man United,Arsenal,2.0,2.0,2.0,1.9,1.9\n"         # prices adding up to 150%
          "E0,26/12/2026,15:00,Real Madrid,Arsenal,2.0,3.4,3.6,1.9,1.9\n")       # a club FPL doesn't have
    odds, source, record = v2.upcoming_market_lambdas(TIMED, TEAMS, 17, None, None, NOW, lambda: fd, None)
    assert source == "football-data" and odds.loc[201, "lam_h_mkt"] > 0
    assert pd.isna(odds.loc[202, "lam_h_mkt"]) and record["checks"]["used"] == 1
    assert {(f["fixture"], f["why"]) for f in record["checks"]["failed"]} == {
        ("Man United v Arsenal", "no prices with a sensible bookmaker's margin"),
        ("Real Madrid v Arsenal", "club name not known: Real Madrid")}


def test_a_row_on_the_wrong_fixture_or_with_silly_goals_is_left_out():
    ids = v2._club_ids(TEAMS)
    swapped = v2.odds_api_rows([_event("Arsenal", "Manchester United", [(1.8, 3.8, 4.0)], "2026-12-26T15:00:00Z")], ids)
    late = v2.odds_api_rows([_event("Chelsea", "Tottenham", [(2.0, 3.6, 3.5)], "2027-04-11T14:00:00Z")], ids)
    silly = [{"team_h": 15, "team_a": 1, "p_home": 0.985, "p_draw": 0.01, "p_away": 0.005, "p_over": None,
              "source": "the-odds-api"}]                                    # implied goals 4.5 v 0.0
    same = [{**silly[0], "team_a": 15, "p_home": 0.4, "p_draw": 0.3, "p_away": 0.3}]
    kept, failed = v2.check_odds_rows(swapped + late + silly + same, TIMED, TEAMS)
    assert kept == []
    whys = [f["why"] for f in failed]
    assert whys[0] == "kicks off 26 Dec 15:00, FPL has 21 Dec 20:00 UTC"       # Arsenal v Man Utd is GW16's
    assert whys[1] == "kicks off 11 Apr 14:00, FPL has 26 Dec 12:30 UTC"
    assert whys[2].startswith("implied goals 4.53 v 0.00") and whys[3] == "the same club both sides"
    played = [{**silly[0], "team_h": 6, "team_a": 1, "p_home": 0.4, "p_draw": 0.3, "p_away": 0.3}]
    assert v2.check_odds_rows(played, TIMED, TEAMS) == ([], [])                # not upcoming: unused, no note
    good = v2.odds_api_rows([_event("Manchester United", "Arsenal", [(4.0, 3.8, 1.8)], "2026-12-26T15:00:00Z")], ids)
    kept, failed = v2.check_odds_rows(good, TIMED, TEAMS)
    assert failed == [] and kept[0]["lam_a_mkt"] > kept[0]["lam_h_mkt"]


def test_the_odds_sources_names_map_to_fpls_clubs():
    ids = v2._club_ids({1: "Arsenal", 13: "Man City", 15: "Man Utd", 17: "Nott'm Forest", 19: "Spurs"})
    for name, tid in (("Manchester United", 15), ("Man United", 15), ("Tottenham", 19), ("Tottenham Hotspur", 19),
                      ("Nottingham Forest", 17), ("Manchester City", 13), ("Arsenal", 1)):
        assert ids[name] == tid


def test_the_analyst_gets_the_next_gws_chances_with_source_and_time():
    import fpl_phase7_analyst as an
    from datetime import datetime, timezone
    record = {"fetched_at": "2026-12-21T09:00:00+00:00", "next_gw": 17,
              "fixtures": [{"gw": 17, "team_h": 6, "team_a": 19, "p_home": 0.49, "p_draw": 0.27, "p_away": 0.24,
                            "source": "football-data"}]}
    text, src = an.build_odds_context(record, {19}, TEAMS, datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc))
    assert text.splitlines() == ["=== MATCH ODDS, GW17 (bookmakers via football-data, 3h ago) ===",
                                 # batch 2 (A7-03): each chance next to its club and venue
                                 "Chelsea (home) to win: 49% \u00b7 draw: 27% \u00b7 Spurs (away) to win: 24%"]
    assert src["name"] == "Bookmaker odds (football-data)" and src["when"] == "3h ago"
    assert an.build_odds_context(record, {1}, TEAMS, datetime.now(timezone.utc)) == ("", None)
    assert an.build_odds_context({}, {19}, TEAMS, datetime.now(timezone.utc)) == ("", None)
    used = an.sources_used("Spurs are 24% (bookmakers via football-data, 3h ago).",
                           [{"name": "The app's figures", "when": "x"}, {**src}])
    assert used == [{"name": "The app's figures", "when": "x"}, {"name": "Bookmaker odds (football-data)", "when": "3h ago"}]


def test_precompute_keeps_the_record_in_its_own_file_not_in_pipeline_meta(tmp_path, monkeypatch):
    import precompute
    monkeypatch.setattr(precompute, "ODDS_JSON", tmp_path / "odds.json")
    assert precompute._read_json(tmp_path / "odds.json") is None
    (tmp_path / "odds.json").write_text('{"odds_api": {"last_call": "x"}}', encoding="utf-8")
    assert precompute._read_json(tmp_path / "odds.json") == {"odds_api": {"last_call": "x"}}
    wf = open("D:/" if False else str(__import__("conftest").ROOT / ".github" / "workflows" / "precompute.yaml"),
              encoding="utf-8").read()
    assert "data/odds.json" in next(line for line in wf.splitlines() if line.strip().startswith("for f in data/"))
