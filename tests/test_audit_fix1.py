"""Phase 1 of the fixes to the audit of 30 Dec 2026 (docs/AUDIT_2026-12-30.md): the data job and the wrong calls
(F01, F03, F04, F05, F07, F14, F19, F21). Each test fails on the code before the fix."""
import re
import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("highspy")

import chip_planner
import fpl_model_v2 as v2
import fpl_phase1_model as p1
import fpl_phase2_fixtures as p2
import planner
import projection_inputs as pi
from test_counted_fixtures import _fixture, _season
from test_planner import exact, players  # noqa: F401  (exact: tiny plans solve exactly)
from test_precompute_due import check, made_from
from test_transfers_dgw import _synthetic_season

# ── F04, F19: every row of FPL's history is checked once, straight after it's fetched ─────────────────────────

CLUBS = {1: "Reds", 2: "Blues", 3: "Greens"}
SIDES = {1: (1, 2), 2: (3, 1), 3: (1, 3)}        # fixture: (home, away), one a gameweek; Reds play all three
FIXTURES = pd.DataFrame([_fixture(f, f, *sides, "finished") for f, sides in SIDES.items()])


def match(fid: int, **over) -> dict:
    """A Reds player's match as FPL's element-summary gives it: numbers as text, his side as was_home."""
    home, away = SIDES[fid]
    return {"round": fid, "fixture": fid, "kickoff_time": f"2026-09-{fid * 7:02d}T15:00:00Z", "minutes": 90, "starts": 1,
            "was_home": home == 1, "opponent_team": away if home == 1 else home, "total_points": 2 + fid,
            "goals_scored": 0, "assists": 0, "clean_sheets": 0, "goals_conceded": 1, "saves": 0, "bonus": 0,
            "yellow_cards": 0, "red_cards": 0, "influence": "1.0", "creativity": "1.0", "threat": "1.0",
            "expected_goals": "0.10", "expected_assists": "0.10", "expected_goals_conceded": "1.00", "value": 55, **over}


def boot(n: int = 2, **fields) -> dict:
    """FPL's bootstrap with n Reds players called P1, P2...; fields go on each of them."""
    return {"teams": [{"id": t, "name": name} for t, name in CLUBS.items()],
            "element_types": [{"id": 3, "singular_name": "Midfielder"}],
            "events": [{"id": g, "deadline_time": f"2026-09-{g * 7 - 1:02d}T10:00:00Z", "is_current": g == 3,
                        "data_checked": True} for g in SIDES],
            "elements": [{"id": i, "first_name": "P", "second_name": str(i), "web_name": f"P{i}", "element_type": 3,
                          "team": 1, "now_cost": 55, "status": "a", "selected_by_percent": "1.0", "minutes": 270,
                          "starts": 3, **fields} for i in range(1, n + 1)]}


@pytest.fixture
def job(monkeypatch, tmp_path):
    """The data job's history step with FPL's answers given by the test (answers: {player id: his matches, or FPL's
    whole answer}): run(...) gives the history; job.calls the players asked for."""
    monkeypatch.setattr(p1, "CACHE_FILE", str(tmp_path / "player_history_cache.csv"))
    monkeypatch.setattr(p1.time, "sleep", lambda s: None)
    calls: list = []

    def answer(url, **k):
        pid = int(re.search(r"element-summary/(\d+)", url).group(1))
        calls.append(pid)
        got = run.answers[pid]
        return {"history": got} if isinstance(got, list) else got
    monkeypatch.setattr(p1, "_request_json", lambda *a, **k: answer(next(x for x in (*a, *k.values()) if "http" in str(x))))

    def run(b=None, fixtures=FIXTURES, **kw):
        calls.clear()
        return p1.build_player_history_df(b or boot(), fixtures_df=fixtures, **kw)
    run.answers, run.calls = {}, calls
    return run


def test_home_or_away_comes_from_the_fixture_list_never_from_the_row(job):
    """An empty was_home stopped the run for everyone ('Cannot convert non-finite values'); a wrong one put his match
    with the other club."""
    job.answers = {1: [match(1, was_home=None), match(2, was_home=True), match(3)], 2: [match(f) for f in SIDES]}
    h = job()
    for pid in (1, 2):
        rows = h[h.player_id == pid].sort_values("fixture")
        assert rows["is_home"].tolist() == [1, 0, 1] and rows["opponent_team"].tolist() == [2, 3, 3]
        assert set(rows["team_name"]) == {"Reds"}


def test_a_match_without_minutes_or_a_known_fixture_is_left_out_said_and_fetched_again(job):
    """An empty minutes stopped the main model ('Input X contains NaN'), and the backup model took over after a day."""
    job.answers = {1: [match(1), match(2, minutes=None), match(3)], 2: [match(1), match(2), match(3, fixture=99)]}
    h = job()
    assert h[h.player_id == 1]["round"].tolist() == [1, 3] and h[h.player_id == 2]["round"].tolist() == [1, 2]
    assert h["minutes"].notna().all()
    said: list = []
    job(refresh=True, warnings=said)
    assert said == ["FPL's data has gaps, so 2 matches are left out: P1 GW2 (no minutes), P2 GW3 (not in FPL's fixtures). "
                    "Fetched again next time."]
    # nothing new has been played, so nobody else is due; those two are asked for again, and once whole never more
    job.answers = {i: [match(f) for f in SIDES] for i in (1, 2)}
    h = job()
    assert sorted(job.calls) == [1, 2] and h.groupby("player_id").size().tolist() == [3, 3]
    job()
    assert job.calls == []


def test_a_match_an_earlier_fetch_had_whole_is_kept_when_a_later_answer_has_a_gap(job):
    job.answers = {i: [match(f) for f in SIDES] for i in (1, 2)}
    job()
    job.answers[1] = [match(1), match(2, minutes=None), match(3)]
    h = job(refresh=True)
    assert h[h.player_id == 1]["round"].tolist() == [1, 2, 3] and h["minutes"].notna().all()


@pytest.mark.parametrize("bad", [{"detail": "Not found."}, {"history": None}, [], [match(1, total_points={"x": 1})],
                                 [match(1, minutes=None), match(2, minutes=None)]],
                         ids=["no history", "history empty", "no matches for a player who has played", "a value that isn't a number",
                              "no usable match"])
def test_a_player_whose_answer_cant_be_used_keeps_his_saved_matches(job, bad):
    two_played = pd.DataFrame([_fixture(f, f, *SIDES[f], "finished" if f < 3 else "upcoming") for f in SIDES])
    job.answers = {i: [match(1), match(2)] for i in (1, 2)}
    job(fixtures=two_played)
    job.answers = {1: bad, 2: [match(f) for f in SIDES]}                                     # GW3 played
    said: list = []
    h = job(warnings=said)
    assert h[h.player_id == 1]["round"].tolist() == [1, 2] and h[h.player_id == 2]["round"].tolist() == [1, 2, 3]
    assert said == ["FPL gave no usable match history for 1 player: P1. The matches saved before are used, and they're "
                    "fetched again next time."]
    job.answers[1] = [match(f) for f in SIDES]
    h = job()
    assert job.calls == [1] and h[h.player_id == 1]["round"].tolist() == [1, 2, 3]


def test_many_unusable_answers_still_stop_the_run_and_so_does_a_regular_with_nothing_saved(job):
    n = p1.MAX_FAILED_FETCHES + 2
    job.answers = {i: {"detail": "Not found."} if i < n else [match(1)] for i in range(1, 41)}
    with pytest.raises(p1.HistoryFetchError, match=f"{n - 1} of 40"):
        job(boot(40))
    job.answers = {1: {"detail": "Not found."}, 2: [match(1)]}
    with pytest.raises(p1.HistoryFetchError, match="none saved, for P1"):       # he'd be projected as if he had never played
        job(boot(starts=p1.REGULAR_STARTS))
    assert job(boot(starts=1))["player_id"].tolist() == [2]                     # a newcomer: the position's averages


def test_a_missing_xg_leaves_that_match_out_and_never_counts_as_zero(tmp_path):
    """Fixture 1 alone for F1's share of his club's expected goals: 0.6 of 0.8. An empty value counted as 0: 0.6 of 1.0."""
    warnings.filterwarnings("ignore")
    b, fx, hist, prior = _season(tmp_path)
    before = v2.load_live_data(b, fx, hist, prior)
    f1 = hist["player_id"] == 2
    hist.loc[f1 & (hist["fixture"] == 2), ["expected_goals", "expected_assists"]] = np.nan
    d = v2.load_live_data(b, fx, hist, prior)
    rates = v2.player_rates(d, d.deadlines[4], 4)
    w, k = v2.W_RECENT, v2.SHARE_PSEUDO_EXPOSURE
    share = w * 0.6 / (w * 0.8)                                         # fixture 1
    pooled = (w * 0.6 + w * 1.2) / (w * 0.8 + w * 1.6)                  # the forwards' own: F1's match and F2's two
    assert rates.loc[2, "share_xg"] == pytest.approx((w * 0.8 * share + k * pooled) / (w * 0.8 + k))
    # his club's expected goals that match: what the other side was expected to concede (1.0), not his team-mate's 0.4
    xg = lambda data: data.tm.set_index(["fixture", "team"])["xg"]      # noqa: E731
    assert xg(d)[(2, 1)] == 1.0 and xg(d).drop((2, 1)).equals(xg(before).drop((2, 1)))


def test_a_match_without_any_expected_goals_counts_by_its_goals(tmp_path):
    warnings.filterwarnings("ignore")
    b, fx, hist, prior = _synthetic_season(tmp_path)
    hist.loc[hist["fixture"] == 1, ["expected_goals", "expected_assists", "expected_goals_conceded"]] = np.nan
    d = v2.load_live_data(b, fx, hist, prior)
    assert d.tm.loc[d.tm["fixture"] == 1, "xg"].isna().all() and d.tm.loc[d.tm["fixture"] != 1, "xg"].notna().all()
    rows, lam = v2.ModelV2(d).predict_gw(4, live=True, as_of_gw=4)
    assert np.isfinite(lam[["lam_h", "lam_a"]]).all().all() and np.isfinite(rows["xpts"]).all()


# ── F07: a match belongs to the club it was played for ─────────────────────────────────────────────────────────

def test_a_move_between_two_clubs_leaves_all_clubs_difficulty_alone(job):
    """Gabriel to Coventry moved every club's rating: his 17 matches at Arsenal counted as Coventry's defence."""
    for pid, side in ((1, 1), (2, 2), (3, 3)):       # one defender a club
        job.answers[pid] = [{**match(f), "was_home": h == side, "opponent_team": a if h == side else h,
                             "goals_conceded": side * 2, "expected_goals_conceded": f"{side}.00"}
                            for f, (h, a) in SIDES.items() if side in (h, a)]
    b = boot(3)
    for e in b["elements"]:
        e["team"] = e["id"]
    before = job(b)
    ratings = p2.build_custom_difficulty(before, b)
    b["elements"][2]["team"] = 1                     # the Greens' defender joins the Reds
    for h in (job(b), job(b, refresh=True)):         # from the saved rows, and fetched again
        assert p2.build_custom_difficulty(h, b) == ratings
        assert p2.build_team_form(h, b) == p2.build_team_form(before, b)


# ── F05: a player due back next gameweek keeps his return date ─────────────────────────────────────────────────

EVENTS = [{"id": g, "deadline_time": d} for g, d in ((16, "2026-12-19T11:00:00Z"), (17, "2026-12-26T11:00:00Z"),
          (18, "2026-12-29T18:00:00Z"), (19, "2027-01-01T18:30:00Z"), (20, "2027-01-05T18:00:00Z"), (25, "2027-02-06T11:00:00Z"))]


def flagged(pid: int, team: int, status: str, news: str, chance: int = 0) -> dict:
    return {"id": pid, "team": team, "status": status, "news": news, "web_name": f"P{pid}", "chance_of_playing_next_round": chance}


def test_the_day_after_a_deadline_a_player_due_back_next_gameweek_keeps_his_date():
    """Saka, 'Expected back 2 Jan' (Arsenal play on 2 Jan, GW19). Before GW18's deadline he was projected 3.9, 4.7, 5.0
    after his return; the first run after it, 0.1 a week for eight weeks, on the same news."""
    b = {"events": EVENTS, "elements": [flagged(12, 1, "i", "Thigh injury - Expected back 2 Jan"),
                                        flagged(33, 1, "s", "Suspended until 2 Jan")]}
    fx = pd.DataFrame([{"id": 180 + k, "event": g, "team_h": 1, "team_a": 9, "kickoff_time": ko} for k, (g, ko) in enumerate(
        ((18, "2026-12-30T20:00:00Z"), (19, "2027-01-02T15:00:00Z"), (20, "2027-01-06T20:00:00Z")))])
    for now, next_gw in (("2026-12-28T16:00:00Z", 18), ("2026-12-29T19:00:00Z", 19)):       # before the deadline, and after
        r = v2.news_returns(b, next_gw, now=pd.Timestamp(now), fixtures_df=fx)
        assert {p: i["return_gw"] for p, i in r.items()} == {12: 19, 33: 19}, now
    # next GW FPL's own chance stands as it is; from the week after the app's steps, 100% at once after a ban
    steps = {p: [v2.return_chance(r[p], k, 19, 0) for k in (19, 20, 21)] for p in r}
    assert np.isnan(steps[12][0]) and steps[12][1:] == [0.75, 1.0]
    assert np.isnan(steps[33][0]) and steps[33][1:] == [1.0, 1.0]


def test_a_player_due_back_next_gameweek_gets_his_place_back_after_it(tmp_path, monkeypatch):
    """Through the model: a regular who missed the last match, out next GW by FPL's flag (0%), due back that GW. The
    week after he starts at 75% of what he'd have without the injury, then as before: his role from before he was out."""
    warnings.filterwarnings("ignore")
    monkeypatch.setattr(v2, "CLUB_OUTFIELD_STARTERS", None)      # (these clubs have five players: scaled to ten starters,
    monkeypatch.setattr(v2, "CLUB_KEEPERS", None)                # each is at 100% whatever his chance)
    b, fx, hist, prior = _synthetic_season(tmp_path)
    fx = pd.concat([fx, pd.DataFrame([{"id": 20 + g, "event": g, "finished": False, "team_h": 2, "team_a": 3,
                                       "kickoff_time": ko} for g, ko in ((5, "2026-10-05T15:00:00Z"), (6, "2026-10-12T15:00:00Z"))])],
                   ignore_index=True)
    b["events"] += [{"id": 5, "deadline_time": "2026-10-04T10:00:00Z"}, {"id": 6, "deadline_time": "2026-10-11T10:00:00Z"}]
    him = next(e for e in b["elements"] if e["team"] == 2 and e["element_type"] == 3)            # club 2's starting midfielder

    def starts(h, **flag):
        him.update({"status": "a", "chance_of_playing_next_round": None, "news": "", **flag})
        m = v2.ModelV2(v2.load_live_data(b, fx, h, prior))
        m.live_overrides = v2.news_returns(b, 4, now=pd.Timestamp("2026-09-25", tz="UTC"), fixtures_df=fx,
                                           clubs=v2.past_clubs(m.data))
        rows = [m.predict_gw(g, live=True, as_of_gw=4)[0].set_index("player_id").loc[him["id"]] for g in (4, 5, 6)]
        return [float(r["chance_used"]) for r in rows], [float(r["p_start"]) for r in rows]
    gw3 = (hist["player_id"] == him["id"]) & (hist["round"] == 3)
    out = hist.assign(minutes=hist["minutes"].mask(gw3, 0), starts=hist["starts"].mask(gw3, 0))     # he missed GW3
    chance, p = starts(out, status="i", chance_of_playing_next_round=0, news="Knock - Expected back 26 Sep")
    assert chance == [0.0, 0.75, 1.0]                    # club 2 plays GW4 on 28 Sep: he's due back for it
    before = starts(hist[~gw3])[1]                       # his role before he was out
    assert p == pytest.approx([0.0, 0.75 * before[1], before[2]], abs=0.03)


# ── F14: a loan player misses only the match against his parent club ───────────────────────────────────────────

MCI, TOT, EVE, AVL, CHE, LEE, FUL, IPS, MUN = 1, 2, 3, 4, 5, 6, 7, 8, 9
LOAN = "Ineligible to face parent club - Expected back "


def _list(*rows) -> pd.DataFrame:
    return pd.DataFrame([{"id": i, "event": g, "team_h": h, "team_a": a, "kickoff_time": ko} for i, g, h, a, ko in rows])


# the three loan players FPL has flagged this season: (his club, the clubs before it, latest first, FPL's date, the
# matches around it, the ones he misses)
LOANS = {
    "Marmoush: the date is the next match": (TOT, [MCI], "6 Jan", _list(
        (189, 19, MCI, TOT, "2027-01-03T16:30:00Z"), (196, 20, TOT, FUL, "2027-01-06T20:00:00Z"),
        (250, 25, TOT, MCI, "2027-02-07T16:30:00Z")), "2026-12-31T06:00:00Z", 19, [189, 250], 20),
    "Grealish: the date is the next match": (EVE, [MCI], "1 Jan", _list(
        (179, 18, EVE, MCI, "2026-12-29T20:15:00Z"), (184, 19, LEE, EVE, "2027-01-01T20:00:00Z")),
        "2026-12-28T06:00:00Z", 18, [179], 19),
    "Garnacho: the date is that match": (AVL, [CHE, MUN], "21 Dec", _list(
        (155, 16, AVL, CHE, "2026-12-21T17:30:00Z"), (165, 17, IPS, AVL, "2026-12-27T15:00:00Z")),
        "2026-12-18T06:00:00Z", 16, [155], 17),
}


@pytest.mark.parametrize("case", LOANS, ids=[k.split(":")[0] for k in LOANS])
def test_a_loan_player_misses_only_the_match_against_his_parent_club(case):
    team, before, date, fx, now, next_gw, missed, back = LOANS[case]
    b = {"events": EVENTS, "elements": [flagged(401, team, "n", LOAN + date)]}
    info = v2.news_returns(b, next_gw, now=pd.Timestamp(now), fixtures_df=fx, clubs={401: before})[401]
    assert info["misses"] == missed and info["return_gw"] == back
    chances = {int(f.id): v2.return_chance(info, int(f.event), next_gw, int(f.id)) for f in fx.itertuples()}
    assert chances == {i: 0.0 if i in missed else 1.0 for i in fx["id"]}, chances


def test_a_loan_players_date_is_the_day_hes_back_when_his_parent_club_isnt_known():
    team, _, date, fx, now, next_gw, _, back = LOANS["Marmoush: the date is the next match"]
    b = {"events": EVENTS, "elements": [flagged(401, team, "n", LOAN + date)]}
    info = v2.news_returns(b, next_gw, now=pd.Timestamp(now), fixtures_df=fx, clubs={401: [MUN]})[401]   # not one of the two
    assert "misses" not in info and info["return_gw"] == back
    assert [v2.return_chance(info, g, next_gw, 0) for g in (19, 20, 25)] == [0.0, 1.0, 1.0]


def test_the_parent_club_comes_from_his_earlier_matches_and_last_season(tmp_path):
    """FPL's news doesn't name the club: it's one he played for earlier this season, or last season (by its name)."""
    warnings.filterwarnings("ignore")
    b, fx, hist, prior = _synthetic_season(tmp_path)
    one, two = b["elements"][0], b["elements"][5]             # clubs 1 and 2 last season and in every match this season
    one["team"], two["team"] = 3, 2
    clubs = v2.past_clubs(v2.load_live_data(b, fx, hist, prior))
    assert clubs[one["id"]] == [1] and clubs[two["id"]] == []


# ── F21: the check for changes sees everything the projections use ─────────────────────────────────────────────

def test_a_return_date_a_moved_match_a_new_club_and_a_new_penalty_taker_make_the_projections_due():
    def fpl(**over):
        base = {i: {"id": i, "now_cost": 50 + i, "status": "a", "chance_of_playing_next_round": None, "team": i, "news": "",
                    "penalties_order": 1 if i == 1 else None} for i in (1, 2, 3)}
        base[3].update(status="i", chance_of_playing_next_round=0, news="Knee injury - Expected back 2 Jan")
        for pid, fields in over.items():
            base[int(pid[1:])].update(fields)
        return list(base.values())
    games = lambda ko="2027-01-02T15:00:00Z", gw=19: [{"id": 1, "event": 18, "kickoff_time": "2026-12-30T20:00:00Z"},   # noqa: E731
                                                      {"id": 2, "event": gw, "kickoff_time": ko}]
    m = made_from(fpl(), games())
    assert not check(m, fpl(), games())[0]
    for words, now in (("a return date in FPL's news changed", (fpl(p3={"news": "Knee injury - Expected back 16 Jan"}), games())),
                       ("a player changed clubs", (fpl(p2={"team": 3}), games())),
                       ("a club's penalty takers changed", (fpl(p1={"penalties_order": 2}, p2={"penalties_order": 1}), games())),
                       ("a fixture's gameweek or kick-off changed", (fpl(), games(ko="2027-01-03T16:30:00Z"))),
                       ("a fixture's gameweek or kick-off changed", (fpl(), games(gw=None, ko=None)))):
        run, reason, _ = check(m, *now)
        assert run and reason == f"since the last projections: {words}", reason
    # words alone in the news aren't an input; and the same answers as a table give the same fingerprint
    assert not check(m, fpl(p3={"news": "Knee surgery - Expected back 2 Jan"}), games())[0]
    assert pi.fingerprint(fpl(), pd.DataFrame(games(gw=None, ko=None))) == pi.fingerprint(fpl(), games(gw=None, ko=None))


def test_a_fingerprint_from_before_these_checks_redoes_the_projections_once():
    old = {k: v for k, v in pi.fingerprint([{"id": 1, "now_cost": 50}], []).items() if k not in pi.LATER_PARTS}
    assert pi.changes(old, pi.fingerprint([{"id": 1, "now_cost": 50}], [])) == [
        "return dates, fixture times, clubs and penalty takers weren't checked before"]


# ── F01: a Wildcard is never played at a loss ──────────────────────────────────────────────────────────────────

def _last_week(gw: int, weeks: int, bench: float) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    """The last gameweek of a half (gw), with a Wildcard and a Bench Boost left: one of them can be played. The Wildcard
    makes three weak starters and the whole bench (bench points a man) better at once. The solver's own score, which
    counts a tenth of the bench every week, puts it first; on points and the free transfers left it loses to the Bench
    Boost."""
    everyone = ("Goalkeeper", "Defender", "Midfielder", "Forward")
    xi = {"Goalkeeper": [4.0], "Defender": [4.0] * 3 + [2.75], "Midfielder": [10.0, 4.0, 4.0, 2.75], "Forward": [4.0, 2.75]}
    sq = pd.concat([players(1, xi, weeks), players(20, {p: [bench] for p in everyone}, weeks)], ignore_index=True)
    pool = pd.concat([players(100, {p: [4.0] for p in everyone[1:]}, weeks, club="R"),
                      players(200, {p: [3.5] for p in everyone}, weeks, club="K")], ignore_index=True)
    sq, pool = (d.rename(columns={f"proj_gw{16 + k}": f"proj_gw{gw + k}" for k in range(weeks)}) for d in (sq, pool))
    info = {"available_chips": ["Wildcard", "Bench Boost"], "chip_expiry": {"Wildcard": gw, "Bench Boost": gw}}
    values, picks = chip_planner.chip_values_by_gw(sq, pd.concat([sq, pool], ignore_index=True), [gw], gw, 0.0)
    schedule = {"horizon": [gw], "expires_gw": gw, "values": values, "free_hit": picks, "this_gw": None, "next_gw": gw,
                "must_use": True, "plan": [{"chip": "Bench Boost", "gw": gw, "gain": values["Bench Boost"][gw]["gain"],
                                            "detail": "", "expires_gw": gw, "hold_value": 0.0}]}
    return sq, pool, info, schedule


@pytest.mark.parametrize("gw, weeks, bench", [(19, 3, 1.0), (38, 1, 0.1)], ids=["GW19", "GW38"])
def test_in_the_last_week_of_a_half_the_wildcard_isnt_played_at_a_loss(gw, weeks, bench):
    """Team 11311421, GW19: 'PLAY WC −1.3 over 6 GWs', with a Bench Boost unused."""
    sq, pool, info, schedule = _last_week(gw, weeks, bench)
    r = planner.plan_team(sq, pool, 0.0, 1, info, schedule, gw)
    plan, value = planner.best_plan(r), planner.plan_value
    solve = lambda chip: planner.plan_weeks(sq, pool, 0.0, 1, {chip: gw}, gw, chip_weeks={chip: gw}, play=((chip,), 1))   # noqa: E731
    wc, bb = solve("Wildcard"), solve("Bench Boost")
    assert wc.objective > bb.objective and value(wc) < value(bb) - planner.EXPIRE_MARGIN      # the case the audit found
    assert plan.first.chip == "Bench Boost"
    assert r["let_expire"] == {"Wildcard": gw} and r["chip_gain"]["Wildcard"]["pts"] == pytest.approx(value(wc) - value(bb))
    # Home, Chips and the AI Analyst read these: the chip that wins, and why the other is let expire
    after = planner.chip_plan_after(schedule, r, sq, pool, 0.0)
    calls = {c["chip"]: c for c in planner.chip_calls(r, after, planner.team_chips(info))}
    assert calls["Bench Boost"]["call"] == f"Play GW{gw}" and calls["Wildcard"]["call"] == "Let it expire"
    why = f"GW{gw} goes to the Bench Boost, worth {value(bb) - value(wc):.1f} pts more over {weeks} GWs, free transfers left included"
    assert calls["Wildcard"]["reason"] == why
    import fpl_phase7_analyst as p7
    assert f"The plan doesn't play it, because {why}." in p7.build_chips_context(after, weeks)


# ── F03: on the backup model no plan takes a hit in any week ───────────────────────────────────────────────────

def _backup_case() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Five starters who score 0 and a much better man for each: a hit pays in every week."""
    spec = {"Goalkeeper": [4.0, 1.0], "Defender": [4.0, 4.0, 0.0, 0.0, 1.0], "Midfielder": [5.0, 5.0, 0.0, 0.0, 1.0],
            "Forward": [6.0, 0.0, 1.0]}
    better = {"Defender": [9.0, 9.0], "Midfielder": [9.0, 9.0], "Forward": [9.0]}
    return players(1, spec, 4), players(100, better, 4, club="R")


def test_on_the_backup_model_no_week_of_any_plan_takes_a_hit_and_the_card_says_why():
    """5558831 got five moves for −16 on the backup model, one move and no hit on the main model."""
    sq, pool = _backup_case()
    info = {"available_chips": ["Wildcard", "Bench Boost"], "chip_expiry": {"Wildcard": 38, "Bench Boost": 38}}
    main, backup = planner.plan_team(sq, pool, 0.0, 1, {}, None, 16), planner.plan_team(sq, pool, 0.0, 1, info, None, 16, False)
    assert any(w.hit for w in planner.best_plan(main).weeks)
    for key in ("use", "roll", "hit", "wildcard", "wc_later"):
        for w in (backup[key].weeks if backup.get(key) else ()):
            assert w.hit == 0 and w.chip is None and len(w.moves) <= w.free_transfers, (key, w)
    assert backup["call"] == "use" and backup["hit"] is None
    label, reasons = planner.transfer_call(backup, 1, {})
    assert label == "USE NOW" and reasons[-1] == planner.BACKUP_NOTE and "rougher than usual" in reasons[-1]
    assert planner.BACKUP_NOTE not in planner.transfer_call(main, 1, {})[1]
    assert planner.plan_team(sq, pool, 0.0, 0, info, None, 16, False)["call"] == "roll"       # no free transfer: no move


def test_the_pages_say_so_on_the_backup_model_and_count_its_five_weeks(offline_app, tmp_path, monkeypatch, offline_data):
    """Home's and Transfers' card, and the AI Analyst's facts: no hit, the note, and 5 GWs everywhere (the card said
    'over 5 GWs' beside 'over 6 GWs')."""
    import fpl_phase7_analyst as p7
    from test_backup_data import backup_files
    from test_pages_offline import _open, _raw
    monkeypatch.setenv("FPL_DATA_DIR", str(backup_files(tmp_path, offline_data)))
    for page in ("Home", "Transfer Planner"):
        at = _open(54837, page)
        text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", _raw(at)).replace("\u00a0", " "))
        assert planner.BACKUP_NOTE in text, page
        assert "over 5 GWs" in text and not re.search(r"\b6[ -]GWs?\b", text), page
        assert not re.search(r"\u2212\d+ hit", text), page
        columns = {str(c) for d in at.dataframe for c in d.value.columns}
        assert not any("6 GW" in c for c in columns), columns
    held = p7.build_chips_context({"backup": True, "plan": [{"chip": "Bench Boost", "gw": 19, "gain": 20.0}]}, 5)
    assert held.startswith("no chip call") and "20" not in held
    calls = p7.build_calls_context({"transfer": "USE NOW", "note": planner.BACKUP_NOTE}, held, 19)
    assert planner.BACKUP_NOTE in calls
