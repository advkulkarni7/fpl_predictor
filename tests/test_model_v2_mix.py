"""The next-GW per-position mix keeps existing columns and adds the weekly projections."""
import types
import numpy as np
import pandas as pd
import pytest

import fpl_model_v2 as v2


def frames():
    pred = pd.DataFrame({
        "player_id": [1, 2, 3, 4, 5],
        "position": ["Goalkeeper", "Defender", "Midfielder", "Forward", "Forward"],
        "expected_pts": [3.0, 4.0, 5.0, 6.0, 2.0],      # old model
        "pts_low": [0.0] * 5, "pts_high": [8.0] * 5,
        "captain_ev": [1.0] * 5,                         # an app column that must survive
    })
    proj = pd.DataFrame({
        "v2_gw16": [2.0, 3.0, 4.0, 5.0], "v2_gw17": [1.0, 2.0, 3.0, 0.0],  # player 4 blanks in GW17
        "v2_lo": [0.0] * 4, "v2_hi": [9.0] * 4,
    }, index=[1, 2, 3, 4])                               # player 5 has no v2 projection
    ppg90 = pd.Series({1: 10.0, 2: 10.0, 3: 10.0, 4: 10.0, 5: 10.0})
    return pred, proj, ppg90


def test_mix_weights_per_position():
    pred, proj, ppg90 = frames()
    out = v2.apply_next_gw_mix(pred, proj, ppg90, next_gw=16).set_index("player_id")
    g = v2.NEXT_GW_MIX["GKP"]
    assert out.loc[1, "expected_pts"] == pytest.approx(g.get("v2", 0) * 2.0 + g.get("ppg90", 0) * 10.0)   # GK
    assert out.loc[2, "expected_pts"] == pytest.approx(0.9 * 3.0 + 0.1 * 10.0)   # DEF
    w = v2.NEXT_GW_MIX["MID"]
    assert out.loc[3, "expected_pts"] == pytest.approx(w["old"] * 5.0 + w["v2"] * 4.0)    # MID: old + v2
    assert out.loc[4, "expected_pts"] == pytest.approx(0.8 * 5.0 + 0.2 * 10.0)   # FWD


def test_players_without_v2_keep_the_old_model():
    pred, proj, ppg90 = frames()
    out = v2.apply_next_gw_mix(pred, proj, ppg90, next_gw=16).set_index("player_id")
    assert out.loc[5, "expected_pts"] == 2.0 and out.loc[5, "xpts_source"] == "old"
    assert out.loc[5, "pts_high"] == 8.0


def test_columns_kept_and_weekly_projections_added():
    pred, proj, ppg90 = frames()
    out = v2.apply_next_gw_mix(pred, proj, ppg90, next_gw=16)
    assert set(pred.columns) <= set(out.columns)
    for c in ["xpts_old", "xpts_v2", "ppg90", "proj_gw16", "proj_gw17", "proj_total", "xpts_source"]:
        assert c in out.columns
    o = out.set_index("player_id")
    assert o.loc[3, "proj_gw16"] == o.loc[3, "expected_pts"]   # week 1 = the final mix
    assert o.loc[4, "proj_gw17"] == 0.0                          # blank -> 0
    assert o.loc[2, "proj_total"] == pytest.approx(o.loc[2, "proj_gw16"] + 2.0)
    assert (out["captain_ev"] == 1.0).all()


def test_prior_season_label():
    boot = {"events": [{"deadline_time": "2026-08-21T17:30:00Z"}]}
    assert v2.prior_season_for(boot) == "2025-26"


# ── Rescale to actual points ─────────────────────────────────────────────────

def test_to_actual_active_player_gets_affine_rescale():
    a, b = v2.TO_ACTUAL["MID"]["old"]
    y = v2.to_actual([3.0], "MID", "old", active=[True], chance=[1.0])
    assert y[0] == pytest.approx(a + b * 3.0)


def test_to_actual_keeps_injured_and_blank_at_zero():
    # 0% chance -> 0 (no free intercept); zero prediction (blank / left club) -> 0
    assert v2.to_actual([0.0], "DEF", "v2", active=[True], chance=[0.0])[0] == 0.0
    assert v2.to_actual([0.0], "DEF", "v2", active=[True], chance=[1.0])[0] == 0.0


def test_to_actual_takes_chance_out_and_puts_it_back():
    a, b = v2.TO_ACTUAL["FWD"]["v2"]
    # a 50% player predicted 2.0 (i.e. 4.0 if fit) -> 0.5 * (a + b * 4.0)
    y = v2.to_actual([2.0], "FWD", "v2", active=[True], chance=[0.5])
    assert y[0] == pytest.approx(0.5 * (a + b * 4.0))


def test_to_actual_inactive_players_keep_raw_value():
    assert v2.to_actual([1.3], "GKP", "v2", active=[False], chance=[1.0])[0] == pytest.approx(1.3)


def test_weeks_after_next_use_the_same_scale():
    pred, proj, ppg90 = frames()
    pred["roll3_mins"] = 90.0
    pred["chance_of_playing"] = 100
    out = v2.apply_next_gw_mix(pred, proj, ppg90, next_gw=16).set_index("player_id")
    a, b = v2.TO_ACTUAL["MID"]["v2"]
    assert out.loc[3, "proj_gw17"] == pytest.approx(round(a + b * 3.0, 2))
    a_o, b_o = v2.TO_ACTUAL["MID"]["old"]
    w = v2.NEXT_GW_MIX["MID"]
    want16 = w["old"] * (a_o + b_o * 5.0) + w["v2"] * (a + b * 4.0)
    assert out.loc[3, "proj_gw16"] == pytest.approx(round(want16, 2))
    assert out.loc[4, "proj_gw17"] == 0.0   # blank stays 0


# ── FPL news return dates (live only) ────────────────────────────────────────

NOW = pd.Timestamp("2026-12-17T12:00:00Z")


def test_parse_return_date_formats_and_year_rollover():
    assert v2.parse_return_date("Thigh injury - Expected back 27 Dec", NOW) == pd.Timestamp("2026-12-27", tz="UTC")
    assert v2.parse_return_date("Suspended until 27 Dec", NOW) == pd.Timestamp("2026-12-27", tz="UTC")
    assert v2.parse_return_date("Ankle injury - Expected back 16 Jan", NOW) == pd.Timestamp("2027-01-16", tz="UTC")
    assert v2.parse_return_date("Knee injury - Unknown return date", NOW) is None


def test_news_returns_maps_date_to_gameweek():
    boot = {"events": [{"id": 16, "deadline_time": "2026-12-19T11:00:00Z"},
                       {"id": 17, "deadline_time": "2026-12-26T11:00:00Z"},
                       {"id": 18, "deadline_time": "2026-12-29T18:00:00Z"}],
            "elements": [{"id": 1, "status": "i", "news": "Thigh injury - Expected back 27 Dec", "web_name": "Saka"},
                         {"id": 2, "status": "s", "news": "Suspended until 27 Dec", "web_name": "Murillo"},
                         {"id": 3, "status": "i", "news": "Knee injury - Expected back 18 Dec", "web_name": "Back"},
                         {"id": 4, "status": "a", "news": "", "web_name": "Fit"}]}
    r = v2.news_returns(boot, next_gw=16, now=NOW)
    assert r[1]["return_gw"] == 17 and not r[1]["suspended"]   # deadline 26 Dec >= 27 Dec - 1 day
    assert r[2]["return_gw"] == 17 and r[2]["suspended"]
    assert 3 not in r and 4 not in r                           # back by the next deadline / not flagged


def test_news_return_gw_uses_own_team_match_date():
    """QA B9: back on 27 Dec, but his team's GW17 game is on Boxing Day: he returns in GW18."""
    boot = {"events": [{"id": 16, "deadline_time": "2026-12-19T11:00:00Z"},
                       {"id": 17, "deadline_time": "2026-12-26T11:00:00Z"},
                       {"id": 18, "deadline_time": "2026-12-29T18:00:00Z"}],
            "elements": [{"id": 1, "team": 1, "status": "i", "news": "Thigh injury - Expected back 27 Dec", "web_name": "A"},
                         {"id": 2, "team": 2, "status": "i", "news": "Thigh injury - Expected back 27 Dec", "web_name": "B"}]}
    fx = pd.DataFrame([
        {"event": 16, "team_h": 1, "team_a": 3, "kickoff_time": "2026-12-20T15:00:00Z"},
        {"event": 17, "team_h": 1, "team_a": 4, "kickoff_time": "2026-12-26T15:00:00Z"},   # A misses this one
        {"event": 17, "team_h": 2, "team_a": 5, "kickoff_time": "2026-12-27T16:30:00Z"},   # B is back for it
        {"event": 18, "team_h": 6, "team_a": 1, "kickoff_time": "2026-12-30T20:00:00Z"},
        {"event": 18, "team_h": 2, "team_a": 7, "kickoff_time": "2026-12-30T20:00:00Z"},
    ])
    r = v2.news_returns(boot, next_gw=16, now=NOW, fixtures_df=fx)
    assert r[1]["return_gw"] == 18
    assert r[2]["return_gw"] == 17
    # loan player barred from facing his parent club: FPL's date is that game's date
    boot["elements"] = [{"id": 3, "team": 2, "status": "n", "web_name": "C",
                         "news": "Ineligible to face parent club - Expected back 27 Dec"}]
    assert v2.news_returns(boot, next_gw=16, now=NOW, fixtures_df=fx)[3]["return_gw"] == 18


def test_return_ramp():
    inj = {"return_gw": 17, "suspended": False}
    assert [v2.return_ramp(inj, k) for k in (16, 17, 18, 19)] == [0.0, 0.5, 0.75, 1.0]
    sus = {"return_gw": 17, "suspended": True}
    assert [v2.return_ramp(sus, k) for k in (16, 17)] == [0.0, 1.0]


# ── Defensive contributions (Phase 2 item 4, behind DC_MODEL = "count") ──────

def test_nb_tail_matches_scipy_and_poisson():
    from scipy.stats import nbinom, poisson
    got = v2._nb_tail(np.array([10, 12]), np.array([8.0, 9.0]), np.array([16.0, None], dtype=object))
    assert got[0] == pytest.approx(nbinom.sf(9, 16.0, 16.0 / (16.0 + 8.0)))
    assert got[1] == pytest.approx(poisson.sf(11, 9.0))


def test_dc_chances_threshold_minutes_and_opponent():
    """The chance rises with the rate, is lower for a sub, zero for keepers, and an opponent that
    makes teams defend more raises it."""
    fixtures = pd.DataFrame({"id": [1, 2], "team_h": [1, 3], "team_a": [2, 4]})
    data = types.SimpleNamespace(fixtures=fixtures)
    rows = pd.DataFrame({"player_id": [10, 11, 12, 13], "fixture": [1, 1, 1, 2], "was_home": [True, True, True, True],
                         "pos": ["DEF", "DEF", "GKP", "MID"], "dc90": [9.0, 6.0, 9.0, 11.0]})
    old = (v2.DC_OPP, v2.dc_opp_factors)
    try:
        v2.DC_OPP = None
        r = v2.dc_chances(rows, data, None)
        assert r.loc[0, "dc_rate"] > r.loc[1, "dc_rate"] > 0
        assert r.loc[0, "dc_rate_sub"] < r.loc[0, "dc_rate"]
        assert r.loc[2, "dc_rate"] == 0 and r.loc[2, "dc_rate_sub"] == 0
        v2.DC_OPP = "team"
        v2.dc_opp_factors = lambda d, b: {"cbit": {2: 1.3}, "cbirt": {}, "home_cbit": {True: 1.0}, "home_cbirt": {True: 1.0}}
        r2 = v2.dc_chances(rows, data, None)
        assert r2.loc[0, "dc_rate"] > r.loc[0, "dc_rate"]          # opponent 2 makes defenders defend more
        assert r2.loc[3, "dc_rate"] == pytest.approx(r.loc[3, "dc_rate"])
    finally:
        v2.DC_OPP, v2.dc_opp_factors = old


def test_expected_points_dc_counts_sub_minutes():
    r = pd.DataFrame({"pos": ["DEF"], "p_app": [1.0], "p_60": [0.5], "p_start": [0.5], "lam_for": [1.3],
                      "lam_against": [1.3], "share_xg": [0.05], "share_xa": [0.05], "bonus_rate": [0.1],
                      "yc90": [0.1], "rc90": [0.0], "save_ratio": [0.0], "dc_rate": [0.4], "dc_rate_sub": [0.1]})
    out = v2.expected_points(r)
    assert out.loc[0, "pts_dc"] == pytest.approx(2 * (0.5 * 0.4 + 0.5 * 0.1))
