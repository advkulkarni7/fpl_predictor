"""The next-GW per-position mix keeps existing columns and adds the weekly projections."""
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
    f = v2.NEXT_GW_MIX["FWD"]
    assert out.loc[4, "expected_pts"] == pytest.approx(f.get("v2", 0) * 5.0 + f.get("ppg90", 0) * 10.0)   # FWD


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
    assert o.loc[2, "proj_total"] == pytest.approx(o.loc[2, "proj_gw16"] + round(2.0 * v2.HORIZON_SCALE[2], 2))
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
    a, b = v2.TO_ACTUAL["DEF"]["v2"]
    # a 50% player predicted 2.0 (i.e. 4.0 if fit) -> 0.5 * (a + b * 4.0)
    y = v2.to_actual([2.0], "DEF", "v2", active=[True], chance=[0.5])
    assert y[0] == pytest.approx(0.5 * (a + b * 4.0))


def test_forwards_v2_rescale_lifts_the_top_end():
    """Phase 2 item 6: forwards' v2 gets extra slope above the kink; the mix is 90% v2 + 10% per-90."""
    a, b, k, d = v2.TO_ACTUAL["FWD"]["v2"]
    lo = v2.to_actual([k - 1.0], "FWD", "v2", active=[True], chance=[1.0])[0]
    hi = v2.to_actual([k + 1.0], "FWD", "v2", active=[True], chance=[1.0])[0]
    assert lo == pytest.approx(a + b * (k - 1.0))
    assert hi == pytest.approx(a + b * (k + 1.0) + d)
    assert v2.NEXT_GW_MIX["FWD"] == {"v2": 0.9, "ppg90": 0.1}


def test_to_actual_inactive_players_keep_raw_value():
    assert v2.to_actual([1.3], "GKP", "v2", active=[False], chance=[1.0])[0] == pytest.approx(1.3)


def test_weeks_after_next_use_the_same_scale():
    pred, proj, ppg90 = frames()
    pred["roll3_mins"] = 90.0
    pred["chance_of_playing"] = 100
    out = v2.apply_next_gw_mix(pred, proj, ppg90, next_gw=16).set_index("player_id")
    a, b = v2.TO_ACTUAL["MID"]["v2"]
    assert out.loc[3, "proj_gw17"] == pytest.approx(round((a + b * 3.0) * v2.HORIZON_SCALE[2], 2))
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
    assert r[3]["return_gw"] == 16                             # back for the next GW: he keeps his date (audit F05)
    assert 4 not in r                                          # not flagged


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
    # a loan player barred from facing his parent club, when nothing says which club that is: the date is the day he's
    # back, at full chance as after a ban (audit F14; the club known: tests/test_audit_fix1.py)
    boot["elements"] = [{"id": 3, "team": 2, "status": "n", "web_name": "C",
                         "news": "Ineligible to face parent club - Expected back 27 Dec"}]
    r = v2.news_returns(boot, next_gw=16, now=NOW, fixtures_df=fx)
    assert r[3]["return_gw"] == 17 and r[3]["suspended"]


def test_return_ramp():
    inj = {"return_gw": 17, "suspended": False}
    assert [v2.return_ramp(inj, k) for k in (16, 17, 18, 19)] == [0.0, 0.5, 0.75, 1.0]
    sus = {"return_gw": 17, "suspended": True}
    assert [v2.return_ramp(sus, k) for k in (16, 17)] == [0.0, 1.0]


def test_to_actual_optional_top_end_kink():
    """A 4-value rescale adds slope d above prediction k; 2 values behave as before."""
    x = np.array([1.0, 3.0, 5.0])
    one, act = np.ones(3), np.ones(3, dtype=bool)
    saved = v2.TO_ACTUAL["FWD"]["v2"]
    try:
        v2.TO_ACTUAL["FWD"]["v2"] = (0.1, 0.9)
        plain = v2.to_actual(x, "FWD", "v2", act, one)
        assert np.allclose(plain, 0.1 + 0.9 * x)
        v2.TO_ACTUAL["FWD"]["v2"] = (0.1, 0.9, 3.0, 0.5)
        kinked = v2.to_actual(x, "FWD", "v2", act, one)
        assert np.allclose(kinked, plain + 0.5 * np.maximum(0, x - 3.0))
    finally:
        v2.TO_ACTUAL["FWD"]["v2"] = saved


def test_weeks_ahead_are_scaled_down_by_distance():
    """Wrap-up 1.3: week h of the projections gets HORIZON_SCALE[h]; week 1 (GW+1) is untouched."""
    assert all(0.85 < v <= 1.0 for v in v2.HORIZON_SCALE.values())
    pred, proj, ppg90 = frames()
    out = v2.apply_next_gw_mix(pred, proj, ppg90, next_gw=16).set_index("player_id")
    saved = dict(v2.HORIZON_SCALE)
    try:
        v2.HORIZON_SCALE.clear()
        raw = v2.apply_next_gw_mix(pred, proj, ppg90, next_gw=16).set_index("player_id")
    finally:
        v2.HORIZON_SCALE.update(saved)
    assert (out["proj_gw16"] == raw["proj_gw16"]).all()
    assert out.loc[2, "proj_gw17"] == pytest.approx(round(raw.loc[2, "proj_gw17"] * saved[2], 2), abs=0.011)


def test_start_chances_are_carried_to_the_output():
    """Item 8: start_gw{N} from the minutes model goes into the precompute output (empty for a blank)."""
    pred, proj, ppg90 = frames()
    proj["start_gw16"] = [0.9, 0.8, 0.7, 0.6]
    proj["start_gw17"] = [0.9, 0.8, 0.7, np.nan]          # player 4 blanks in GW17
    out = v2.apply_next_gw_mix(pred, proj, ppg90, next_gw=16).set_index("player_id")
    assert out.loc[1, "start_gw16"] == 0.9 and np.isnan(out.loc[4, "start_gw17"])
    assert np.isnan(out.loc[5, "start_gw16"])             # no v2 projection: no start chance shown


# ── Per-90 times the fixtures next GW (audit #11) ─────────────────────────────

@pytest.mark.parametrize("n_fix", [0, 1, 2])
def test_per90_share_follows_the_fixture_count(n_fix):
    """A blank (0) adds no per-90 points, a double (2) twice the single-game amount."""
    pred, proj, ppg90 = frames()
    pred["n_fixtures"] = n_fix
    proj["v2_gw16"] = 0.0 if n_fix == 0 else proj["v2_gw16"]      # v2 itself is 0 in a blank
    out = v2.apply_next_gw_mix(pred, proj, ppg90, next_gw=16).set_index("player_id")
    f = v2.NEXT_GW_MIX["FWD"]
    want = f.get("v2", 0) * (0.0 if n_fix == 0 else 5.0) + f.get("ppg90", 0) * 10.0 * n_fix
    assert out.loc[4, "expected_pts"] == pytest.approx(want)
    if n_fix == 0:
        assert (out.loc[[1, 2, 4], "expected_pts"] == 0).all()   # GK/DEF/FWD blank: nothing left
