"""Fixture Planner presets by FPL's club codes, and the swing (I-FP-1/2)."""
from conftest import goto
from pathlib import Path

import pandas as pd
import pytest

from fpl_phase2_fixtures import PROMOTED_CLUB_CODES, fixture_swing, team_presets

# bootstrap-static "teams" for 2026/27: (id, code, name)
TEAMS_2026_27 = [(1, 3, "Arsenal"), (2, 7, "Aston Villa"), (3, 91, "Bournemouth"), (4, 94, "Brentford"),
                 (5, 36, "Brighton"), (6, 8, "Chelsea"), (7, 9, "Coventry City"), (8, 31, "Crystal Palace"),
                 (9, 11, "Everton"), (10, 54, "Fulham"), (11, 88, "Hull City"), (12, 40, "Ipswich Town"),
                 (13, 2, "Leeds"), (14, 14, "Liverpool"), (15, 43, "Man City"), (16, 1, "Man Utd"),
                 (17, 4, "Newcastle"), (18, 17, "Nott'm Forest"), (19, 6, "Spurs"), (20, 56, "Sunderland")]
TEAMS = [{"id": i, "code": c, "name": n} for i, c, n in TEAMS_2026_27]


def test_top_6_is_the_same_six_clubs():
    names = {t["id"]: t["name"] for t in TEAMS}
    top6 = team_presets(TEAMS)["Top 6"]
    assert len(top6) == 6
    assert {names[i] for i in top6} == {"Arsenal", "Chelsea", "Liverpool", "Man City", "Man Utd", "Spurs"}


def test_promoted_are_this_seasons_new_clubs():
    names = {t["id"]: t["name"] for t in TEAMS}
    assert {names[i] for i in team_presets(TEAMS)["Promoted"]} == {"Coventry City", "Hull City", "Ipswich Town"}


def test_promoted_constant_matches_last_seasons_teams_when_the_analysis_cache_has_them():
    """PROMOTED_CLUB_CODES must be updated each season: this season's clubs not in last season's."""
    last = Path(__file__).resolve().parents[1] / "analysis" / "cache" / "vaastav_2025-26" / "teams.csv"
    if not last.exists():
        pytest.skip("last season's teams.csv is only in the local analysis cache")
    new = {t["code"] for t in TEAMS} - set(pd.read_csv(last)["code"])
    assert new == set(PROMOTED_CLUB_CODES)


@pytest.mark.smoke
def test_fixture_planner_presets_track_6_and_3_teams():
    from streamlit.testing.v1 import AppTest

    from conftest import ROOT, TEAM_ID
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    goto(at, "Fixture Planner")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert not [m for m in at.multiselect if m.label == "Filter by position"]       # removed: it did nothing
    for preset, n in (("Top 6", 6), ("Promoted", 3)):
        next(s for s in at.selectbox if s.label == "Team preset").set_value(preset)
        at.run()
        assert not at.exception, [str(e.value) for e in at.exception]
        grid = next(str(m.value) for m in at.markdown if "class='fl-fx'" in str(m.value))   # the fixture grid
        tracked = grid.count("<th scope='row'>")                                         # a row per team
        assert tracked == n, (preset, tracked)
    text = " ".join(str(m.value) for m in at.markdown)
    assert "below 0 = easier later" in text


def test_swing_is_later_fixtures_minus_the_first_two():
    assert fixture_swing([2.0, 2.0, 3.0, 4.0, 4.0]) == pytest.approx(2.0)      # getting harder
    assert fixture_swing([4.0, 5.0, 3.0, 2.0, 2.0]) == pytest.approx(-2.5)     # getting easier
    assert fixture_swing([3.0]) == 0.0
    rows = {"A": [2.0, 2.0, 2.0, 4.0, 4.0], "B": [4.0, 4.0, 3.0, 2.0, 2.0], "C": [3.0, 3.0, 3.0, 3.0, 3.0]}
    easier_first = sorted(rows, key=lambda t: fixture_swing(rows[t]))
    assert easier_first == ["B", "C", "A"]
