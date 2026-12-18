"""Position-aware fixture difficulty (audit #19): goalkeepers and defenders are rated on the opponent's
attack, midfielders and forwards on its defence."""
import pandas as pd
import pytest

import fpl_phase2_fixtures as p2

TEAMS = [(1, "Attackers FC"), (2, "Wall United"), (3, "Leaky Town"), (4, "Blunt City")]


def boot():
    return {"teams": [{"id": i, "name": n, "short_name": n[:3].upper()} for i, n in TEAMS]}


def history():
    """Each team plays the other three, home and away, over 6 rounds. Goals a team scores in a match
    = its attack x the opponent's leakiness: Attackers FC attack 3, Wall United concede nothing, Leaky
    Town concede twice as much as most, Blunt City never score."""
    attack = {1: 3, 2: 1, 3: 1, 4: 0}
    leak = {1: 1, 2: 0, 3: 2, 4: 1}
    pairs = [(1, 2), (3, 4), (1, 3), (2, 4), (1, 4), (2, 3), (2, 1), (4, 3), (3, 1), (4, 2), (4, 1), (3, 2)]
    rows, fid = [], 1
    for k, (h, a) in enumerate(pairs):
        rnd = k // 2 + 1
        for team, opp, home in [(h, a, 1), (a, h, 0)]:
            conceded = attack[opp] * leak[team]
            rows.append({"team_name": dict(TEAMS)[team], "round": rnd, "fixture": fid, "was_home": home,
                         "goals_conceded": conceded, "expected_goals_conceded": float(conceded),
                         "minutes": 90})
        fid += 1
    return pd.DataFrame(rows)


def test_attack_and_defence_ratings_point_the_right_way():
    d = p2.build_custom_difficulty(history(), boot())
    for venue in ("home", "away"):
        # defence (what attackers face): Wall United hardest, Leaky Town easiest
        assert d[2][venue] > d[1][venue] > d[3][venue]
        # attack (what GK/DEF face): Attackers FC hardest, Blunt City easiest
        assert d[1][f"{venue}_att"] > d[2][f"{venue}_att"] > d[4][f"{venue}_att"]


def test_fixture_difficulty_uses_the_opponents_venue_and_side():
    custom = {2: {"home": 5.0, "away": 4.0, "home_att": 1.5, "away_att": 1.0}}
    b = p2.CUSTOM_DIFFICULTY_BLEND
    # team at home: opponent 2 plays away -> its away defence / away attack
    assert p2.fixture_difficulty(custom, 2, True, 3.0, for_defence=False) == pytest.approx(b * 4.0 + (1 - b) * 3.0)
    assert p2.fixture_difficulty(custom, 2, True, 3.0, for_defence=True) == pytest.approx(b * 1.0 + (1 - b) * 3.0)
    assert p2.fixture_difficulty(custom, 2, False, 3.0, for_defence=True) == pytest.approx(b * 1.5 + (1 - b) * 3.0)
    assert p2.fixture_difficulty(custom, 9, True, 2.0, for_defence=True) == 2.0     # no rating: FPL's


def test_players_get_their_positions_difficulty():
    fx = pd.DataFrame({"event": [7, 7], "team_h": [3, 2], "team_a": [1, 4],
                       "team_h_difficulty": [3, 3], "team_a_difficulty": [3, 3]})
    d = p2.build_custom_difficulty(history(), boot())
    run = p2.build_fixture_run({"teams": [{"id": i, "name": n} for i, n in TEAMS]}, fx, 6, d, gw_lookahead=1)
    leaky = run[run.team_id == 3].iloc[0]          # Leaky Town at home to Attackers FC
    assert leaky["difficulty_def"] > leaky["difficulty"], "their defenders face the league's best attack"
    pred = pd.DataFrame({"player_id": [1, 2], "team_id": [3, 3], "position": ["Defender", "Forward"],
                         "expected_pts": [3.0, 3.0], "predicted_pts": [3.0, 3.0], "price": [5.0, 5.0]})
    out = p2.build_player_fixture_scores(pred, run, 6, {}, {}, gw_lookahead=1).set_index("player_id")
    assert out.loc[1, "gw7_difficulty"] == leaky["difficulty_def"]      # defender: Attackers FC's attack
    assert out.loc[2, "gw7_difficulty"] == leaky["difficulty"]          # forward: Attackers FC's defence
    assert out.loc[1, "avg_difficulty"] > out.loc[2, "avg_difficulty"]
    assert not any(c.endswith("_def") for c in out.columns)
