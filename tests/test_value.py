"""Value picks: one measure, 5-GW projected points per £m, likely starters only
(transfer_maths.add_value_columns), also behind the differentials."""
import numpy as np
import pandas as pd

import transfer_maths as tm
from fpl_phase3_constraints import get_differential_picks


def pool():
    """Next GW 16 (expected_pts = proj_gw16), weeks 16-20; start_gw16-20."""
    rows = [
        # id, price, weekly points, start chance
        (1, 10.0, [6, 6, 6, 6, 6], 0.95),   # premium starter: 30 pts, 3.0/£m
        (2, 5.0, [4, 4, 4, 4, 4], 0.90),    # budget starter: 20 pts, 4.0/£m (best value)
        (3, 4.0, [2, 3, 3, 3, 3], 0.20),    # cheap bench player: 14 pts, 3.5/£m, rarely starts
        (4, 6.0, [5, 0, 5, 5, 5], 0.80),    # blank in week 2: 20 pts, 3.33/£m
    ]
    out = []
    for pid, price, pts, start in rows:
        r = {"player_id": pid, "player_name": f"P{pid}", "position": "Midfielder", "team_name": f"C{pid}",
             "price": price, "expected_pts": pts[0], "combined_score": 1.0}
        for k, g in enumerate(range(16, 21)):
            r[f"proj_gw{g}"] = pts[k]
            r[f"start_gw{g}"] = start
        out.append(r)
    return pd.DataFrame(out)


def test_value_is_five_gw_points_per_million():
    d = tm.add_value_columns(pool()).set_index("player_id")
    assert np.allclose(d["pts_5gw"], [30, 20, 14, 20])
    assert np.allclose(d["value_5gw"], [3.0, 4.0, 3.5, 20 / 6], atol=1e-3)
    assert np.allclose(d["start_5gw"], [0.95, 0.90, 0.20, 0.80])


def test_rare_starters_are_not_likely_starters():
    d = tm.add_value_columns(pool()).set_index("player_id")
    assert list(d["likely_starter"]) == [True, True, False, True]
    best = d[d["likely_starter"]].sort_values("value_5gw", ascending=False).index[0]
    assert best == 2, "the budget starter tops the value list, not the cheap bench player"


def test_unknown_start_chance_does_not_hide_a_player():
    d = tm.add_value_columns(pool().drop(columns=[f"start_gw{g}" for g in range(16, 21)]))
    assert d["likely_starter"].all()


def test_differentials_rank_on_five_gw_points_and_skip_rare_starters():
    d = tm.add_value_columns(pool())
    boot = {"elements": [{"id": i, "selected_by_percent": "2.0"} for i in (1, 2, 3, 4)]}
    out = get_differential_picks(d, boot, top_n=4)
    assert "P3" not in set(out["player_name"])
    assert out.iloc[0]["player_name"] == "P1"   # most 5-GW points at equal ownership
