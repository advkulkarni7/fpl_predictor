"""Captain picks with ownership (transfer_maths.captain_picks): safe = the best high-owned scorer,
differential = the best low-owned scorer close enough to the best captain."""
import pandas as pd

import transfer_maths as tm


def xi(rows):
    """rows: (id, xPts, % owned[, start chance])."""
    df = pd.DataFrame([(r[0], r[1], r[2], r[3] if len(r) > 3 else 0.95) for r in rows],
                      columns=["player_id", "expected_pts", "selected_pct", "start_gw16"])
    df["proj_gw16"], df["player_name"] = df["expected_pts"], "P" + df["player_id"].astype(str)
    return df


def ids(picks):
    return {k: (None if v is None else int(v["player_id"])) for k, v in picks.items()}


def test_safe_is_the_best_template_pick_and_differential_the_best_rare_one():
    picks = tm.captain_picks(xi([(1, 6.0, 60), (2, 7.0, 12), (3, 5.9, 4), (4, 5.0, 2), (5, 6.5, 30)]))
    # 7.0 is owned by 12%: neither template nor rare; 6.5 (30%) is the best template pick;
    # 5.9 (4%) is within 80% of 7.0 (5.6), 5.0 is not
    assert ids(picks) == {"safe": 5, "differential": 3}


def test_no_differential_when_none_is_close_enough():
    assert ids(tm.captain_picks(xi([(1, 8.0, 70), (2, 6.0, 5)])))["differential"] is None   # 6.0 < 6.4


def test_safe_falls_back_to_the_top_scorer_when_nobody_is_template():
    assert ids(tm.captain_picks(xi([(1, 6.0, 9), (2, 5.0, 12)]))) == {"safe": 1, "differential": None}


def test_doubtful_and_blank_players_are_left_out():
    picks = tm.captain_picks(xi([(1, 9.0, 80, 0.5), (2, 0.0, 3), (3, 6.0, 40), (4, 5.5, 3)]))
    assert ids(picks) == {"safe": 3, "differential": 4}


def test_without_ownership_data_only_a_safe_pick():
    df = xi([(1, 6.0, 0), (2, 5.0, 0)]).drop(columns="selected_pct")
    assert ids(tm.captain_picks(df)) == {"safe": 1, "differential": None}
