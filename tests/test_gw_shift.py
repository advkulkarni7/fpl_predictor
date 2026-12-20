"""After a deadline, before the next precompute run, advice must target the live next GW
(transfer_maths.shift_to_next_gw)."""
import numpy as np
import pandas as pd

import transfer_maths as tm


def data_files(first_week=16, weeks=8):
    """Three players as the data files hold them: expected_pts = proj_gw{first_week}."""
    df = pd.DataFrame({"player_id": [1, 2, 3], "position": ["Midfielder"] * 3,
                       "expected_pts": [4.0, 2.0, 0.0], "pts_low": [1.0, 0.5, 0.0], "pts_high": [9.0, 5.0, 0.0]})
    for i, g in enumerate(range(first_week, first_week + weeks)):
        df[f"proj_gw{g}"] = df["expected_pts"] if i == 0 else [5.0 + i, 3.0, 2.0]
        df[f"start_gw{g}"] = [0.9, 0.5, 0.0 if i == 0 else 0.6]
    return df


def test_files_for_the_started_week_shift_to_the_live_next_gw():
    df, shifted = tm.shift_to_next_gw(data_files(16), 17)
    assert shifted
    assert np.allclose(df["expected_pts"], [6.0, 3.0, 2.0])            # = proj_gw17
    assert "proj_gw16" not in df.columns and "start_gw16" not in df.columns
    assert tm.point_columns(df) == ["expected_pts", "proj_gw18", "proj_gw19", "proj_gw20", "proj_gw21", "proj_gw22"]
    # range scaled by the same ratio: 6/4 for player 1, 3/2 for player 2
    assert np.allclose(df.loc[0, ["pts_low", "pts_high"]], [1.5, 13.5])
    assert np.allclose(df.loc[1, ["pts_low", "pts_high"]], [0.75, 7.5])
    # player 3 was at 0 (ruled out): the median ratio of the others gives him a range
    assert df.loc[2, "pts_low"] < 2.0 < df.loc[2, "pts_high"]
    assert np.allclose(df["captain_ev"], 2 * df["expected_pts"] + 0.15 * (df["pts_high"] - df["pts_low"]), atol=0.01)


def test_up_to_date_files_are_left_alone():
    raw = data_files(16)
    df, shifted = tm.shift_to_next_gw(raw, 16)
    assert not shifted and df is raw


def test_no_projection_for_the_live_week_leaves_the_files_alone():
    raw = data_files(16, weeks=1)
    df, shifted = tm.shift_to_next_gw(raw, 17)
    assert not shifted and df is raw
