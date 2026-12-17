"""Inference features must match the training formulas for the next gameweek."""
import numpy as np
import pandas as pd
import pytest

import fpl_phase1_model as p1


def fake_history(n=7, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "round": np.arange(1, n + 1),
        "total_points": rng.integers(0, 13, n),
        "minutes": rng.choice([0, 25, 70, 90], n),
        "goals_scored": rng.integers(0, 2, n),
        "assists": rng.integers(0, 2, n),
        "clean_sheets": rng.integers(0, 2, n),
        "bonus": rng.integers(0, 4, n),
        "threat": rng.uniform(0, 60, n).round(1),
        "creativity": rng.uniform(0, 60, n).round(1),
        "influence": rng.uniform(0, 60, n).round(1),
        "saves": rng.integers(0, 5, n),
        "yellow_cards": rng.integers(0, 2, n),
        "was_home": rng.integers(0, 2, n).astype(bool),
        "value": 60 + np.cumsum(rng.integers(-1, 2, n)),
    })


def training_features_for_appended_row(h, now_cost):
    """Append a GW n+1 row and compute features exactly as training does."""
    nxt = {c: np.nan for c in h.columns}
    nxt.update(round=h["round"].max() + 1, value=now_cost, was_home=True)
    d = pd.concat([h, pd.DataFrame([nxt])], ignore_index=True)
    f = lambda c: d[c].astype(float)
    ra, ea = p1.rolling_avg, p1.ewm_avg
    out = {
        "roll3_pts": ra(f("total_points"), 3), "roll5_pts": ra(f("total_points"), 5),
        "roll3_mins": ra(f("minutes"), 3), "roll3_goals": ra(f("goals_scored"), 3),
        "roll3_assists": ra(f("assists"), 3), "roll3_clean": ra(f("clean_sheets"), 3),
        "roll3_bonus": ra(f("bonus"), 3), "roll3_threat": ra(f("threat"), 3),
        "roll3_creativity": ra(f("creativity"), 3), "roll3_influence": ra(f("influence"), 3),
        "roll3_saves": ra(f("saves"), 3), "roll3_yellows": ra(f("yellow_cards"), 3),
        "ewm3_pts": ea(f("total_points"), 3), "ewm5_pts": ea(f("total_points"), 5),
        "ewm3_mins": ea(f("minutes"), 3), "ewm3_goals": ea(f("goals_scored"), 3),
        "ewm3_assists": ea(f("assists"), 3), "ewm3_threat": ea(f("threat"), 3),
        "ewm3_creativity": ea(f("creativity"), 3),
        "games_played": (f("minutes") > 0).astype(int).shift(1).rolling(5, min_periods=1).sum(),
        "home_ratio": f("was_home").shift(1).rolling(5, min_periods=1).mean(),
        "price_change": f("value").diff(),
    }
    mr = f("minutes").shift(1).rolling(3, min_periods=1).mean()
    pr = f("total_points").shift(1).rolling(3, min_periods=1).mean()
    out["pts_per_90"] = pd.Series(np.where(mr > 0, pr / mr * 90, 0.0))
    return {k: float(v.iloc[-1]) for k, v in out.items()}


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_next_gw_features_match_training_formulas(seed):
    h = fake_history(seed=seed)
    now_cost = float(h["value"].iloc[-1] + 1)
    got = p1.next_gw_form_features(h, now_cost=now_cost)
    want = training_features_for_appended_row(h, now_cost)
    for k, v in want.items():
        assert got[k] == pytest.approx(v, abs=1e-9), k


def test_next_gw_features_include_the_latest_match():
    h = fake_history()
    h.loc[h.index[-1], "total_points"] = 20  # a haul in the most recent GW
    assert p1.next_gw_form_features(h)["roll3_pts"] == pytest.approx(h["total_points"].tail(3).mean())


def test_opponent_strength_map_has_int_keys():
    m = p1.build_opponent_strength_map(pd.DataFrame({"opponent_team": [3, 3, 7], "goals_scored": [0, 2, 1]}))
    assert m.get(3) == 1.0 and m.get(7) == 1.0
