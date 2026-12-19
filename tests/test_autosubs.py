"""Bench order and autosubs (transfer_maths): FPL's autosub rules, the exact expected autosub points
checked by enumerating every outcome, the best bench order and the low-start flag."""
import itertools

import numpy as np
import pandas as pd
import pytest

import transfer_maths as tm

D, M, F, G = "Defender", "Midfielder", "Forward", "Goalkeeper"


def test_goalkeeper_only_replaces_goalkeeper():
    xi = [G, D, D, D, M, M, M, M, F, F, F]
    assert tm.autosubs(xi, [True] + [False] * 10, [M, G], [True, True]) == [False, True]
    assert tm.autosubs(xi, [False, True] + [False] * 9, [G], [True]) == [False]


def test_formation_must_stay_legal():
    xi = [G, D, D, D, M, M, M, M, F, F, F]                     # 3-4-3
    absent_def = [False, True] + [False] * 9
    # a midfielder can't replace one of only 3 defenders; the defender behind him can
    assert tm.autosubs(xi, absent_def, [M, D], [True, True]) == [False, True]
    absent_mid = [False] * 4 + [True] + [False] * 6
    assert tm.autosubs(xi, absent_mid, [F], [True]) == [False]           # 4 forwards: not legal
    assert tm.autosubs(xi, absent_mid, [F, D], [True, True]) == [False, True]


def test_bench_order_and_players_who_did_not_play():
    xi = [G, D, D, D, D, M, M, M, M, F, F]                     # 4-4-2
    absent = [False] * 5 + [True] + [False] * 5
    assert tm.autosubs(xi, absent, [F, M], [True, True]) == [True, False]     # first on the bench
    assert tm.autosubs(xi, absent, [F, M], [False, True]) == [False, True]    # he didn't play
    two_out = [False, True] + [False] * 3 + [True] + [False] * 5
    assert tm.autosubs(xi, two_out, [F, M, D], [True, True, True]) == [True, True, False]


def squad(chances: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A 3-4-3 XI and a bench (GK, DEF, MID, FWD), with start chances in start_gw16 (next GW)."""
    rows = [(1, G, 5.0, 0.9), (2, D, 4.0, 0.6), (3, D, 4.0, 0.95), (4, D, 3.5, 0.8),
            (5, M, 6.0, 0.9), (6, M, 5.0, 0.5), (7, M, 4.5, 0.9), (8, M, 4.0, 0.85),
            (9, F, 7.0, 0.95), (10, F, 5.0, 0.7), (11, F, 4.5, 0.9),
            (12, G, 3.0, 0.5), (13, D, 2.5, 0.8), (14, M, 3.0, 0.7), (15, F, 2.0, 0.6)]
    df = pd.DataFrame(rows, columns=["player_id", "position", "expected_pts", "start_gw16"])
    df["proj_gw16"], df["player_name"] = df["expected_pts"], "P" + df["player_id"].astype(str)
    for pid, c in (chances or {}).items():
        df.loc[df.player_id == pid, "start_gw16"] = c
    return df.iloc[:11].reset_index(drop=True), df.iloc[11:].reset_index(drop=True)


def brute_force(xi, bench):
    """Expected autosub points over all 2^15 outcomes, player by player."""
    cx, cb = tm.play_chance(xi).to_numpy(), tm.play_chance(bench).to_numpy()
    pts = bench["expected_pts"].to_numpy() / np.where(cb > 0, cb, 1)
    order = np.argsort([tm.POS.index(p) for p in xi["position"]], kind="stable")
    xi_pos = [xi["position"][i] for i in order]
    total = 0.0
    for out in itertools.product([0, 1], repeat=11):
        w = np.prod([1 - cx[i] if out[k] else cx[i] for k, i in enumerate(order)])
        for plays in itertools.product([0, 1], repeat=len(bench)):
            pw = w * np.prod([cb[j] if s else 1 - cb[j] for j, s in enumerate(plays)])
            on = tm.autosubs(xi_pos, [bool(o) for o in out], bench["position"].tolist(), [bool(s) for s in plays])
            total += pw * sum(pts[j] for j in range(len(on)) if on[j])
    return total


def test_expected_autosub_points_match_enumeration(monkeypatch):
    monkeypatch.setattr(tm, "AUTOSUB_MIN_WEIGHT", 0.0)
    xi, bench = squad()
    bench = bench.iloc[[1, 2, 3, 0]].reset_index(drop=True)      # DEF, MID, FWD, GK
    assert tm.autosub_points(xi, bench) == pytest.approx(brute_force(xi, bench), abs=1e-3)


def test_best_bench_is_the_best_of_every_order():
    # Shaky defenders in a 3-back XI and a shaky forward line: the order matters.
    xi, bench = squad({2: 0.3, 4: 0.3, 10: 0.3, 11: 0.4})
    order, pts = tm.best_bench(xi, bench)
    assert order["position"].tolist()[-1] == G
    every = [tm.autosub_points(xi, bench.iloc[list(p) + [0]].reset_index(drop=True))
             for p in itertools.permutations([1, 2, 3])]
    assert pts == pytest.approx(max(every)) and max(every) > min(every)


def test_xi_total_includes_autosubs():
    xi, bench = squad()
    full = pd.concat([xi, bench], ignore_index=True)
    total, _, _ = tm.xi_total_and_range(full)
    base = tm.lineup(full, "expected_pts")[1]
    assert total == pytest.approx(base + tm.best_bench(tm.lineup(full)[0], bench)[1], abs=0.01)
    assert total > base


def test_low_start_flag():
    xi, _ = squad({9: 0.6})
    rows = {"Captain": xi[xi.player_id == 9].iloc[0], "Vice-captain": xi[xi.player_id == 5].iloc[0]}
    assert tm.low_start_warnings(rows) == ["Captain P9 has a 60% chance to start: a safer pick may score more"]
    assert tm.low_start_warnings({"Captain": xi[xi.player_id == 5].iloc[0], "Vice-captain": None}) == []
