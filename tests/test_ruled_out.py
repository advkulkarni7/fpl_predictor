"""A ruled-out player (expected_pts 0) must not start, captain or vice on My Squad even though the old
model still gives him points; My Squad's XI is transfer_maths.pick_xi, the same maths as everywhere."""
import transfer_maths as tm
from test_transfer_maths import base_squad


def squad_with_ruled_out_star():
    sq = base_squad().assign(combined_score=1.0, predicted_pts=1.0, is_blank_next_gw=False,
                             p_plays_full=0.9, captain_ev=lambda d: 2 * d["expected_pts"])
    star = sq.loc[sq["expected_pts"].idxmax(), "player_id"]
    # injured: v2 says 0, the old model (predicted_pts) still says 9
    sq.loc[sq["player_id"] == star, ["expected_pts", "predicted_pts", "captain_ev", "p_plays_full"]] = [0.0, 9.0, 0.0, 0.0]
    return sq, star


def test_ruled_out_player_is_benched_and_not_captain_or_vice():
    sq, star = squad_with_ruled_out_star()
    r = tm.pick_xi(sq)
    assert star not in set(r["starting_xi"]["player_id"])
    assert int(r["captain"]["player_id"]) != star
    assert int(r["vice_captain"]["player_id"]) != star


def test_pick_xi_is_lineup():
    sq, _ = squad_with_ruled_out_star()
    r = tm.pick_xi(sq)
    xi, total = tm.lineup(sq, "expected_pts")
    assert set(r["starting_xi"]["player_id"]) == set(xi["player_id"]) and r["total_xpts"] == total
    assert len(r["bench"]) == 4 and r["bench"].iloc[-1]["position"] == "Goalkeeper"
    assert r["formation"].count("-") == 2


def test_one_vice_captain_best_of_the_rest_by_xpts_times_reliability():
    sq, _ = squad_with_ruled_out_star()
    sq.loc[sq["player_name"] == "P9", "p_plays_full"] = 0.2     # next-best xPts after the captain (P8), rarely the full game
    r = tm.pick_xi(sq)
    xi = r["starting_xi"]
    rest = xi[xi["player_id"] != r["captain"]["player_id"]]
    best = rest.loc[(rest["expected_pts"] * tm.reliability(rest)).idxmax()]
    assert r["vice_captain"]["player_id"] == best["player_id"]
    assert r["captain"]["player_name"] == "P8" and r["vice_captain"]["player_name"] != "P9"
