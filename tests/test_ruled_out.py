"""A ruled-out player (expected_pts 0) must not start or captain on My Squad because the old model
still gives him points (fpl_phase4_optimizer._xpts_base)."""
import fpl_phase4_optimizer as p4
import transfer_maths as tm
from test_transfer_maths import base_squad


def squad_with_ruled_out_star():
    sq = base_squad().assign(combined_score=1.0, predicted_pts=1.0, is_blank_next_gw=False,
                             p_plays_full=0.9, captain_ev=lambda d: 2 * d["expected_pts"])
    star = sq.loc[sq["expected_pts"].idxmax(), "player_id"]
    # injured: v2 says 0, the old model (predicted_pts) still says 9
    sq.loc[sq["player_id"] == star, ["expected_pts", "predicted_pts", "captain_ev", "p_plays_full"]] = [0.0, 9.0, 0.0, 0.0]
    return sq, star


def test_xpts_base_keeps_zero():
    assert p4._xpts_base({"expected_pts": 0.0, "predicted_pts": 3.4}) == 0.0
    assert p4._xpts_base({"expected_pts": float("nan"), "predicted_pts": 3.4}) == 3.4
    assert p4._xpts_base({"predicted_pts": 2.0}) == 2.0


def test_ruled_out_player_is_benched_and_not_captain_or_vice():
    sq, star = squad_with_ruled_out_star()
    r = p4.optimize_xi_ilp(sq)
    assert star not in set(r["starting_xi"]["player_id"])
    assert int(r["captain"]["player_id"]) != star
    assert int(r["vice_captain"]["player_id"]) != star


def test_my_squad_xi_scores_the_same_as_transfer_maths():
    sq, _ = squad_with_ruled_out_star()
    ilp = p4.optimize_xi_ilp(sq)["starting_xi"]
    xi, _ = tm.lineup(sq, "expected_pts")
    # equal-points formations can tie, so compare XI points, not names
    assert abs(float(ilp["expected_pts"].sum()) - float(xi["expected_pts"].sum())) < 1e-9
