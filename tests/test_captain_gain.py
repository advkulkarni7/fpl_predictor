"""The captain's line (Home, My Squad, the AI Analyst): the points the armband on the pick is expected to gain over
the next best, from the projections the pitch shows, not the gap between captain scores (tm.captain_gain,
ui_html.captain_gain_text). Each test fails on the code before (the line was the captain-score gap)."""
import pandas as pd

import transfer_maths as tm
from ui_html import CAPTAIN_SCORE_HELP, PROJECTED_POINTS_HELP, captain_gain_text


def _xi(pts: list[float], cap_ev: list[float] | None) -> pd.DataFrame:
    df = pd.DataFrame({"player_name": ["Haaland", "Gabriel", "Wirtz"][:len(pts)], "expected_pts": pts})
    return df.assign(captain_ev=cap_ev) if cap_ev is not None else df


def test_the_captain_gains_his_projection_less_the_next_bests():
    """Haaland 6.04 and Gabriel 4.72 (shown 6.0 and 4.7); captain scores 12.9 and 10.2 (a 2.7 gap). Captained, his
    points count twice and Gabriel's once: about 1.3 more, not 2.7."""
    xi = _xi([6.04, 4.72, 4.3], [12.9, 10.2, 9.0])
    assert tm.captain_gain(xi) == ("Gabriel", 1.3, 1.3, "Cap EV")
    text, help_txt = captain_gain_text(tm.captain_gain(xi))
    assert text == "about 1.3 pts more than Gabriel as captain"
    assert help_txt == CAPTAIN_SCORE_HELP and "captain score" in help_txt and "expected points difference" in help_txt


def test_a_triple_captain_gains_twice_the_difference():
    xi = _xi([6.04, 4.72, 4.3], [12.9, 10.2, 9.0])
    assert tm.captain_gain(xi, mult=3) == ("Gabriel", 2.6, 1.3, "Cap EV")
    assert captain_gain_text(tm.captain_gain(xi, mult=3), 3)[0] == "about 2.6 pts more than Gabriel as Triple Captain"


def test_a_captain_the_ceiling_bonus_puts_first_is_explained_in_words():
    """Haaland is picked on the captain score (his wider range) though Gabriel projects 0.2 more: no points figure."""
    xi = _xi([5.9, 6.1, 4.3], [13.6, 12.8, 9.0])
    assert tm.captain_gain(xi) == ("Gabriel", -0.2, -0.2, "Cap EV")
    assert captain_gain_text(tm.captain_gain(xi))[0] == "picked for his higher ceiling; Gabriel projects 0.2 more"
    # level on the projections as shown: no figure either
    level = _xi([6.04, 5.96, 4.3], [12.9, 12.0, 9.0])
    assert captain_gain_text(tm.captain_gain(level))[0] == "about level with Gabriel as captain"
    # without a captain score the pick is on projected points, and the help says so
    no_ev = _xi([6.04, 4.72, 4.3], None)
    assert captain_gain_text(tm.captain_gain(no_ev)) == ("about 1.3 pts more than Gabriel as captain",
                                                         PROJECTED_POINTS_HELP)
    assert tm.captain_gain(xi.head(1)) is None and captain_gain_text(None) == ("", "")
