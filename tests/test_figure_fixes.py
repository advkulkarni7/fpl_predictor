"""Step A (20 Dec 2026 overnight): five figures that were wrong or contradicted each other.
Each test fails on the code before the fix."""
import html
import re

import pandas as pd
import pytest

import transfer_maths as tm
import ui_html
from fpl_phase2_fixtures import target_avoid


def _page_text(at) -> str:
    raw = html.unescape(" ".join(str(m.value) for m in at.markdown))
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", raw))


# ── A1: the hits tab's "best free move": each figure beside the move it belongs to ─────────────

def _singles(rows):
    return pd.DataFrame([{"out_id": i, "in_id": 100 + i, "out_name": o, "in_name": n, "cost": 0.0,
                          "gain_next": g1, "gain_5gw": g5, "fits_alone": True}
                         for i, (o, n, g1, g5) in enumerate(rows)])


def test_free_figures_name_the_move_each_belongs_to():
    s = _singles([("Saka", "Palmer", 1.2, 2.0), ("Konsa", "Gabriel", 0.4, 4.3)])
    h = tm.hit_options(s, pd.DataFrame(), free_transfers=1)
    assert (h["free_next"], h["free_next_move"]) == (1.2, "Saka \u2192 Palmer")
    assert (h["free_5gw"], h["free_5gw_move"]) == (4.3, "Konsa \u2192 Gabriel")
    txt = ui_html.free_option_text(h, 1)
    # +1.2 sits with Saka → Palmer and +4.3 with Konsa → Gabriel, never as one move's figures
    assert re.search(r"Saka \u2192 Palmer, \+1\.2 pts next GW", txt), txt
    assert re.search(r"Konsa \u2192 Gabriel, \+4\.3 over 5 GWs", txt), txt


def test_one_free_move_best_on_both_horizons_is_named_once():
    s = _singles([("Saka", "Palmer", 1.2, 4.3), ("Konsa", "Gabriel", 0.4, 2.0)])
    txt = ui_html.free_option_text(tm.hit_options(s, pd.DataFrame(), free_transfers=1), 1)
    assert txt == "your best free move, Saka \u2192 Palmer: +1.2 pts next GW, +4.3 over 5 GWs"
    assert ui_html.free_option_text(tm.hit_options(s, pd.DataFrame(), free_transfers=0), 0) == "doing nothing"


# ── A2: Fixture Planner: a team in Target or Avoid, never both ──────────────────────────────────

def _ranked(diffs):
    return pd.DataFrame({"Team": [f"T{i}" for i in range(len(diffs))], "Next2 Diff": diffs,
                         "Avg Diff": diffs})


@pytest.mark.parametrize("n_teams", [1, 2, 3, 4, 5, 20])
def test_target_and_avoid_never_share_a_team(n_teams):
    ranked = _ranked([1.0 + i * 0.5 for i in range(n_teams)])
    target, avoid = target_avoid(ranked, ["Next2 Diff", "Avg Diff"])
    assert not set(target) & set(avoid)
    assert len(target) == len(avoid) == min(2, n_teams // 2)


def test_three_teams_best_targets_worst_avoids_middle_neither():
    target, avoid = target_avoid(_ranked([3.0, 2.0, 4.0]), ["Next2 Diff", "Avg Diff"])
    assert (target, avoid) == (["T1"], ["T2"])          # T0, the middle team, in neither


def test_many_teams_unchanged_two_easiest_and_two_hardest():
    target, avoid = target_avoid(_ranked([3.0, 2.0, 4.0, 1.5, 5.0, 2.5]), ["Next2 Diff", "Avg Diff"])
    assert (target, avoid) == (["T3", "T1"], ["T4", "T2"])


@pytest.mark.smoke
def test_fixture_planner_promoted_preset_names_each_team_once():
    from streamlit.testing.v1 import AppTest
    from conftest import ROOT, TEAM_ID
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    at.session_state["nav_page_radio"] = "Fixture Planner"
    at.run()
    next(s for s in at.selectbox if s.label == "Team preset").set_value("Promoted")
    for rate in ("Attackers", "Goalkeepers"):
        radio = next(r for r in at.radio if r.label == "Rate fixtures for")
        radio.set_value(next(o for o in radio.options if o.startswith(rate)))
        at.run()
        assert not at.exception, [str(e.value) for e in at.exception]
        text = _page_text(at)
        target = re.search(r"Target now: (.*?) Avoid now:", text).group(1).split(", ")
        avoid = re.search(r"Avoid now: (.*?) Fixtures getting", text).group(1).split(", ")
        assert not set(target) & set(avoid), (rate, target, avoid)
        assert len(target) == len(avoid) == 1, (rate, target, avoid)


# ── A3: the URL always carries the team being shown ─────────────────────────────────────────────

@pytest.mark.smoke
@pytest.mark.parametrize("bad", ["abc", "99999999999"])
def test_url_follows_the_valid_team_after_a_bad_one(bad):
    from streamlit.testing.v1 import AppTest
    from conftest import ROOT, TEAM_ID
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.query_params["team_id"] = bad
    at.run()
    if bad == "abc":        # no readable ID: the entry screen
        at.text_input(key="entry_gate_team_id").input(str(TEAM_ID))
        at.button(key="entry_gate_go").click().run()
    else:                   # a number FPL doesn't know: the error and its retry box
        at.text_input(key="retry_team_id").input(str(TEAM_ID))
        at.button(key="retry_team_go").click().run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.session_state["cfg_team_id"] == TEAM_ID
    assert at.query_params["team_id"] in (str(TEAM_ID), [str(TEAM_ID)])


# ── A4: My Squad's player picker says what it does today ────────────────────────────────────────

@pytest.mark.smoke
def test_my_squad_player_picker_does_not_promise_tapping():
    from streamlit.testing.v1 import AppTest
    from conftest import ROOT, TEAM_ID
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    at.session_state["nav_page_radio"] = "My Squad"
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    picker = at.selectbox(key="squad_player_inspect")
    assert "Tap" not in picker.label and "Pick a player" in picker.label


# ── A5: the XI's points: one figure, rounded once, in the formation table and the ⓘ ──────────────

def test_xi_points_in_the_help_are_rounded_once_and_add_up():
    # XI 51.04 + autosubs 1.54 = 52.58: the old help said 52.6 - 1.5 = 51.1 for an XI the table shows as 51.0
    txt = ui_html.autosub_help_text(1.54, 51.04 + 1.54)
    assert txt.startswith("51.0 from your best XI plus 1.6 expected from autosubs"), txt
    assert ui_html.autosub_help_text(0.04, 0.04).startswith("0.0 from your best XI plus 0.0")   # never -0.0


def test_formation_totals_are_unrounded():
    from test_transfer_maths import base_squad
    sq = base_squad().assign(expected_pts=lambda d: d["expected_pts"] + 0.0037)
    best = tm.formation_totals(sq)[0]["xpts"]
    xi = tm.lineup(sq, "expected_pts")[0]
    assert best == pytest.approx(xi["expected_pts"].sum() + xi["expected_pts"].max(), abs=1e-9)
    assert round(best, 2) != best                    # not cut to two decimals first


@pytest.mark.smoke
def test_my_squad_formation_table_and_xi_help_show_one_figure():
    from streamlit.testing.v1 import AppTest
    from conftest import ROOT, TEAM_ID
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    at.session_state["nav_page_radio"] = "My Squad"
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    raw = html.unescape(" ".join(str(m.value) for m in at.markdown))
    xi_help = re.search(r"([\d.]+) from your best XI plus", raw).group(1)
    forms = next(d.value for d in at.dataframe if "Formation" in d.value.columns)
    best = forms.sort_values("xPts", ascending=False).iloc[0]
    assert f"{float(best['xPts']):.1f}" == xi_help, (best.to_dict(), xi_help)
