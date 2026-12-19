"""Season Tracker "Last 5 vs the 5 before" from FPL's own per-GW history, finished GWs only (I-ST-1)."""
import pytest

from fpl_phase3_constraints import last_vs_prior


def rows(n_gws: int, live: bool = True) -> list[dict]:
    """GW g scores 40 + g, pays a 4-pt hit in even GWs, leaves g points on the bench; overall rank
    falls by 10,000 a GW from 1,000,000. With live, one more GW in progress (0 points, no rank)."""
    out = [{"event": g, "points": 40 + g, "event_transfers_cost": 4 if g % 2 == 0 else 0,
            "points_on_bench": g, "overall_rank": 1_000_000 - 10_000 * g} for g in range(1, n_gws + 1)]
    if live:
        out.append({"event": n_gws + 1, "points": 0, "event_transfers_cost": 8, "points_on_bench": 0,
                    "overall_rank": None})
    return out


def test_only_finished_gws_count():
    p = last_vs_prior(rows(15), last_finished=15)
    assert p["last"]["gws"] == (11, 15) and p["prior"]["gws"] == (6, 10)     # GW16 (in progress) left out


def test_averages_hits_bench_and_rank_on_a_fixed_history():
    p = last_vs_prior(rows(15), last_finished=15)
    last, prior = p["last"], p["prior"]
    assert last["avg_points"] == pytest.approx(53.0)                 # (51 + … + 55) / 5
    assert prior["avg_points"] == pytest.approx(48.0)
    assert last["hits"] == 8 and prior["hits"] == 12                 # GW12, 14 / GW6, 8, 10
    assert last["avg_bench"] == pytest.approx(13.0) and prior["avg_bench"] == pytest.approx(8.0)
    assert last["rank_start"] == 900_000 and last["rank_end"] == 850_000 and last["rank_change"] == 50_000


def test_unordered_rows_and_too_few_gws():
    assert last_vs_prior(list(reversed(rows(12))), last_finished=12)["last"]["gws"] == (8, 12)
    assert last_vs_prior(rows(9), last_finished=9) is None
    p = last_vs_prior(rows(10, live=False), last_finished=10)
    assert p["prior"]["rank_start"] is None and p["prior"]["rank_change"] is None   # no GW before GW1


@pytest.mark.smoke
def test_season_tracker_shows_real_results_not_fixture_difficulty():
    from streamlit.testing.v1 import AppTest

    from conftest import ROOT, TEAM_ID
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    at.session_state["nav_page_radio"] = "Season Tracker"
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    text = " ".join(str(m.value) for m in at.markdown)
    assert "What worked" not in text and "Avg Fixture Difficulty" not in text
    table = next((f.value for f in at.dataframe if "Avg points" in f.value.columns), None)
    assert table is not None and list(table.columns) == ["Period", "Avg points", "Hits", "Avg on bench",
                                                         "Overall rank", "Rank change"]
    assert len(table) == 2
