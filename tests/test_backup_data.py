"""Backup-model data: when model v2 fails (and the last good data is over 24 h old) precompute writes
the old model's files with no v2 columns. Weekly projections are filled from the backup's next-GW
points, and every page must work on such files without acting on the chip plan."""
import json
import re
import shutil

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import precompute
from conftest import ROOT, TEAM_ID, goto


def test_backup_weeks_follow_fixtures():
    df = pd.DataFrame({"player_id": [1, 2, 3], "expected_pts": [4.0, 4.0, 4.0],
                       "gw16_opponent": ["ARS", "ARS", "ARS"], "gw16_difficulty": [3, 3, 3],
                       "gw17_opponent": ["BLANK", "CHE & LIV", "MCI"], "gw17_difficulty": [3, 3, 5]})
    out = precompute.fill_backup_weeks(df, 16)
    assert list(out["proj_gw16"]) == [4.0, 4.0, 4.0], "week 1 is the backup's next-GW points"
    blank, double, hard = out["proj_gw17"]
    assert blank == 0.0 and double > 7.0 and hard < 4.0
    assert "proj_total" in out and not any(c.startswith("start_gw") for c in out.columns)


def test_no_fill_without_next_gw_fixture_columns():
    df = pd.DataFrame({"player_id": [1], "expected_pts": [4.0], "gw17_opponent": ["ARS"]})
    assert "proj_gw17" not in precompute.fill_backup_weeks(df, 16).columns


def backup_files(tmp_path):
    """A copy of data/ as a failed-v2 run writes it: old model values, no v2 columns, weeks filled."""
    d = tmp_path / "data"
    shutil.copytree(ROOT / "data", d)
    meta = json.loads((d / "pipeline_meta.json").read_text())
    for f in ["fpl_predictions.csv", "player_fixture_scores.csv"]:
        df = pd.read_csv(d / f)
        if "xpts_old" in df.columns:
            df["expected_pts"] = df["xpts_old"]
        df["captain_ev"] = (2 * df["expected_pts"]).round(2)   # the backup has no low/high range
        df = df.drop(columns=[c for c in df.columns if c.startswith(("proj_gw", "start_gw")) or c in
                              ("proj_total", "xpts_v2", "ppg90", "xpts_source", "xpts_old", "pts_low", "pts_high",
                               "pts_low_old", "pts_high_old")])
        if f == "player_fixture_scores.csv":
            df = precompute.fill_backup_weeks(df, int(meta["current_gw"]) + 1)
        df.to_csv(d / f, index=False)
    meta.update(status="degraded", model_v2={"status": "failed: simulated"}, warnings=["Model v2 unavailable"])
    (d / "pipeline_meta.json").write_text(json.dumps(meta))
    return d


PAGES = ["Home", "My Squad", "Fixture Planner", "Transfer Planner", "Scout", "Season Tracker", "AI Analyst"]


@pytest.mark.smoke
def test_every_page_works_on_backup_model_files(tmp_path, monkeypatch, fresh_streamlit_cache):
    monkeypatch.setenv("FPL_DATA_DIR", str(backup_files(tmp_path)))
    for page in PAGES:
        at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
        at.session_state["cfg_team_id"] = TEAM_ID
        at.session_state["entry_gate_done"] = True
        goto(at, page)
        at.run()
        assert not at.exception, (page, [str(e.value) for e in at.exception])
        assert any("backup model" in str(i.value) for i in at.info), page
        text = re.sub(r"<[^>]+>", " ", " ".join(str(m.value) for m in at.markdown))
        assert "PLAY " not in text, f"{page}: a chip is played on backup projections"
        if page == "Home":
            assert "CHECK AFTER UPDATE" in text
        if page == "Transfer Planner":
            # gains over the plan's 6 GWs cover 6 weeks, so they differ from the next-GW gain (the best single move,
            # in "Other moves the maths scored")
            singles = next(d.value for d in at.dataframe if {"Next GW", "6 GWs"} <= set(d.value.columns))
            top = singles.iloc[0]
            assert top["Next GW"] != top["6 GWs"], dict(top)
