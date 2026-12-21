"""When the data/ files are missing or unreadable the app no longer runs the old pipeline: it says so
in one line and shows what needs no projections (squad, money, chips, deadline)."""
import pytest
from streamlit.testing.v1 import AppTest

from conftest import ROOT, TEAM_ID, goto


@pytest.mark.smoke
@pytest.mark.parametrize("page", ["Home", "Transfer Planner"])
@pytest.mark.parametrize("files", ["missing", "unreadable"])
def test_missing_projections_show_team_data_only(page, files, tmp_path, monkeypatch, fresh_streamlit_cache):
    d = tmp_path / "data"
    d.mkdir()
    if files == "unreadable":
        (d / "player_fixture_scores.csv").write_text("not,a,projection\n1,2,3\n")
        (d / "pipeline_meta.json").write_text("{}")
    monkeypatch.setenv("FPL_DATA_DIR", str(d))
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    goto(at, page)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert [str(i.value) for i in at.info] == ["Projections are missing right now; the next update will rebuild them."]
    squad = at.dataframe[0].value
    assert len(squad) == 15 and {"Player", "Club", "Sells for"} <= set(squad.columns)
    assert any("kpi-label'>Money available<" in str(m.value) for m in at.markdown)      # its stat card (layout check S1)
