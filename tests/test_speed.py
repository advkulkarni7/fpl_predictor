"""Phase 3 item 4: a page load fetches entry/{id}/history/ once (it was fetched 3 times), and the
analyst's AI clients and the training libraries aren't imported just to show a page."""
import subprocess
import sys

import pytest
import requests
from streamlit.testing.v1 import AppTest

from conftest import ROOT, TEAM_ID


@pytest.mark.smoke
def test_one_entry_history_fetch_per_load(monkeypatch, fresh_streamlit_cache):
    calls = []
    real_get = requests.get

    def counting_get(url, *a, **kw):          # every FPL request ends here (p1._request_json too)
        calls.append(url)
        return real_get(url, *a, **kw)

    monkeypatch.setattr(requests, "get", counting_get)
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    at.session_state["nav_page_radio"] = "Home"
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    history = [u for u in calls if u.rstrip("/").endswith(f"entry/{TEAM_ID}/history")]
    assert len(history) == 1, history
    assert sum("bootstrap-static" in u for u in calls) == 1


def test_app_modules_import_without_training_or_ai_libraries():
    code = ("import sys, fpl_phase1_model, fpl_phase2_fixtures, fpl_phase3_constraints, chip_planner, "
            "transfer_maths, fpl_phase7_analyst; "
            "print(','.join(m for m in ('sklearn', 'xgboost', 'groq', 'google.genai', 'shap', 'matplotlib') "
            "if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "", out.stdout
