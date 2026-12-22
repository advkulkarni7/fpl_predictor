"""No advice on default data (I-DL-1, 19 Dec 2026): while FPL was updating after the GW16 deadline the
history call failed, and the app planned on a bank of £0.0M and "No chips left". Every FPL call the advice
depends on must either answer or give the "FPL isn't answering" view: one plain line, the team-free
projections, and no transfer, captain or chip call."""
import re

import pytest
import requests

import fpl_phase1_model as p1
from conftest import ROOT, TEAM_ID, notices

ADVICE = re.compile(r"USE NOW|ROLL|QUICK CHECK|CLOSE CALL|BORDERLINE|PLAY |No chips left|Bank £0\.0M|Captain")


def _http_503(*_a, **_k):
    resp = requests.Response()
    resp.status_code = 503
    raise requests.HTTPError("503 Server Error: The game is being updated.", response=resp)


def _timeout(*_a, **_k):
    raise requests.Timeout("Read timed out (15 s)")


def test_transfer_info_raises_instead_of_a_default_bank_and_no_chips(monkeypatch):
    monkeypatch.setattr(p1, "fetch_entry_history", _http_503)
    with pytest.raises(requests.HTTPError):
        p1.fetch_transfer_info(TEAM_ID, 16)


def test_a_history_without_its_chips_list_is_an_incomplete_answer():
    hist = {"current": [{"event": 15, "bank": 44, "value": 1032, "event_transfers": 0, "event_transfers_cost": 0}]}
    with pytest.raises(p1.FPLIncompleteAnswer):
        p1.fetch_transfer_info(TEAM_ID, 15, history=hist)
    ok = p1.fetch_transfer_info(TEAM_ID, 15, history={**hist, "chips": [{"name": "3xc", "event": 16}]})
    assert ok["bank_balance"] == 4.4 and ok["chips_played"] == [{"name": "3xc", "event": 16}]


def _run_app(monkeypatch, **patches):
    from streamlit.testing.v1 import AppTest
    for name, fn in patches.items():
        monkeypatch.setattr(p1, name, fn)
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def _assert_no_advice(at, line):
    shown = notices(at)                               # in the page's top slot, with the CSS (not an st.info)
    assert any(line in n for n in shown), shown
    assert not any(line in str(i.value) for i in at.info)
    text = " ".join(str(m.value) for m in at.markdown) + " " + " ".join(str(m.value) for m in at.metric)
    assert not ADVICE.search(text), ADVICE.search(text)
    assert not at.error
    assert len(at.dataframe) == 4                     # the top-10-per-position projections, no team


@pytest.mark.smoke
def test_history_call_fails_no_advice(monkeypatch, fresh_streamlit_cache):
    at = _run_app(monkeypatch, fetch_entry_history=_http_503)
    _assert_no_advice(at, "FPL is updating after the deadline")


@pytest.mark.smoke
def test_transfers_call_fails_no_advice(monkeypatch, fresh_streamlit_cache):
    at = _run_app(monkeypatch, fetch_transfers=_timeout)
    _assert_no_advice(at, "FPL isn't answering right now")


@pytest.mark.smoke
def test_chips_missing_from_the_history_no_advice(monkeypatch, fresh_streamlit_cache):
    real = p1.fetch_entry_history

    def no_chips(team_id):
        h = dict(real(team_id))
        h.pop("chips", None)
        return h

    at = _run_app(monkeypatch, fetch_entry_history=no_chips)
    _assert_no_advice(at, "FPL isn't answering right now")
