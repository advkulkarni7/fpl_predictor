"""An empty answer is not a failed one (review of I-DL-1, 19 Dec 2026): no chips played yet, no transfers
ever, or no GW played yet are real answers and load normally. Only a failed call, a timeout, a 503 or a
missing key gives the "FPL isn't answering" view."""
import pytest
import requests

import fpl_phase1_model as p1
from conftest import ROOT, TEAM_ID, notices

UNAVAILABLE = ("FPL is updating", "FPL isn't answering")


def test_an_empty_chips_list_is_a_real_answer():
    hist = {"current": [{"event": 15, "bank": 44, "value": 1032, "event_transfers": 0, "event_transfers_cost": 0}],
            "chips": []}
    assert p1.fetch_transfer_info(TEAM_ID, 15, history=hist)["chips_played"] == []


def test_no_gw_played_yet_is_not_started_not_failed():
    with pytest.raises(p1.TeamNotStarted) as e:
        p1.fetch_transfer_info(TEAM_ID, 16, history={"current": [], "chips": []})
    assert e.value.first_gw == 17 and not isinstance(e.value, requests.RequestException)


@pytest.mark.parametrize("hist", [{"chips": []}, {"current": [], "chips": None}, {"current": "x", "chips": []}])
def test_a_missing_key_is_an_incomplete_answer(hist):
    with pytest.raises(p1.FPLIncompleteAnswer):
        p1.fetch_transfer_info(TEAM_ID, 16, history=hist)


def test_transfers_and_picks_without_their_list_are_incomplete(monkeypatch):
    monkeypatch.setattr(p1, "_request_json", lambda *a, **k: {"detail": "Not found."})
    with pytest.raises(p1.FPLIncompleteAnswer):
        p1.fetch_transfers(TEAM_ID)
    with pytest.raises(p1.FPLIncompleteAnswer):
        p1.fetch_my_team(TEAM_ID, 16)
    monkeypatch.setattr(p1, "_request_json", lambda *a, **k: [])
    assert p1.fetch_transfers(TEAM_ID) == []                    # no transfers ever: a real answer


def _run(monkeypatch, **patches):
    from streamlit.testing.v1 import AppTest
    for name, fn in patches.items():
        monkeypatch.setattr(p1, name, fn)
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    infos = " ".join([str(i.value) for i in at.info] + notices(at))      # the notice is in the top slot
    assert not any(u in infos for u in UNAVAILABLE), infos
    assert not at.error, [str(e.value) for e in at.error]
    return at


def _loads_normally(at):
    text = " ".join(str(m.value) for m in at.markdown)
    assert f"Team {TEAM_ID}" in text and "Captain" in text      # the top bar and the decision cards


@pytest.mark.smoke
def test_no_chips_played_loads_normally(monkeypatch, fresh_streamlit_cache):
    real = p1.fetch_entry_history
    _loads_normally(_run(monkeypatch, fetch_entry_history=lambda t: {**real(t), "chips": []}))


@pytest.mark.smoke
def test_no_transfers_ever_loads_normally(monkeypatch, fresh_streamlit_cache):
    _loads_normally(_run(monkeypatch, fetch_transfers=lambda t: []))


@pytest.mark.smoke
def test_a_team_that_has_not_played_a_gw_yet_says_when_it_starts(monkeypatch, fresh_streamlit_cache):
    """Joined after the deadline: no GW rows, and FPL answers 404 for this GW's picks."""
    def no_picks(*_a, **_k):
        resp = requests.Response()
        resp.status_code = 404
        raise requests.HTTPError("404 Client Error: Not Found", response=resp)

    at = _run(monkeypatch, fetch_entry_history=lambda t: {"current": [], "past": [], "chips": []},
              fetch_transfers=lambda t: [], fetch_my_team=no_picks)
    infos = " ".join(str(m.value) for m in at.markdown
                     if "fl-notice" in str(m.value) and "<style" not in str(m.value))   # the not-started notice
    assert "first gameweek" in infos and "after that deadline" in infos, infos
    assert len(at.dataframe) == 4                               # the top projected players meanwhile
