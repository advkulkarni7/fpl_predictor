"""Your own FPL data (entry, picks, history, transfers) is kept about 5 minutes, not an hour, and Settings' Refresh
fetches all of it again at once; a finished GW's picks and points stay cached a day (they never change)."""
import ast

import pytest
from streamlit.testing.v1 import AppTest

import fpl_phase1_model as p1
from conftest import ROOT, TEAM_ID, goto

OWN_DATA = ("cached_entry_history", "_cached_entry", "cached_transfers", "load_all_data", "_recent_pick_answer")
FINISHED_GW = ("_cached_gw_live", "_cached_past_pick_answer")
DAY_S = 24 * 3600


def _source():
    return ast.parse((ROOT / "fpl_dashboard.py").read_text(encoding="utf-8"))


def _ttls(tree) -> dict[str, str]:
    """{function name: its st.cache_data ttl, as written}."""
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for d in node.decorator_list:
                if isinstance(d, ast.Call) and ast.unparse(d.func) == "st.cache_data":
                    out[node.name] = next((ast.unparse(k.value) for k in d.keywords if k.arg == "ttl"), "")
    return out


def test_own_data_is_kept_five_minutes_and_refresh_is_in_its_key():
    tree = _source()
    consts = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
              for t in n.targets if isinstance(t, ast.Name) and isinstance(n.value, ast.Constant)}
    assert consts["OWN_DATA_TTL_SECONDS"] == 300
    ttls = _ttls(tree)
    for name in OWN_DATA:
        assert ttls[name] == "OWN_DATA_TTL_SECONDS", (name, ttls.get(name))
    args = {n.name: [a.arg for a in n.args.args] for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    for name in OWN_DATA:
        assert "refresh" in args[name], f"{name}: Refresh can't fetch it again without a refresh key"
    assert ttls["_recent_gw_live"] == "OWN_DATA_TTL_SECONDS"          # a provisional GW's points: bonus can change
    for name in FINISHED_GW:
        assert eval(ttls[name]) == DAY_S, (name, ttls[name])          # a finished GW never changes


@pytest.mark.smoke
def test_refresh_fetches_all_your_own_data_again(monkeypatch, fresh_streamlit_cache):
    calls = []
    real_get = p1._http_get

    def counting_get(url, *a, **kw):
        calls.append(url)
        return real_get(url, *a, **kw)

    monkeypatch.setattr(p1, "_http_get", counting_get)
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    goto(at, "Settings")      # Refresh is on Settings
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    calls.clear()
    at.run()                  # within 5 minutes: nothing of yours is fetched again
    assert not [u for u in calls if f"/entry/{TEAM_ID}/" in u], calls
    at.button(key="sidebar_refresh_data").click().run()
    assert not at.exception, [str(e.value) for e in at.exception]
    mine = [u.split(f"/entry/{TEAM_ID}/", 1)[1] for u in calls if f"/entry/{TEAM_ID}/" in u]
    assert "" in mine, mine                                           # entry/{id}/: the header's name, points, rank
    assert "history/" in mine and "transfers/" in mine, mine
    assert any(u.startswith("event/") and u.endswith("/picks/") for u in mine), mine
