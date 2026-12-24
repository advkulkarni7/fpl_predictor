"""Transfers already made for the next GW (audit #16): the app plans from the squad, bank, selling
prices and free transfers after them."""
import re

import pytest
from streamlit.testing.v1 import AppTest

import fpl_phase1_model as p1
from conftest import ROOT, TEAM_ID, goto


def tr(out_id, in_id, out_cost, in_cost, event, time="2026-12-18T09:00:00Z"):
    return {"element_out": out_id, "element_in": in_id, "element_out_cost": out_cost,
            "element_in_cost": in_cost, "event": event, "time": time}


def test_pending_transfers_change_squad_bank_and_free_transfers():
    squad = [1, 2, 3, 4]
    transfers = [tr(9, 1, 50, 45, 10),                          # an old transfer (GW10): ignored
                 tr(2, 20, 62, 55, 16, "2026-12-18T09:00Z"),     # sold for 6.2, bought for 5.5
                 tr(3, 30, 48, 60, 16, "2026-12-18T10:00Z")]     # sold for 4.8, bought for 6.0
    r = p1.apply_pending_transfers(squad, bank=1.0, free_transfers=1, transfers=transfers, next_gw=16)
    assert r["squad_ids"] == [1, 20, 30, 4]
    assert r["bank"] == pytest.approx(1.0 + 0.7 - 1.2)
    assert r["free_transfers"] == 0 and r["hit"] == 4           # 2 transfers on 1 FT
    assert r["pending"] == [(2, 20), (3, 30)]


def test_no_pending_transfers_changes_nothing():
    r = p1.apply_pending_transfers([1, 2], 0.5, 2, [tr(9, 1, 50, 45, 10)], next_gw=16)
    assert r == {"squad_ids": [1, 2], "bank": 0.5, "free_transfers": 2, "hit": 0, "pending": []}


def test_a_transfer_whose_player_out_is_not_held_is_skipped():
    """Skipped in the squad, but FPL counted it: one free transfer used, as the money card and the plan count it
    (finish-2, A14-05: the notice said 1 free transfer left, the money card 0)."""
    r = p1.apply_pending_transfers([1, 2], 0.0, 1, [tr(7, 8, 50, 50, 16)], next_gw=16)
    assert r["squad_ids"] == [1, 2] and r["pending"] == [] and r["free_transfers"] == 0 and r["hit"] == 0
    assert r["free_transfers"] == p1.free_transfers_left(1, [tr(7, 8, 50, 50, 16)], 16)


@pytest.mark.smoke
def test_app_plans_from_the_squad_after_a_pending_transfer(monkeypatch, fresh_streamlit_cache):
    boot = p1.fetch_bootstrap()
    gw = p1.fetch_current_gw(boot)
    picks = [p["element"] for p in p1.fetch_my_team(TEAM_ID, gw)["picks"]]
    els = {e["id"]: e for e in boot["elements"]}
    out_el = els[picks[0]]
    in_el = min((e for e in boot["elements"] if e["element_type"] == out_el["element_type"]
                 and e["id"] not in picks and e["now_cost"] <= out_el["now_cost"] and e["status"] == "a"),
                key=lambda e: -e["now_cost"])
    real = p1.fetch_transfers(TEAM_ID)
    fake = tr(out_el["id"], in_el["id"], out_el["now_cost"], in_el["now_cost"], gw + 1)
    monkeypatch.setattr(p1, "fetch_transfers", lambda team_id: real + [fake])

    def run(page):
        at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
        at.session_state["cfg_team_id"] = TEAM_ID
        at.session_state["entry_gate_done"] = True
        goto(at, page)
        at.run()
        assert not at.exception, [str(e.value) for e in at.exception]
        return at

    at = run("My Squad")
    info = [str(i.value) for i in at.info if "you've made for GW" in str(i.value)]
    assert info and f"{out_el['web_name']} \u2192 {in_el['web_name']}" in info[0], [str(i.value) for i in at.info]
    text = re.sub(r"<[^>]+>", " ", " ".join(str(m.value) for m in at.markdown))
    assert in_el["web_name"] in text                             # the new player is in the squad
    # free transfers: the history's estimate less this transfer
    est = p1.estimate_free_transfers(p1.fetch_entry_history(TEAM_ID))
    assert at.session_state["cfg_free_transfers"] == max(0, est - 1)
    hit = 4 * max(0, 1 - est)
    assert (f"\u2212{hit} hit taken" in info[0]) == bool(hit)
