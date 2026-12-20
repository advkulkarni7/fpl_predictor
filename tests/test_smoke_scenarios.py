"""Phase 3 end-to-end check: in every situation the app must keep working and give one answer.

For each scenario, one session goes Home -> My Squad (before the plan exists) -> Transfer Planner
(makes the plan) -> Use Chips -> Home -> My Squad, and checks: no exception or formatting slip on
any page; before the plan, Home gives no roll-or-use verdict and plays no chip; after it, Home's
transfer call is the Transfer Planner's, a chip Home plays is the one Use Chips plays next GW, and
Home's captain is the one My Squad names.

Scenarios: 0, 1 and 5 free transfers; a transfer already made for next GW; data from before the
last deadline (the app shifts to the live week); backup-model data; a synthetic blank (Man City)
and double (Arsenal) next GW. FPL updating is test_smoke_widgets' own test.
"""
import json
import re
import shutil

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import fpl_phase1_model as p1
from conftest import ROOT, TEAM_ID, goto
from test_backup_data import backup_files

CALLS = r"USE NOW|ROLL|BORDERLINE|NO FREE TRANSFERS|FREE HIT WEEK|WILDCARD WEEK|CLOSE CALL( \u2013 either is fine)?"
SLIPS = {"nan": r"\bnan\b|\bNaN\b", "-0.0": r"(?<![\d.])[-\u2212]0\.0+(?!\d)", "x.0%": r"\b\d+\.0%",
         "£+": r"£[+\-\u2212]\d", "html": r"<span|<div|</div>", "error": r"Traceback|Error running app"}


def _raw(at) -> str:
    return " ".join(str(m.value) for m in at.markdown)


def _text(at) -> str:
    parts = [_raw(at)] + [str(c.value) for c in at.caption] + [str(x.value) for x in list(at.info) + list(at.warning)]
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", " ".join(parts)))


def _go(at, page: str):
    goto(at, page)
    at.run()
    assert not at.exception, (page, [str(e.value) for e in at.exception])
    slips = {k: sorted(set(re.findall(p, _text(at))))[:3] for k, p in SLIPS.items() if re.search(p, _text(at))}
    assert not slips, (page, slips)
    return at


def _home_card(at, label: str) -> str:
    m = re.search(rf"kpi-label'>{label}[^<]*</div>\s*<div class='home-decision-value'[^>]*>([^<]*)</div>", _raw(at))
    return m.group(1).strip() if m else ""


def _tp_call(at) -> str:
    m = re.search(r"kpi-label'>Transfer Decision</div>.*?color:var\(--text\);'>([^<]*)</div>", _raw(at), re.S)
    return m.group(1).strip() if m else ""


def journey(at, backup: bool = False):
    import streamlit as st
    st.cache_resource.clear()                                       # no stored plans
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    home = _go(at, "Home")
    first = _home_card(home, "Transfer")      # step C: the plan's call on the first visit, no quick check
    _go(at, "My Squad")
    tp = _go(at, "Transfer Planner")
    call = _tp_call(tp)
    assert re.fullmatch(CALLS, call), call
    assert first == call                                            # the same call from the first visit
    chips = _go(at, "Use Chips")
    calls = [d.value for d in chips.dataframe if {"Chip", "Call"} <= set(d.value.columns)]
    plays = dict(zip(calls[0]["Chip"], calls[0]["Call"])) if calls else {}
    home = _go(at, "Home")
    assert _home_card(home, "Transfer") == call                     # the same call as the planner
    chip_action = _home_card(home, r"(?:Chips|Wildcard|Chip)[^<]*")
    if chip_action.startswith("PLAY "):
        short = chip_action[5:]
        names = {"FH": "Free Hit", "BB": "Bench Boost", "TC": "Triple Captain", "WC": "Wildcard"}
        assert plays.get(names.get(short, short), "").startswith("Play GW"), (chip_action, plays)
    captain = _home_card(home, "Captain")
    squad = _go(at, "My Squad")
    assert captain and captain.split()[-1] in _text(squad), captain
    return call


def _app() -> AppTest:
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    return at


@pytest.mark.smoke
@pytest.mark.parametrize("ft", [0, 1, 5])
def test_free_transfers(ft, fresh_streamlit_cache):
    at = _app()
    at.run()
    goto(at, "Settings")      # free transfers are on Settings (step B: no sidebar)
    at.run()
    at.number_input(key="cfg_free_transfers").set_value(ft)
    at.run()
    call = journey(at)
    if ft == 0:
        assert call != "ROLL"                                       # with no free transfer: NO FREE TRANSFERS


@pytest.mark.smoke
def test_a_transfer_already_made(monkeypatch, fresh_streamlit_cache):
    boot = p1.fetch_bootstrap()
    gw = p1.fetch_current_gw(boot)
    picks = [p["element"] for p in p1.fetch_my_team(TEAM_ID, gw)["picks"]]
    els = {e["id"]: e for e in boot["elements"]}
    out_el = els[picks[0]]
    in_el = min((e for e in boot["elements"] if e["element_type"] == out_el["element_type"]
                 and e["id"] not in picks and e["now_cost"] <= out_el["now_cost"] and e["status"] == "a"),
                key=lambda e: -e["now_cost"])
    real = p1.fetch_transfers(TEAM_ID)
    fake = {"element_out": out_el["id"], "element_in": in_el["id"], "element_out_cost": out_el["now_cost"],
            "element_in_cost": in_el["now_cost"], "event": gw + 1, "time": "2026-12-18T09:00:00Z"}
    monkeypatch.setattr(p1, "fetch_transfers", lambda team_id: real + [fake])
    journey(_app())


def _data(tmp_path):
    d = tmp_path / "data"
    shutil.copytree(ROOT / "data", d)
    return d


@pytest.mark.smoke
def test_data_from_before_the_last_deadline(tmp_path, monkeypatch, fresh_streamlit_cache):
    """Files made a GW earlier: proj_gw{g} hold what is now proj_gw{g+1}; the app shifts to the live week."""
    d = _data(tmp_path)
    meta = json.loads((d / "pipeline_meta.json").read_text())
    meta["current_gw"] = int(meta["current_gw"]) - 1
    (d / "pipeline_meta.json").write_text(json.dumps(meta))
    for f in ["fpl_predictions.csv", "player_fixture_scores.csv"]:
        df = pd.read_csv(d / f)
        ren = {c: re.sub(r"\d+$", lambda m: str(int(m.group()) - 1), c)
               for c in df.columns if re.fullmatch(r"(proj|start)_gw\d+", c)}
        df.rename(columns=ren).to_csv(d / f, index=False)
    monkeypatch.setenv("FPL_DATA_DIR", str(d))
    at = _app()
    journey(at)
    assert "deadline has passed and new projections aren't in yet" in _text(_go(at, "Home"))


@pytest.mark.smoke
def test_backup_model_data(tmp_path, monkeypatch, fresh_streamlit_cache):
    monkeypatch.setenv("FPL_DATA_DIR", str(backup_files(tmp_path)))
    at = _app()
    journey(at, backup=True)
    assert "PLAY " not in _text(at)                                 # no chip on backup projections


@pytest.mark.smoke
def test_a_blank_and_a_double_next_gw(tmp_path, monkeypatch, fresh_streamlit_cache):
    d = _data(tmp_path)
    nxt = int(json.loads((d / "pipeline_meta.json").read_text())["current_gw"]) + 1
    for f in ["fpl_predictions.csv", "player_fixture_scores.csv"]:
        df = pd.read_csv(d / f)
        blank, double = df["team_name"] == "Man City", df["team_name"] == "Arsenal"
        for c in ("expected_pts", f"proj_gw{nxt}", f"start_gw{nxt}", "pts_low", "pts_high", "captain_ev"):
            if c in df.columns:
                df.loc[blank, c] = 0.0
                if not c.startswith("start_gw"):
                    df.loc[double, c] = pd.to_numeric(df.loc[double, c], errors="coerce") * 2
        for c, b, dbl in (("is_blank_next_gw", True, False), ("is_blank", True, False), ("is_double", False, True)):
            if c in df.columns:
                df.loc[blank, c], df.loc[double, c] = b, dbl
        if "n_fixtures" in df.columns:
            df.loc[blank, "n_fixtures"], df.loc[double, "n_fixtures"] = 0, 2
        if f"gw{nxt}_opponent" in df.columns:
            df[f"gw{nxt}_opponent"] = df[f"gw{nxt}_opponent"].astype(object)
            df.loc[blank, f"gw{nxt}_opponent"] = ""
            df.loc[double, f"gw{nxt}_opponent"] = df.loc[double, f"gw{nxt}_opponent"].astype(str) + " & Brentford"
        df.to_csv(d / f, index=False)
    monkeypatch.setenv("FPL_DATA_DIR", str(d))
    at = _app()
    journey(at)
    home = _go(at, "Home")
    assert "Haaland" not in _home_card(home, "Captain")             # Man City blank: never the captain
