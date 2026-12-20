"""Sidebar widgets: Refresh Data must not crash, and a typed free-transfer number must stick."""
import re

import pytest
from streamlit.testing.v1 import AppTest

from conftest import ROOT, TEAM_ID, goto


def app():
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def page_text(at):
    return re.sub(r"<[^>]+>", " ", " ".join(str(m.value) for m in at.markdown))


def header_for(at, team_id) -> bool:
    """The page's header line is for this team (its name shows, its ID is the name's hover text)."""
    return f"class='hdr-team' title='Team {team_id}'" in " ".join(str(m.value) for m in at.markdown)


@pytest.mark.smoke
def test_refresh_data_reloads_without_crashing():
    at = app()
    goto(at, "Settings")      # Refresh is on Settings (step B: no sidebar)
    at.run()
    at.button(key="sidebar_refresh_data").click()
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert header_for(at, TEAM_ID)


@pytest.mark.smoke
def test_typed_free_transfers_are_used_and_survive_refresh():
    at = app()
    est = at.session_state["cfg_free_transfers"]
    assert 0 <= est <= 5
    typed = 3 if est != 3 else 2
    goto(at, "Settings")      # free transfers and Refresh are on Settings (step B: no sidebar)
    at.run()
    at.number_input(key="cfg_free_transfers").set_value(typed)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.session_state["cfg_free_transfers"] == typed
    goto(at, "Home")          # Home's status line shows the free transfers
    at.run()
    assert f"{typed} FT" in page_text(at)
    goto(at, "Settings")
    at.run()
    at.button(key="sidebar_refresh_data").click()
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.session_state["cfg_free_transfers"] == typed      # kept, not reset to the estimate


@pytest.mark.smoke
def test_home_shows_the_plan_once_the_transfer_planner_made_it(monkeypatch):
    """Dec 18 item 2: only the Transfer Planner and Use Chips make the week-by-week plan (5-10 s).
    Home and My Squad show the one-week call with a pointer until then; afterwards Home names the same
    plan as the Transfer Planner's top card (the same moves and use-vs-roll totals), without re-planning."""
    import html

    import streamlit as st

    import planner
    st.cache_resource.clear()                                    # no stored plans
    calls = []
    orig = planner.plan_team
    monkeypatch.setattr(planner, "plan_team", lambda *a, **k: calls.append(1) or orig(*a, **k))
    captions = lambda at: " ".join(str(c.value) for c in at.caption)
    at = app()   # Home
    assert not calls and "Quick check, this week only: the best move for next GW alone. The 6-GW plan" in captions(at)
    home = " ".join(str(m.value) for m in at.markdown)
    assert "Transfer \u00b7 Quick check, this week only" in home
    # no roll-or-use verdict and no chip played before the plan decides (Phase 3 audit)
    card = re.search(r"kpi-label'>Transfer.*?</div>\s*</div>", home, re.S).group(0)
    assert "QUICK CHECK" in card and not re.search(r"USE NOW|ROLL|BORDERLINE|NO FREE TRANSFERS", card)
    assert "PLAY " not in home and "(Triple Captain)" not in home
    goto(at, "My Squad")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    if "Chip plan GW" in " ".join(str(m.value) for m in at.markdown):
        assert not calls and "Chip weeks on their own. The 6-GW plan" in captions(at)
    goto(at, "Transfer Planner")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert calls == [1]
    tp = re.sub(r"<[^>]+>", "", html.unescape(" ".join(str(m.value) for m in at.markdown)))
    goto(at, "Home")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert calls == [1] and "Quick check" not in captions(at)    # the stored plan, not a new one
    assert "Quick check" not in " ".join(str(m.value) for m in at.markdown)
    home = html.unescape(" ".join(str(m.value) for m in at.markdown))
    # the whole card (a card with one line under the call, e.g. FREE HIT WEEK, ends "</div></div>")
    card = re.search(r"<div class='kpi-label'>Transfer</div>.*?</div>\s*</div>", home, re.S).group(0)
    subs = re.findall(r"home-decision-sub'[^>]*>(.*?)(?: &#9432;| \u24d8)?</div>", card, re.S)
    move = subs[0]
    if "\u2192" in move:
        assert f"Plan: {move}" in tp                                  # top card: the plan's moves
    if len(subs) > 1:
        assert subs[1] in tp                                          # the same totals, side by side


@pytest.mark.smoke
def test_wrong_team_id_says_so_and_offers_the_box():
    """QA B5: a Team ID that doesn't exist gets a plain message and a Team ID box, no raw error."""
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = 999999999
    at.session_state["entry_gate_done"] = True
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    errors = " ".join(str(e.value) for e in at.error)
    assert "No FPL team found with ID 999999999" in errors
    assert "404" not in errors and "http" not in errors.lower()
    box = at.text_input(key="retry_team_id")
    box.set_value(str(TEAM_ID))
    at.button(key="retry_team_go").click()
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.session_state["cfg_team_id"] == TEAM_ID
    assert header_for(at, TEAM_ID)


@pytest.mark.smoke
def test_fpl_updating_shows_one_line_and_projections(monkeypatch, fresh_streamlit_cache):
    """Wrap-up item 12: while FPL answers 503 after a deadline, one plain line plus team-free projections."""
    import requests
    import fpl_phase1_model

    def updating():
        resp = requests.Response()
        resp.status_code = 503
        raise requests.HTTPError("503 Server Error: The game is being updated.", response=resp)

    monkeypatch.setattr(fpl_phase1_model, "fetch_bootstrap", updating)
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = 4242424     # bootstrap is shared by all teams: the cache is cleared
    at.session_state["entry_gate_done"] = True
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert any("FPL is updating after the deadline" in str(i.value) for i in at.info)
    assert not at.error
    assert len(at.dataframe) == 4                  # top 10 per position from the precomputed files


def _ask_ai_buttons(page, monkeypatch, llm_ready):
    import fpl_phase7_analyst as p7
    monkeypatch.setattr(p7, "analyst_status", lambda: {"llm_ready": llm_ready})
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    goto(at, page)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return [b for b in at.button if str(b.key or "").startswith("ask_ai_")]


@pytest.mark.smoke
@pytest.mark.parametrize("page", ["My Squad", "Transfer Planner"])
def test_ask_ai_box_only_with_an_ai_key(page, monkeypatch):
    assert _ask_ai_buttons(page, monkeypatch, llm_ready=False) == []
    assert len(_ask_ai_buttons(page, monkeypatch, llm_ready=True)) == 1


@pytest.mark.smoke
def test_every_backend_module_is_stamped_in_the_first_rerun():
    """chip_planner and phase 7 are imported after the main block: they must be stamped in the same
    rerun, or a deploy before the next rerun would go unnoticed until a reboot."""
    import sys
    import backend_reload
    for name in backend_reload.BACKEND_MODULES:
        mod = sys.modules.get(name)
        if mod is not None:
            for attr in (backend_reload.STAMP, backend_reload.HASH):
                if hasattr(mod, attr):
                    delattr(mod, attr)
    app()
    for name in backend_reload.BACKEND_MODULES:
        assert getattr(sys.modules[name], backend_reload.STAMP, None) is not None, name


@pytest.mark.smoke
def test_fixture_planner_rates_fixtures_by_position(tmp_path, monkeypatch, fresh_streamlit_cache):
    """Audit #19: attackers see the opponent's defence, goalkeepers and defenders its attack."""
    import json
    import shutil
    d = tmp_path / "data"
    shutil.copytree(ROOT / "data", d)
    # every team: a hard defence (5) and a weak attack (1), home and away
    (d / "team_difficulty.json").write_text(json.dumps(
        {"teams": {str(t): {"home": 5.0, "away": 5.0, "home_att": 1.0, "away_att": 1.0} for t in range(1, 21)}}))
    monkeypatch.setenv("FPL_DATA_DIR", str(d))
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    goto(at, "Fixture Planner")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]

    def heat(at):
        for c in at.get("plotly_chart"):
            z = json.loads(c.proto.spec)["data"][0].get("z")
            if z:
                return [v for row in z for v in row if v]   # 0 = blank
        return []

    attack_view = heat(at)
    radio = next(r for r in at.radio if r.key == "fp_rate_for")
    radio.set_value("Goalkeepers & defenders (opponent's attack)").run()
    assert not at.exception, [str(e.value) for e in at.exception]
    defence_view = heat(at)
    assert attack_view and defence_view
    assert min(attack_view) > max(defence_view), "facing hard defences / weak attacks"


@pytest.mark.smoke
def test_a_near_tie_shows_a_close_call_without_confidence_or_risk(monkeypatch, fresh_streamlit_cache):
    """Use and roll within 0.5 pts over the horizon: "CLOSE CALL – either is fine", the difference to
    one decimal, no confidence % and no risk level, on the Transfer Planner and Home. No chips are
    scheduled: in a Free Hit week there is no "use" plan to tie with (the live team's plan from GW17)."""
    import dataclasses
    import html

    import streamlit as st

    import chip_planner
    import planner
    monkeypatch.setattr(chip_planner, "plan_chips", lambda *a, **k: None)
    orig = planner.plan_team

    def near_tie(*a, **k):
        r = orig(*a, **k)
        if r and r.get("use") is not None and r.get("roll") is not None:
            r = {**r, "call": "use", "close": False, "hit_close": False,
                 "roll": dataclasses.replace(r["roll"], total=round(r["use"].total - 0.1, 2))}
        return r
    monkeypatch.setattr(planner, "plan_team", near_tie)
    st.cache_resource.clear()
    at = app()
    goto(at, "Transfer Planner")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    banner_src = next(str(m.value) for m in at.markdown if "Transfer Decision" in str(m.value))
    assert "\n" not in banner_src, "a blank line in the banner turns the rest into raw HTML text (I-DL-2)"
    tp = html.unescape(" ".join(str(m.value) for m in at.markdown))
    banner = re.search(r"kpi-label'>Transfer Decision</div>.*?</ul>", tp, re.S).group(0)
    assert "CLOSE CALL \u2013 either is fine" in banner and "+0.1 pts for using now" in banner
    assert "CONFIDENCE" not in banner and "Risk:" not in banner
    goto(at, "Home")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    home = html.unescape(" ".join(str(m.value) for m in at.markdown))
    assert "CLOSE CALL \u2013 either is fine" in home
    assert not any("Confidence" in str(c.value) for c in at.caption)
    st.cache_resource.clear()
