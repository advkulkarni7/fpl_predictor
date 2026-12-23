"""Batch 3 (22-23 Dec 2026), from the audit (docs/AUDIT_2026-12-22.md). Each test fails on the code before the fix.

A9-01: on Streamlit Community Cloud its badge and the owner's avatar cover the phone's tab bar (More, half of Players):
there, and only there, the bar's tabs and each page's end sit above them.
The AI said "The Free Hit has already expired" of a Free Hit the plan doesn't play: its line now says it's still yours.
"""
import pytest

import app_nav
import floodlit
import fpl_phase7_analyst as an
import planner


@pytest.mark.parametrize("address,cloud", [
    # batch 4: the staging app's address is fplanalytics-stage
    ("https://fplanalytics.streamlit.app/~/+/", True), ("https://fplanalytics-stage.streamlit.app/", True),
    ("fplanalytics.streamlit.app", True), ("fplanalytics.streamlit.app:443", True),
    ("http://localhost:8501/", False), ("localhost:8622", False), ("http://127.0.0.1:8501", False),
    ("https://streamlit.app", False), ("https://fpl.streamlit.app.example.com/", False), ("https://example.com/", False),
    ("", False), (None, False),
])
def test_streamlits_hosting_is_known_from_the_apps_own_address(address, cloud):
    assert app_nav.on_streamlit_cloud(address) is cloud


def test_the_phone_bar_and_page_end_clear_the_badge_only_on_streamlits_hosting():
    css = floodlit.cloud_badge_css(True)
    badge = floodlit.CLOUD_BADGE_PX
    assert f"@media (max-width: {floodlit.PHONE_MAX_PX}px)" in css      # phones only: laptops unchanged
    assert (f".st-key-fl_bottombar {{ padding-bottom: calc(max({floodlit.SAFE_MIN_PX}px, env(safe-area-inset-bottom)) "
            f"+ {badge}px) !important; }}") in css
    assert f"padding-bottom: {floodlit.PHONE_FOOT_PX + badge}px !important" in css
    assert floodlit.cloud_badge_css(False) == ""                       # local and any other host: nothing changes
    one = floodlit.one_style(floodlit.CSS, floodlit.cloud_badge_css(True))
    assert one.index("padding: 4px 4px max(") < one.index(f"+ {badge}px")   # after the bar's own rule: it wins


def test_the_dashboard_applies_the_lift_from_its_own_address():
    from conftest import ROOT
    src = (ROOT / "fpl_dashboard.py").read_text(encoding="utf-8")
    assert "ON_STREAMLIT_CLOUD = app_nav.on_streamlit_cloud(st.context.url or st.context.headers.get(\"host\", \"\"))" \
        in src
    assert "floodlit.cloud_badge_css(ON_STREAMLIT_CLOUD)" in src


def _plan_6624040():
    """6624040's chips on 22 Dec: WC GW17, TC GW18, BB GW19, and the Free Hit with no week left before GW19."""
    return {"expires_gw": 19, "basis": "plan", "must_use": True, "plan": [
        {"chip": "Wildcard", "gw": 17, "gain": 10.1, "detail": "rebuild the squad", "hold_value": 0.0,
         "plan_gain": {"pts": 13.1, "why": "", "gws": 6}},
        {"chip": "Triple Captain", "gw": 18, "gain": 5.8, "detail": "B.Fernandes vs Sunderland", "expires_gw": 19},
        {"chip": "Bench Boost", "gw": 19, "gain": 15.8, "detail": "Muharemović, Tzolakis, Gvardiol, Barry",
         "expires_gw": 19},
        {"chip": "Free Hit", "gw": None, "hold_value": 0.0, "no_gain": False, "expires_gw": 19}]}


def test_a_chip_the_plan_doesnt_play_is_still_yours_until_it_expires():
    plan = _plan_6624040()
    txt = an.build_chips_context(plan, 6)
    want = ("Free Hit: still yours until it expires after GW19. The plan doesn't play it, because every week before "
            "then has a better chip (WC GW17, TC GW18, BB GW19).")
    assert want in txt and "let it expire" not in txt
    # Chips says the same words (one wording, planner.not_played_text)
    calls = {c["chip"]: c for c in planner.chip_calls(None, plan, {"Free Hit": 19, "Bench Boost": 19,
                                                                    "Triple Captain": 19})}
    assert calls["Free Hit"] == {"chip": "Free Hit", "call": "Let it expire", "reason": "S" + want[len("Free Hit: s"):]}
    assert "Never say a chip has expired, or has been used, before that happens" in an.SYSTEM_PROMPT
