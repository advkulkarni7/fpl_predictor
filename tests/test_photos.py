"""Player photos and club logos from FPL's image server (overnight 21 Dec, step 2b): the data job's check
(photos.py, data/photos.json) and pages that show only what loads, so nothing shows as a broken image."""
import html
import json
import re
from datetime import datetime, timedelta, timezone

import pytest

import photos
import ui_html
from conftest import ROOT, TEAM_ID, goto

NOW = datetime(2026, 12, 21, 6, 0, tzinfo=timezone.utc)


def test_the_addresses_are_fpls_own():
    assert photos.photo_url(223094) == "https://resources.premierleague.com/premierleague25/photos/players/110x140/223094.png"
    assert photos.badge_url("43") == "https://resources.premierleague.com/premierleague/badges/70/t43.png"


def test_every_player_once_a_day_and_new_ones_in_between():
    assert photos.codes_to_check([3, 1, 2, 2], None, NOW) == ([1, 2, 3], True)                   # no file yet
    recent = {"full_check": (NOW - timedelta(hours=5)).isoformat(), "photos_ok": [1], "photos_missing": [2]}
    assert photos.codes_to_check([1, 2, 3, 4], recent, NOW) == ([3, 4], False)                   # only the new
    old = {**recent, "full_check": (NOW - timedelta(hours=photos.FULL_CHECK_HOURS)).isoformat()}
    assert photos.codes_to_check([1, 2, 3], old, NOW) == ([1, 2, 3], True)                       # a day on: all
    assert photos.codes_to_check([1], {"full_check": "not a time"}, NOW) == ([1], True)


def test_a_full_check_replaces_the_lists_and_a_partial_one_adds_to_them():
    saved = {"full_check": "2026-12-20T06:00:00+00:00", "photos_ok": [1, 2], "photos_missing": [3], "badges_ok": [43]}
    part = photos.merge_status(saved, {3: True, 4: False}, full=False, badges=None, now=NOW)
    assert part["photos_ok"] == [1, 2, 3] and part["photos_missing"] == [4]          # 3 loads now
    assert part["full_check"] == saved["full_check"] and part["badges_ok"] == [43]   # logos kept between full checks
    full = photos.merge_status(saved, {1: False, 5: True}, full=True, badges={43: True, 6: False}, now=NOW)
    assert full["photos_ok"] == [5] and full["photos_missing"] == [1] and full["badges_ok"] == [43]
    assert full["full_check"] == full["checked"] == NOW.isoformat()


def test_the_pages_read_the_file_and_fall_back_to_shirts_without_it(tmp_path):
    assert photos.load_status(tmp_path / "missing.json") == (frozenset(), frozenset())
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert photos.load_status(bad) == (frozenset(), frozenset())
    good = tmp_path / "photos.json"
    good.write_text(json.dumps({"photos_ok": [1, "2"], "badges_ok": [43]}), encoding="utf-8")
    assert photos.load_status(good) == (frozenset({1, 2}), frozenset({43}))


def test_the_data_jobs_step_checks_whats_due_and_writes_the_file(tmp_path, monkeypatch):
    asked = []

    def fake_check(urls):
        asked.append(sorted(urls))
        return {c: c != 2 for c in urls}
    monkeypatch.setattr(photos, "check_urls", fake_check)
    boot = {"elements": [{"code": 1}, {"code": 2}, {"code": None}], "teams": [{"code": 43}]}
    path = tmp_path / "photos.json"
    out = photos.refresh(boot, path, NOW)
    assert asked == [[1, 2], [43]] and out["photos_ok"] == [1] and out["photos_missing"] == [2]
    assert out["checked_now"] == 2 and out["full_now"] is True                         # this run's, for the meta
    run_keys = ("checked_now", "full_now")
    assert json.loads(path.read_text(encoding="utf-8")) == {k: v for k, v in out.items() if k not in run_keys}
    boot["elements"].append({"code": 7})
    asked.clear()
    out = photos.refresh(boot, path, NOW + timedelta(hours=1))                         # in between: only the new one
    assert asked == [[7]] and out["photos_ok"] == [1, 7] and out["badges_ok"] == [43]
    assert out["checked_now"] == 1 and out["full_now"] is False


def test_the_picture_and_logo_html():
    h = ui_html.photo_html("https://x/1.png", 44)
    assert h == "<img class='fl-photo' src='https://x/1.png' alt='' width='35' height='44'>"
    assert ui_html.logo_html("https://x/t1.png") == "<img class='fl-logo' src='https://x/t1.png' alt='' width='16' height='16'>"
    assert "&#x27;" in ui_html.photo_html("a'b", 10) or "&#39;" in ui_html.photo_html("a'b", 10)
    line = ui_html.identity_html("<svg></svg>", "Saka", "ARS", logo="https://x/t3.png")
    assert "<img class='fl-logo' src='https://x/t3.png'" in line and line.index("fl-logo") < line.index("ARS")
    assert "fl-logo" not in ui_html.identity_html("<svg></svg>", "Saka", "ARS")


def _page(page: str, monkeypatch, ok_photos, ok_logos):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(photos, "load_status", lambda path: (frozenset(ok_photos), frozenset(ok_logos)))
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.query_params["team_id"] = str(TEAM_ID)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    goto(at, page)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    raw = html.unescape(" ".join(str(m.value) for m in at.markdown if "<style" not in str(m.value)))
    tables = [d.value for d in at.dataframe]
    return raw, tables


@pytest.mark.smoke
def test_players_shows_photos_and_logos_that_load_and_shirts_for_the_rest(monkeypatch, fresh_streamlit_cache):
    import fpl_phase1_model as p1
    b = p1.fetch_bootstrap()
    codes = [int(e["code"]) for e in b["elements"]]
    ok_photos = set(codes) - set(codes[::5])                          # all but every fifth player's photo
    ok_logos = {int(t["code"]) for t in b["teams"][3:]}                 # all but three clubs' logos
    raw, tables = _page("Scout", monkeypatch, ok_photos, ok_logos)
    allowed = {photos.photo_url(c) for c in ok_photos} | {photos.badge_url(c) for c in ok_logos}
    srcs = set(re.findall(r"<img [^>]*src='([^']+)'", raw))
    assert srcs and srcs <= allowed, srcs - allowed                       # pictures and logos, only those that load
    assert "class='fl-photo'" in raw and "class='fl-logo'" in raw
    full = next(t for t in tables if "Photo" in t.columns and len(t) > 100)
    pics = full["Photo"].astype(str)
    assert all(p in allowed or p.startswith("data:image/svg+xml") for p in pics)          # else his club's shirt
    assert pics.str.startswith("data:image/svg+xml").any() and pics.isin(allowed).any()
    logos = full["Logo"][full["Logo"] != ""]
    assert len(logos) and set(logos) <= allowed and (full["Logo"] == "").any()            # an empty cell, not broken
    assert not full["Logo"].isna().any() and not full["Photo"].isna().any()             # never a printed "None"
    cols = list(full.columns)
    assert cols.index("Logo") == cols.index("Team") - 1                                    # beside the club's name


@pytest.mark.smoke
def test_without_the_file_every_picture_is_a_shirt(monkeypatch, fresh_streamlit_cache):
    raw, tables = _page("Scout", monkeypatch, set(), set())
    assert "<img" not in raw
    full = next(t for t in tables if "Photo" in t.columns and len(t) > 100)
    assert full["Photo"].astype(str).str.startswith("data:image/svg+xml").all()
    # no logo loads: every logo cell empty; a missing value (None, NaN) shows "None" in Streamlit's image column
    assert full["Logo"].eq("").all() and not full["Photo"].isna().any()
