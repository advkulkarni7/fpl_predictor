"""The Free Hit entry list on Use Chips (items 4-6): FPL's order, C / V, keep, minutes risk, ownership,
the figures above it, the copy text, and the chip gains per week."""
from __future__ import annotations

from conftest import goto

import html
import re

import pandas as pd
import pytest

pytest.importorskip("highspy")

import chip_planner
import transfer_maths as tm
import ui_html
from test_free_hit_squad import market

GW = 17


def _pick(seed: int = 7):
    pool = market(seed=seed)
    pool["team_id"] = pool["team_name"].str[4:].astype(int)
    pool[f"start_gw{GW}"] = 0.9
    pool.loc[pool.index % 7 == 0, f"start_gw{GW}"] = 0.45          # some likely rotation
    pool["selected_pct"] = 5.0
    return chip_planner.free_hit_pick(pool, GW, GW, 100.0), pool


def test_the_list_is_in_fpls_order_with_captain_vice_and_keep():
    pick, pool = _pick()
    own = set(pick.xi["player_id"].head(3)) | {int(pool["player_id"].iloc[-1])}
    rows = chip_planner.free_hit_rows(pick, own, club_short={k: f"C{k:02d}" for k in range(20)})
    assert len(rows) == 15
    xi, bench = rows[:11], rows[11:]
    assert all(r["slot"] == "XI" for r in xi)
    order = ["GK", "DEF", "MID", "FWD"]
    assert [order.index(r["pos"]) for r in xi] == sorted(order.index(r["pos"]) for r in xi)   # GK, DEF, MID, FWD
    assert [r["slot"] for r in bench] == ["Bench GK", "Sub 1", "Sub 2", "Sub 3"] and bench[0]["pos"] == "GK"
    outfield = [r["player_id"] for r in bench[1:]]                                            # autosub order
    assert outfield == [int(i) for i in pick.bench[pick.bench["position"] != "Goalkeeper"]["player_id"]]
    assert [r["role"] for r in rows].count("C") == 1 and [r["role"] for r in rows].count("V") == 1
    assert next(r for r in rows if r["role"] == "C")["player_id"] == pick.captain["player_id"]
    assert {r["player_id"] for r in rows if r["keep"]} == own & set(pick.squad["player_id"])
    assert all(re.fullmatch(r"C\d\d", r["club"]) for r in rows)                                  # FPL's short club


def test_minutes_risk_flags_and_ownership():
    pick, _ = _pick()
    first = int(pick.xi["player_id"].iloc[0])
    rows = chip_planner.free_hit_rows(pick, set(), fpl_flags={first: 75, int(pick.xi["player_id"].iloc[1]): 100},
                                      owned={first: 12.34})
    by = {r["player_id"]: r for r in rows}
    assert by[first]["flag"] == 75 and by[int(pick.xi["player_id"].iloc[1])]["flag"] is None   # 100 = no flag
    assert by[first]["owned"] == pytest.approx(12.34)
    assert all(r["owned"] == pytest.approx(5.0) for r in rows if r["player_id"] != first)      # the data's %
    for r in rows:                                                                             # under 60%: rotation risk
        assert r["rotation"] == (r["start"] is not None and r["start"] < tm.VALUE_MIN_START)
    assert any(r["rotation"] for r in rows) or all(r["start"] >= tm.VALUE_MIN_START for r in rows)


def test_ownership_reads_like_fpl_without_a_trailing_zero():
    # the number and "owned" joined by a non-breaking space: a line never ends between them (layout check A5)
    assert ui_html.owned_text(42.0) == "42%\u00a0owned"
    assert ui_html.owned_text(12.34) == "12.3%\u00a0owned"
    assert ui_html.owned_text(0.9) == "0.9%\u00a0owned"
    assert ui_html.owned_text(None) == "" and ui_html.owned_text(float("nan")) == ""


def test_the_figures_above_the_list_are_the_free_hit_figure():
    pick, _ = _pick()
    own = set(pick.squad["player_id"].head(4))
    fh = {"best": 61.26, "own": 54.14, "gain": 7.1}                  # gw_chip_values' Free Hit entry
    s = chip_planner.free_hit_summary(pick, fh, own)
    assert (s["total"], s["gain"]) == (61.3, 7.1)                       # the chip figure, not a second one
    assert s["own_total"] == 54.2                                        # 61.3 - 7.1: the line adds up as shown
    no_gain = chip_planner.free_hit_summary(pick, {"best": 50.04, "own": 52.26, "gain": 0.0}, own)
    assert (no_gain["total"], no_gain["own_total"], no_gain["gain"]) == (50.0, 52.3, 0.0)
    assert s["left"] == pytest.approx(round(pick.budget - pick.cost, 1))
    assert s["changes"] == 11
    assert s["tight"] == (s["left"] < chip_planner.FH_PRICE_MARGIN)
    pick.budget = pick.cost + 0.2
    assert chip_planner.free_hit_summary(pick, fh, own)["tight"]
    pick.budget = pick.cost + 0.3
    assert not chip_planner.free_hit_summary(pick, fh, own)["tight"]


def test_the_html_list_fits_a_phone_and_says_the_risks_in_words():
    pick, _ = _pick()
    first = int(pick.xi["player_id"].iloc[0])
    rows = chip_planner.free_hit_rows(pick, {first}, fpl_flags={first: 50})
    out = ui_html.free_hit_list_html(rows, "help")
    assert "\n" not in out and "<table" not in out
    assert not re.search(r"(?<![-a-z])width:", out)                    # no fixed widths (min/max only)
    assert out.count("C captain") == 1 and out.count("V vice") == 1 and "keep" in out
    assert "50% chance of playing" in out
    if any(r["rotation"] for r in rows):
        assert ui_html.ROTATION_TEXT in out


def test_the_copy_text_lists_all_15_in_order():
    pick, _ = _pick()
    rows = chip_planner.free_hit_rows(pick, {int(pick.captain["player_id"])})
    fh = {"best": pick.points, "own": 50.0, "gain": round(pick.points - 50.0, 1)}
    text = ui_html.free_hit_copy_text(rows, GW, chip_planner.free_hit_summary(pick, fh, set()))
    lines = [l for l in text.splitlines() if re.match(r"^(Sub \d: )?(GK|DEF|MID|FWD) ", l)]
    assert len(lines) == 15
    assert sum("(C)" in l for l in lines) == 1 and sum("(V)" in l for l in lines) == 1
    assert "(C) keep" in text and "-0.0" not in text


def test_chip_week_rows_show_each_chips_gain_and_its_planned_week():
    plan = {"horizon": [17, 18, 19, 20], "expires_gw": 19,
            "values": {"Free Hit": {17: {"gain": 6.8}, 18: {"gain": 3.1}, 19: {"gain": 3.5}},
                       "Bench Boost": {17: {"gain": 11.3}, 18: {"gain": 11.2}, 19: {"gain": 14.1}}},
            "plan": [{"chip": "Free Hit", "gw": 17}, {"chip": "Bench Boost", "gw": 19}]}
    rows = chip_planner.chip_week_rows(plan)
    assert [r["gw"] for r in rows] == [17, 18, 19]                     # up to the expiry
    assert rows[0]["Free Hit"] == 6.8 and rows[0]["planned"] == ["Free Hit"]
    assert rows[2]["Bench Boost"] == 14.1 and rows[2]["planned"] == ["Bench Boost"]
    out = ui_html.chip_weeks_html(rows)
    assert "\u25b6 +6.8" in out and "\u25b6 +14.1" in out and "+3.1" in out
    assert chip_planner.chip_week_rows(None) == []


@pytest.mark.smoke
def test_use_chips_shows_the_free_hit_entry_list():
    from streamlit.testing.v1 import AppTest

    from conftest import ROOT, TEAM_ID
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    goto(at, "Use Chips")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    calls = next((f.value for f in at.dataframe if "Call" in f.value.columns), None)
    if calls is None or "Free Hit" not in set(calls["Chip"]):
        pytest.skip("the live team has no Free Hit")
    md = html.unescape(" ".join(str(m.value) for m in at.markdown if "<style" not in str(m.value)))
    entry = next(str(m.value) for m in at.markdown if "Starting XI" in str(m.value))
    assert "Bench, in autosub order" in entry and "<table" not in entry
    assert entry.count("C captain") == 1 and entry.count("V vice") == 1
    cost = re.search(r"Costs \*\*£(\d+\.\d)M\*\* of £(\d+\.\d)M · \*\*£(\d+\.\d)M\s+left\*\* · (\d+) changes? from your squad", md)
    assert cost and float(cost.group(1)) <= float(cost.group(2)) + 1e-9
    assert any("Prices as of the last FPL update" in str(c.value) for c in at.caption)
    code = "\n".join(str(c.value) for c in at.code)
    assert len([l for l in code.splitlines() if re.match(r"^(Sub \d: )?(GK|DEF|MID|FWD) ", l)]) == 15
    # one figure: the gain above the list = the Free Hit's figure in the chip calls and in "Why this week",
    # and the two totals shown differ by exactly it
    line = re.search(r"Free Hit XI \*\*(\d+\.\d) pts\*\* vs \*\*(\d+\.\d)\*\* for your XI \(\*\*([+-]\d+\.\d)\*\*\)", md)
    assert line and (float(line.group(3)) == 0 or
                     round(float(line.group(1)) - float(line.group(2)), 1) == float(line.group(3)))
    gain = re.search(r"for your XI \(\*\*([+-]\d+\.\d)\*\*\)", md)
    fh = calls[calls["Chip"] == "Free Hit"].iloc[0]
    week = int(at.selectbox(key="uc_fh_gw").value)
    if fh["Call"] == f"Play GW{week}":
        assert gain and fh["Why"].startswith(gain.group(1)), (gain, fh["Why"])
        assert f"\u25b6 {gain.group(1)}" in md
    assert not re.search(r"(?<![\d.])-0\.0+(?!\d)", md + code)
