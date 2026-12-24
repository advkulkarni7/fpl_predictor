"""Finish phase 3 (model and planner): each kept change, and each fix, fails on the code before."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest
import requests

import precompute
from conftest import ROOT


# ── A2-06: a plan the cards quote close to the chosen one is solved precisely ─────────────────────────────────────

def _plan(total: float, precise: bool, slack: float, moves=()):
    import planner
    week = planner.Week(gw=17, chip=None, moves=list(moves), free_transfers=1, hit=0, points=50.0, xi=[], captain=None,
                        squad=[])
    return planner.Plan(weeks=[week], total=total, objective=total, ft_end=1, bound=total + slack, precise=precise)


def test_a_runner_up_within_two_points_is_solved_precisely(monkeypatch):
    """Audit A2-06 (1662143): the roll plan, solved only to the fast 0.5% gap, played a week 1.1 pts below its best,
    so its total and its gap to the chosen plan on the cards were off. Settled calls left it so."""
    import planner
    calls = []

    def fake(*args, week1=None, precise=True, **kw):
        calls.append((week1, precise))
        if week1 == "use":
            return _plan(100.0, precise, 0.1, moves=[(1, 2)])
        return _plan(99.4 if precise else 98.3, precise, 0.05 if precise else 1.2)   # roll: 1.1 short when fast
    monkeypatch.setattr(planner, "plan_weeks", fake)
    monkeypatch.setattr(planner, "SPECULATE_FREE", False)
    squad = pd.DataFrame({"player_id": [1]})
    r = planner.roll_or_use(squad, squad, 0.0, 1, {}, 17)
    assert r["call"] == "use" and not r["close"]            # settled on the fast solves: roll can't reach 100
    assert r["roll"].total == 99.4 and r["roll"].precise and "roll" in r["resolved"]
    far = []                                                  # a plan more than 2 pts behind keeps its fast solve

    def fake_far(*args, week1=None, precise=True, **kw):
        far.append((week1, precise))
        return _plan(100.0, precise, 0.1, moves=[(1, 2)]) if week1 == "use" else _plan(95.0, precise, 1.2)
    monkeypatch.setattr(planner, "plan_weeks", fake_far)
    assert planner.roll_or_use(squad, squad, 0.0, 1, {}, 17)["roll"].total == 95.0 and ("roll", True) not in far


# ── A8-04: the team-free projections in FPL's short names when FPL is down ──────────────────────────────────────

def test_the_data_job_stores_fpls_short_names():
    df = pd.DataFrame({"player_id": [1, 2], "player_name": ["Bart Verbruggen", "Someone New"], "team_id": [5, 6],
                       "team_name": ["Brighton", "Unknown FC"]})
    boot = {"elements": [{"id": 1, "web_name": "Verbruggen"}], "teams": [{"id": 5, "short_name": "BHA"}]}
    out = precompute.add_short_names(df, boot)
    assert list(out["player_short"]) == ["Verbruggen", "Someone New"] and list(out["team_short"]) == ["BHA", "Unknown FC"]
    assert "web_name" not in out.columns           # transfer_maths._name would prefer it over the app's own names


def test_with_fpl_down_the_projections_show_short_names(offline_app, offline_data, tmp_path, monkeypatch):
    """Audit A8-04: FPL timing out showed 'Bart Verbruggen … David Raya Martín' (the short names came from the
    bootstrap that failed)."""
    import fpl_phase1_model as p1
    data = tmp_path / "data"
    shutil.copytree(offline_data, data)
    boot = json.loads(json.loads(__import__("gzip").decompress(
        (ROOT / "tests" / "fixtures" / "offline" / "fpl" / "bootstrap-static.json.gz").read_bytes()))["body"])
    f = data / "player_fixture_scores.csv"
    p = pd.read_csv(f)
    web = {e["id"]: e["web_name"] for e in boot["elements"]}
    p["player_short"] = p["player_id"].map(web)          # as the data job now writes it (add_short_names)
    p["team_short"] = p["team_id"].map({t["id"]: t["short_name"] for t in boot["teams"]})
    p.to_csv(f, index=False)
    monkeypatch.setenv("FPL_DATA_DIR", str(data))

    def down(url, timeout):
        raise requests.exceptions.Timeout("FPL down")
    monkeypatch.setattr(p1, "_http_get", down)
    monkeypatch.setattr(p1.time, "sleep", lambda s: None)      # FPL's retry pauses
    from test_pages_offline import _open, _raw
    at = _open(5558831, "Home")
    raw = _raw(at)
    text = raw + " " + " ".join(str(v) for d in at.dataframe for v in d.value.to_numpy().ravel())
    assert "Top projected players next GW" in raw, raw[:500]
    assert "Verbruggen" in text and "Bart Verbruggen" not in text
