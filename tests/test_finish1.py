"""Finish phase 1 (no call may change): the chip placement search solves only the plans its result reads, with the
full search's result; FPL calls share their connections. Each test fails on the code before."""
import http.server
import random
import threading

import pytest

import floodlit
import fpl_phase1_model as p1
import planner
import ui_html
from conftest import ROOT

FT = planner.FT_CHIPS
CHIPS = ("Free Hit", "Bench Boost", "Triple Captain", "Wildcard")
GWS = (17, 18, 19)


def _instance(seed: int) -> dict:
    """A search's placements (four expiring chips over three GWs, as 6624040's: 24 played, 6 let expire) and a plan for
    each as a solver could give it: the quick solve within its bound, the precise one between the quick one and that
    bound, the LP relaxation above both. Objectives on a coarse grid, so ties happen."""
    rng = random.Random(seed)
    expiring = {c: list(GWS) for c in CHIPS}
    play = (CHIPS, 3)
    placements = planner.chip_placements(expiring, play, set())
    let_go = [pl for pl in planner.let_go_placements(expiring, play, set()) if pl not in placements]
    base = {c: rng.uniform(0, 8) for c in CHIPS}
    plans = {}
    for pl in placements + let_go:
        best = 340 + sum(base[c] + rng.uniform(-3, 3) for c in pl)
        gap = rng.choice([0.0, 0.1, 0.5, 1.0, 1.7])
        quick = round((best - rng.uniform(0, gap)) * 2) / 2
        bound = quick + gap
        precise = min(bound, quick + rng.choice([0.0, 0.0, 0.2, 0.6]))

        def plan(obj, bnd, fast):
            weeks = [planner.Week(gw=g, chip=next((c for c, w in pl.items() if w == g), None),
                                  moves=[(rng.randint(1, 3), rng.randint(4, 6))] if rng.random() < 0.5 else [],
                                  free_transfers=1, hit=0, points=0.0, xi=[], captain=None, squad=[]) for g in GWS]
            ft_end = rng.randint(0, 3)
            return planner.Plan(weeks=weeks, total=obj - rng.uniform(0, 4) - ft_end, objective=obj, ft_end=ft_end,
                                bound=bnd, precise=not fast)
        key = tuple(sorted(pl.items()))
        plans[key] = {"quick": plan(quick, bound, True), "precise": plan(precise, precise + 0.1, False),
                      "relax": bound + rng.uniform(0, 1.5)}
        if rng.random() < 0.03:
            plans[key]["precise"] = None          # a re-solve that fails keeps the quick plan
    return {"placements": placements, "let_go": let_go, "plans": plans}


def _full_search(pls, let_go, quick_path, solve):
    """best_chip_placement's search before finish-1: every placement solved (quick when there are more than
    SHORTLIST_ALL), then each quick plan not within GAP_ABS whose bound reaches its group's best quick plan again."""
    if not quick_path:
        return [(pl, p) for pl in pls if (p := solve(pl, "precise")) is not None]
    quick = [(pl, p) for pl in pls if (p := solve(pl, "quick")) is not None]
    for _, p in quick:
        p.precise = p.precise or p.bound - p.objective <= planner.GAP_ABS
    keys = [planner.placement_groups(pl, let_go) for pl, _ in quick]
    groups = [[x for x, k in zip(quick, keys) if g in k] for g in dict.fromkeys(g for k in keys for g in k)]
    again = []
    for rows in groups:
        top = max((p.objective for _, p in rows), default=float("inf"))
        again += [pl for pl, p in rows if not p.precise and p.bound >= top and pl not in again]
    fine = [(pl, p) for pl in again if (p := solve(pl, "precise")) is not None]
    return [next((x for x in fine if x[0] == pl), (pl, p)) for pl, p in quick]


def _run(inst, monkeypatch, full: bool):
    import copy
    counts = {"quick": 0, "precise": 0, "relax": 0}

    def plan_weeks(*a, chip_weeks=None, play=None, precise=True, relax=False, **k):
        how = "relax" if relax else "precise" if precise else "quick"
        counts[how] += 1
        return copy.deepcopy(inst["plans"][tuple(sorted({c: chip_weeks[c] for c in play[0]}.items()))][how])
    monkeypatch.setattr(planner, "plan_weeks", plan_weeks)
    if full:
        monkeypatch.setattr(planner.PlacementSearch, "run",
                            lambda self: _full_search(self.pls, [self.pls[i] for i in range(len(self.pls))
                                                                 if planner.PLAYED not in self.keys[i]],
                                                      self.quick, self.solve))
    out = planner.best_chip_placement(None, None, 0.0, 1, {c: 19 for c in CHIPS}, 17, {}, inst["placements"], None,
                                      inst["let_go"])
    monkeypatch.undo()
    placed, gone, gains, without = out
    return (placed, gone, {c: (g["gw"], round(g["pts"], 9), g["why"]) for c, g in gains.items()},
            {c: (p.objective, p.total, p.ft_end, p.precise) for c, p in without.items()}), counts


def test_the_placement_search_solves_fewer_plans_with_the_full_searchs_result(monkeypatch):
    full_solves = new_solves = 0
    for seed in range(250):
        inst = _instance(seed)
        want, n_full = _run(inst, monkeypatch, full=True)
        got, n_new = _run(inst, monkeypatch, full=False)
        assert got == want, seed
        full_solves += n_full["quick"] + n_full["precise"]
        new_solves += n_new["quick"] + n_new["precise"]
    assert new_solves <= 0.6 * full_solves, (new_solves, full_solves)


def test_a_small_search_solves_each_plan_once_precisely(monkeypatch):
    """Up to SHORTLIST_ALL placements every plan is solved precisely (no quick solves), and only those that could win."""
    inst = _instance(7)
    expiring = {c: [17, 18] for c in ("Free Hit", "Bench Boost")}
    pls = planner.chip_placements(expiring, (("Free Hit", "Bench Boost"), 2), set())
    let_go = [pl for pl in planner.let_go_placements(expiring, (("Free Hit", "Bench Boost"), 2), set())
              if pl not in pls]
    assert len(pls) + len(let_go) <= planner.SHORTLIST_ALL
    rng = random.Random(3)
    inst["plans"] = {}
    for pl in pls + let_go:
        obj = 340 + 4 * len(pl) + rng.uniform(0, 2)
        weeks = [planner.Week(gw=g, chip=None, moves=[], free_transfers=1, hit=0, points=0.0, xi=[], captain=None,
                              squad=[]) for g in (17, 18)]
        inst["plans"][tuple(sorted(pl.items()))] = {
            "precise": planner.Plan(weeks=weeks, total=obj - 2, objective=obj, ft_end=1, bound=obj + 0.1),
            "quick": None, "relax": obj + 0.5}
    inst["placements"], inst["let_go"] = pls, let_go
    want, n_full = _run(inst, monkeypatch, full=True)
    got, n_new = _run(inst, monkeypatch, full=False)
    assert got == want
    assert n_new["quick"] == 0 and n_new["precise"] <= n_full["precise"]


class _Server(http.server.BaseHTTPRequestHandler):
    seen: list = []
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        _Server.seen.append((self.client_address[1], self.headers.get("Cookie")))
        body = b'{"ok": 1}'
        self.send_response(200)
        self.send_header("Set-Cookie", "visitor=someone; Path=/")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def test_fpl_calls_share_one_connection_and_keep_no_cookies():
    """A new connection to FPL costs ~0.4 s, a reused one ~0.05 s: every call goes through one pool of connections.
    Like requests.get, it keeps no cookies between calls (one user's answer never sets another's request)."""
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Server)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        _Server.seen = []
        url = f"http://127.0.0.1:{srv.server_address[1]}/api/x/"
        for _ in range(3):
            assert p1._request_json(url, label="test") == {"ok": 1}
        ports = {port for port, _ in _Server.seen}
        assert len(_Server.seen) == 3 and len(ports) == 1, _Server.seen
        assert all(cookie is None for _, cookie in _Server.seen), _Server.seen
    finally:
        srv.shutdown()


# ── The data job: A1-03, A1-04 ────────────────────────────────────────────────────────────────────────────────────

def test_model_v2_reads_last_seasons_columns_as_numbers():
    """A1-04: with no last-season rows (a season's start, a new arrival) every column is of mixed objects, and fillna
    on it downcasts, which pandas will stop doing: a future pandas could change the projections silently."""
    import types
    import warnings
    import pandas as pd
    import fpl_model_v2 as v2
    data = types.SimpleNamespace(
        pm=pd.DataFrame({"player_id": [1, 1], "kickoff": pd.to_datetime(["2026-09-01", "2026-09-08"], utc=True),
                         "round": [1, 2], "minutes": [90, 90], "team": [1, 1], "fixture": [1, 2],
                         "expected_goals": [0.5, 0.5], "expected_assists": [0.1, 0.1], "saves": [0, 0],
                         "bonus": [0, 0], "yellow_cards": [0, 0], "red_cards": [0, 0], "defensive_contribution": [0, 0],
                         "pos": ["MID", "MID"]}),
        tm=pd.DataFrame({"fixture": [1, 2], "team": [1, 1], "xg": [1.5, 1.5], "xg_opp": [1.0, 1.0]}),
        ls_player=pd.DataFrame(columns=["ls_xg", "ls_expo", "ls_xa", "ls_expo_a", "ls_dc_app60", "ls_dc_hits",
                                        "ls_apps", "ls_bonus", "ls_min", "ls_yc", "ls_rc", "ls_saves", "ls_expo_c"]),
        players=pd.DataFrame({"pos": ["MID"]}, index=[1]))
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        rates = v2.player_rates(data, pd.Timestamp("2026-09-20", tz="UTC"), 3)
    assert rates.loc[1, "share_xg"] > 0


def test_a_news_run_that_crashes_says_so_and_the_next_one_clears_it(tmp_path, monkeypatch, capsys):
    """A1-05: the news step can't fail the data job (continue-on-error), so a crash left only the last good note."""
    import json
    import sys
    from datetime import datetime, timezone
    sys.path.insert(0, str(ROOT / "jobs"))
    import collect_news
    import news
    import precompute
    meta = tmp_path / "pipeline_meta.json"
    meta.write_text(json.dumps({"generated_at": "2026-12-23T16:34:00+00:00"}), encoding="utf-8")
    monkeypatch.setattr(collect_news, "META_PATH", meta)
    monkeypatch.setattr(collect_news.note_failure, "__defaults__", (meta,))

    def boom(*a, **k):
        raise KeyError("items")
    monkeypatch.setattr(collect_news, "run", boom)
    assert collect_news.main() == 1
    note = json.loads(meta.read_text(encoding="utf-8"))[news.RUN_META_KEY]
    assert note["status"] == "failed" and note["error"] == "KeyError" and note["at"]
    assert "::warning title=News::The news run failed: KeyError" in capsys.readouterr().out
    now = datetime(2026, 12, 23, 20, 0, tzinfo=timezone.utc)
    line = news.status_line({"updated": "2026-12-23T14:00:00Z"}, {**note, "at": "2026-12-23T19:00:00Z"}, now)
    assert line == "The news couldn't be updated 1h ago: these are the facts from 6h ago."
    assert collect_news.sync_meta({"sources": {}, "facts": {}}, meta)               # a run that completes clears it
    assert json.loads(meta.read_text(encoding="utf-8"))[news.RUN_META_KEY] == {"status": "ok"}
    assert not collect_news.sync_meta({"sources": {}, "facts": {}}, meta)           # and then writes nothing
    assert news.status_line({"updated": "2026-12-23T18:00:00Z"}, {"status": "ok"}, now) == \
        "News updated 2h ago, checked every hour."
    assert news.RUN_META_KEY in precompute.CARRIED_META_KEYS                         # a projections run keeps it


def test_workflow_actions_run_on_node_24_and_are_pinned_by_commit():
    """A1-02 (GitHub's Node 20 deprecation warnings) and A13-05 (actions pinned by tag, not commit)."""
    import re
    for name in ("precompute.yaml", "tests.yaml"):
        text = (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
        uses = re.findall(r"uses: (actions/[\w-]+)@(\S+)\s*(#.*)?", text)
        assert uses, name
        for action, ref, note in uses:
            assert re.fullmatch(r"[0-9a-f]{40}", ref) and "Node 24" in (note or ""), (name, action, ref)


def test_warnings_sent_to_github_are_escaped():
    """A13-05: a pipeline warning echoed as a '::warning::' line unescaped could be cut at a line break or a '%'."""
    import sys
    sys.path.insert(0, str(ROOT / "jobs"))
    from precompute_due import github_warning
    assert github_warning("Odds: 1, 2", "50% left\nsee run") == "::warning title=Odds%3A 1%2C 2::50%25 left%0Asee run"
    text = (ROOT / ".github" / "workflows" / "precompute.yaml").read_text(encoding="utf-8")
    assert "print(f\"::warning" not in text and text.count("github_warning(") >= 2


def test_the_dev_container_keeps_streamlits_protections_on():
    """A13-05: the Codespaces dev container ran Streamlit with its CORS and XSRF checks off."""
    text = (ROOT / ".devcontainer" / "devcontainer.json").read_text(encoding="utf-8")
    assert "enableXsrfProtection false" not in text and "enableCORS false" not in text


def test_the_data_jobs_note_holds_no_runner_paths():
    """A1-03: pipeline_meta.json's "files" held the runner's absolute paths (/home/runner/work/...), read by nothing."""
    src = (ROOT / "precompute.py").read_text(encoding="utf-8")
    assert '"files": {' not in src and ".as_posix())" not in src


# ── Rare case #5 (A8-01): a squad player FPL added after the last data run ─────────────────────────────────────────

def test_a_squad_player_missing_from_the_projections_gets_a_row_at_0_points():
    import math
    import pandas as pd
    import transfer_maths as tm
    df = pd.DataFrame({"player_id": [1, 2], "player_name": ["A A", "B B"], "position": ["Midfielder", "Forward"],
                       "team_name": ["Arsenal", "Spurs"], "team_id": [1, 18], "price": [6.0, 7.0],
                       "expected_pts": [5.0, 4.0], "proj_gw17": [5.0, 4.0], "start_gw17": [0.9, 0.8],
                       "gw17_opponent": ["CRY", "LIV"], "gw17_difficulty": [2.0, 4.0], "is_blank_next_gw": [False, False],
                       "has_history": [True, True], "xpts_source": ["v2", "v2"], "chance_of_playing": [100, 75]})
    boot = {"elements": [{"id": 9, "first_name": "New", "second_name": "Signing", "web_name": "Signing", "team": 18,
                          "element_type": 3, "now_cost": 82, "status": "a", "chance_of_playing_next_round": None,
                          "selected_by_percent": "1.5"}],
            "element_types": [{"id": 3, "singular_name": "Midfielder"}], "teams": [{"id": 18, "name": "Spurs"}]}
    rows = tm.unprojected_rows(df, [9, 404], boot)                 # 404: not in FPL's list either: no row
    assert len(rows) == 1
    r = rows.iloc[0]
    assert (r["player_id"], r["player_name"], r["position"], r["team_name"], r["price"]) == (9, "New Signing", "Midfielder", "Spurs", 8.2)
    assert r["expected_pts"] == 0.0 and r["proj_gw17"] == 0.0 and math.isnan(r["start_gw17"])     # 0 points, start unknown
    assert (r["gw17_opponent"], r["gw17_difficulty"]) == ("LIV", 4.0)                              # his club's fixture
    assert tm.is_unprojected(r) and not r["has_history"] and r["chance_of_playing"] == 100.0
    assert not tm.is_unprojected(df.iloc[0]) and not tm.is_unprojected(df.assign(**{tm.UNPROJECTED_COL: None}).iloc[0])


def test_the_data_jobs_change_check_says_a_player_was_added():
    import projection_inputs as pi
    els = [{"id": i, "now_cost": 50, "status": "a", "chance_of_playing_next_round": None} for i in range(1, 6)]
    old, new = pi.fingerprint(els, []), pi.fingerprint(els + [{"id": 6, "now_cost": 45, "status": "a"}], [])
    assert pi.changes(old, new)[0] == "1 new player in FPL"
    assert pi.changes({k: v for k, v in old.items() if k != "player_count"}, new) == ["player prices changed",
                                                                                      "player status or chance of playing changed"]


# ── Layout: Home's three calls on a phone's first screen (A9-03), their order (A11-05), Fixtures' chips (A11-02) ──

def test_a_card_line_keeps_its_figure_on_a_phone_and_the_rest_for_wider_screens():
    card = ui_html.call_card_html("Chips", "PLAY WC", [
        ui_html.CardLine("+9.8 over 6 GWs", " \u00b7 plan WC GW17 \u00b7 TC GW18"),
        ui_html.CardLine("Top 1,000 (GW16): Haaland 94%", wide_only=True), ("about 0.7 pts more", "help")])
    assert "<div class='home-decision-sub'>+9.8 over 6\u00a0GWs<span class='fl-wide-only'> \u00b7 plan WC GW17" in card
    assert "<div class='fl-wide-only home-decision-sub'>Top 1,000 (GW16): Haaland 94%</div>" in card
    phone = floodlit.CSS.split(f"@media (max-width: {floodlit.PHONE_MAX_PX}px)")
    assert any(".fl-wide-only { display: none !important; }" in block.split("@media")[0] for block in phone[1:])


def test_the_wildcard_line_doesnt_point_at_the_plan_its_card_links():
    week = planner.Week(17, "Wildcard", [(1, 2), (3, 4)], 1, 0, 60.0, [], None, [])
    plan = planner.Plan(weeks=[week], total=60.0, objective=60.0, ft_end=1)
    assert planner.first_week_line({"call": "wildcard", "wildcard": plan}, {}) == "Play the Wildcard: 2 changes"


def test_home_places_its_blocks_with_a_grid_so_the_pitch_can_come_last():
    css = floodlit.CSS
    assert "grid-template-rows: auto auto 1fr" in css and "div:has(> .st-key-fl_home_right) { grid-column: 2; grid-row: 1 / 4; }" in css
    src = (ROOT / "fpl_dashboard.py").read_text(encoding="utf-8")
    assert '("fl_home_lead", "fl_home_right", "fl_home_left")' in src     # the transfer card, the right column, the pitch


def test_the_team_lists_height_follows_from_how_many_teams_it_holds():
    # two 44 px chips a row, then the 44 px cell for typing, then the buttons' row (measured: 5 teams 198 px, 11 348 px)
    assert [floodlit.team_chips_px(n) for n in (0, 1, 2, 5, 11)] == [98, 98, 148, 198, 348]
    assert "min-height: 348px" in floodlit.team_chips_css(11) and f"max-width: {floodlit.PHONE_MAX_PX}px" in floodlit.team_chips_css(11)
    assert 'grid-template-columns: repeat(2, minmax(0, 1fr))' in floodlit.CSS
