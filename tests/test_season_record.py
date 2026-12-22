"""The Season page's records (season_record): the transfer window, net gain, hits that paid off or didn't, the vice
taking the armband and the best captain in hindsight. No network: hand-built FPL answers."""
import season_record as sr


def tr(out_id: int, in_id: int, gw: int, time: str = "") -> dict:
    """One entry/{id}/transfers/ row."""
    return {"element_out": out_id, "element_in": in_id, "event": gw, "time": time}


def pts(by_gw: dict) -> dict:
    """{gw: {player_id: points}} with every GW 1-15 present (players not named scored 0)."""
    return {g: dict(by_gw.get(g, {})) for g in range(1, 16)}


# ── The transfer window ─────────────────────────────────────────────────────────────────────────

def test_the_window_runs_until_the_player_in_left_or_the_last_finished_gw():
    a = tr(1, 2, 5)
    later = tr(2, 3, 9)                    # the player in (2) sold in GW9: his window is GW5-8
    assert sr.transfer_window(a, [a, later], set(), 15) == [5, 6, 7, 8]
    assert sr.transfer_window(later, [a, later], set(), 12) == [9, 10, 11, 12]   # still in: up to the last finished


def test_a_free_hit_week_leaves_the_window_and_its_transfers_dont_end_it():
    a = tr(1, 2, 5)
    fh_sale = tr(2, 7, 7)                  # sold on the Free Hit in GW7: the squad reverts, he's still yours
    real_sale = tr(2, 3, 10)
    assert sr.transfer_window(a, [a, fh_sale, real_sale], {7}, 15) == [5, 6, 8, 9]


def test_the_record_scores_the_window_and_leaves_free_hit_transfers_out():
    transfers = [tr(1, 2, 5), tr(4, 5, 7), tr(2, 3, 9)]
    points = pts({5: {1: 2, 2: 9}, 6: {1: 6, 2: 1}, 7: {1: 5, 2: 5}, 8: {1: 0, 2: 8}, 9: {2: 12}})
    rec = sr.transfer_record(transfers, [{"name": "freehit", "event": 7}], points, {}, 15)
    assert [e["gw"] for e in rec] == [9, 5]                       # the GW7 Free Hit transfer is out
    first = rec[-1]
    assert first["moves"][0]["gws"] == [5, 6, 8]                  # GW5 until he left (GW9), the Free Hit GW aside
    assert (first["out_pts"], first["in_pts"], first["net"]) == (8, 18, 10)
    assert first["hit"] == 0 and first["verdict"] == ""


# ── Hits ─────────────────────────────────────────────────────────────────────────────────────────

def test_a_hit_goes_on_the_transfer_after_the_free_one_and_is_judged_over_its_window():
    free = tr(1, 2, 6, "2026-10-01T10:00")
    extra = tr(3, 4, 6, "2026-10-02T10:00")           # made after the free one: this one cost the -4
    points = pts({6: {1: 2, 2: 3, 3: 1, 4: 6}, 7: {3: 2, 4: 5}})
    rec = sr.transfer_record([free, extra], [], points, {6: 4}, 7)
    by_in = {e["moves"][0]["in"]: e for e in rec}
    assert by_in[2]["hit"] == 0
    assert by_in[4]["hit"] == 4 and by_in[4]["net"] == 8 and by_in[4]["verdict"] == "paid off"   # +8 over GW6-7


def test_a_hit_that_did_not_pay_off():
    free = tr(1, 2, 6, "2026-10-01T10:00")
    extra = tr(3, 4, 6, "2026-10-02T10:00")
    points = pts({6: {3: 5, 4: 6}, 7: {3: 2, 4: 3}})     # +2 over the window against a -4
    rec = sr.transfer_record([free, extra], [], points, {6: 4}, 7)
    hit = next(e for e in rec if e["hit"])
    assert hit["moves"][0]["in"] == 4 and hit["net"] == 2 and hit["verdict"] == "didn't pay off"
    assert sr.transfer_totals(rec) == {"transfers": 2, "net": 2, "hits": 1, "hit_pts": 4, "hits_paid": 0}
    assert sr.hit_verdict(4, 4) == "broke even"


def test_a_wildcard_week_is_one_block_with_no_hit():
    wc = [tr(1, 2, 6, "2026-10-01T10:00"), tr(3, 4, 6, "2026-10-01T10:01"), tr(5, 6, 6, "2026-10-01T10:02")]
    points = pts({6: {2: 4, 4: 4, 6: 4, 1: 1, 3: 1, 5: 1}})
    rec = sr.transfer_record(wc, [{"name": "wildcard", "event": 6}], points, {6: 0}, 6)
    assert len(rec) == 1 and rec[0]["wildcard"] and len(rec[0]["moves"]) == 3
    assert rec[0]["net"] == 9 and rec[0]["hit"] == 0


# ── The captain record ───────────────────────────────────────────────────────────────────────────

def picks(rows: list[tuple], chip: str | None = None, subs: list[tuple] = ()) -> dict:
    """An entry/{id}/event/{gw}/picks/ answer: rows of (player_id, position, multiplier, captain, vice)."""
    return {"active_chip": chip, "automatic_subs": [{"element_out": o, "element_in": i} for o, i in subs],
            "picks": [{"element": e, "position": p, "multiplier": m, "is_captain": c, "is_vice_captain": v}
                      for e, p, m, c, v in rows]}


def xi(captain: int = 1, vice: int = 2, cap_mult: int = 2) -> list[tuple]:
    """Players 1-11 in the XI, 12-15 on the bench."""
    return [(p, p, cap_mult if p == captain else (0 if p > 11 else 1), p == captain, p == vice) for p in range(1, 16)]


def test_the_vice_takes_the_armband_when_the_captain_did_not_play():
    # FPL's picks after the GW: the captain (1) had no minutes, moved to the bench (13) with multiplier 0, the vice
    # (2) got his multiplier 2 and the first sub (12) came on
    rows = [(1, 13, 0, True, False), (2, 2, 2, False, True)] + [(p, p, 1, False, False) for p in range(3, 12)] \
        + [(12, 1, 1, False, False), (13, 12, 0, False, False), (14, 14, 0, False, False), (15, 15, 0, False, False)]
    w = sr.captain_week(8, picks(rows, subs=[(1, 12)]), {2: 7, 3: 5, 12: 15})
    assert w["captain"] == 2 and w["named"] == 1 and w["vice_took_over"]
    assert w["captain_pts"] == 7 and w["multiplier"] == 2
    assert w["best"] == 2 and w["missed"] == 0           # the sub's 15 doesn't count: he wasn't in your XI
    assert sr.captain_rows([w], {1: "Haaland", 2: "Raya"})[0]["Captain"] == "Raya (vice, for Haaland)"


def test_the_best_captain_in_hindsight_and_what_the_armband_missed():
    w = sr.captain_week(9, picks(xi(captain=1)), {1: 6, 5: 13, 12: 20})
    assert (w["captain"], w["captain_pts"], w["best"], w["best_pts"], w["missed"]) == (1, 6, 5, 13, 7)
    for other in (3, 7):                                 # either side of the captain's id
        tie = sr.captain_week(9, picks(xi(captain=5)), {other: 9, 5: 9})
        assert tie["best"] == 5 and tie["missed"] == 0   # a tie goes to your captain


def test_a_triple_captain_counts_three_times():
    w = sr.captain_week(16, picks(xi(captain=1, cap_mult=3), chip="3xc"), {1: 6, 5: 13})
    assert w["triple"] and w["multiplier"] == 3
    assert w["missed"] == 14                             # (13 - 6) twice more
    assert sr.captain_totals([w]) == {"weeks": 1, "armband_pts": 12, "missed": 14, "best_weeks": 0}


def test_no_armband_points_when_neither_captain_nor_vice_played():
    rows = [(p, p, 1, p == 1, p == 2) for p in range(3, 12)] + [(1, 12, 0, True, False), (2, 13, 0, False, True)]
    w = sr.captain_week(5, picks(rows), {4: 8})
    assert w["captain"] is None and w["captain_pts"] == 0 and w["best"] == 4 and w["missed"] == 8


# ── Which GWs count: all matches played, provisional until FPL finishes the GW ─────────────────────

def match(fid: int, gw: int | None, played: bool = True) -> dict:
    """One FPL fixture record: played means FPL marked it finished_provisional and its score and stats are in."""
    return {"id": fid, "event": gw, "finished": False, "finished_provisional": played,
            "team_h_score": 2 if played else None, "team_a_score": 1 if played else None,
            "stats": [{"identifier": "goals_scored"}] if played else []}


def events(finished_through: int) -> list[dict]:
    return [{"id": g, "finished": g <= finished_through} for g in range(1, 20)]


def test_a_gw_counts_once_all_its_matches_are_played_and_is_provisional():
    fixtures = [match(1, 15), match(2, 15), match(3, 16), match(4, 16), match(5, 17, played=False),
                match(6, None, played=False)]                          # one not scheduled yet: no GW to hold up
    assert sr.counted_gws(events(15), fixtures) == {"last": 16, "provisional": [16]}
    assert sr.provisional_text([16]) == "GW16 provisional: bonus may still change"
    gw_rows = [{"event": g, "points": 50, "total_points": 50 * g, "overall_rank": 1000 - g} for g in (15, 16)]
    assert [r["gw"] for r in sr.season_by_gw(gw_rows, 16)] == [15, 16]   # the season total includes GW16


def test_a_match_still_to_play_means_the_gw_doesnt_count():
    fixtures = [match(1, 15), match(3, 16), match(4, 16, played=False)]
    assert sr.counted_gws(events(15), fixtures) == {"last": 15, "provisional": []}
    in_play = dict(match(4, 16), team_h_score=None, stats=[])         # ended in FPL's eyes, but no score or stats yet
    assert sr.counted_gws(events(15), [match(1, 15), match(3, 16), in_play])["last"] == 15


def test_the_latest_gw_shows_the_headers_rank_and_its_move_follows():
    import team_view
    rows = [{"event": 15, "points": 55, "total_points": 840, "overall_rank": 2867401},
            {"event": 16, "points": 102, "total_points": 942, "overall_rank": 1883025}]     # FPL's history, 22 Dec
    entry = {"current_event": 16, "summary_overall_rank": 1981552, "summary_event_points": 102}   # the header's entry
    header_rank = team_view.header_figures(entry, events(15))["rank"]
    season = sr.season_by_gw(sr.with_entry_rank(rows, entry, 16), 16)
    assert season[-1]["rank"] == header_rank == 1981552
    assert season[-1]["rank_move"] == 2867401 - 1981552                 # follows from the header's rank
    assert season[0]["rank"] == 2867401 and rows[1]["overall_rank"] == 1883025   # past GWs, and FPL's rows, kept
    assert sr.with_entry_rank(rows, {**entry, "current_event": 17}, 16) == rows   # the entry is for a later GW
    assert sr.with_entry_rank(rows, {**entry, "summary_overall_rank": None}, 16) == rows


def test_fpl_finishing_the_gw_drops_the_label():
    fixtures = [dict(match(f, gw), finished=True) for f, gw in ((1, 15), (3, 16), (4, 16))]
    assert sr.counted_gws(events(16), fixtures) == {"last": 16, "provisional": []}
    assert sr.provisional_text([]) == ""
    assert sr.counted_gws(events(0), []) == {"last": 0, "provisional": []}   # before the season: nothing counts
