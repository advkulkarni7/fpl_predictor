"""The Season page's records, from FPL's own data: entry/{id}/history/ (each GW's points, hits and rank),
entry/{id}/transfers/, entry/{id}/event/{gw}/picks/ (the XI, the armband and its multiplier after autosubs) and
the points the app already fetches (event/{gw}/live/). Pure functions: the page fetches (cached) and renders.

  counted_gws(events, fixtures)              the GWs counted: finished, or all their matches played (provisional)
  with_entry_rank(gw_rows, entry, last)      the latest GW's rank as the header shows it (FPL's entry)
  season_by_gw(gw_rows, last_finished)       each counted GW: points, hits, overall rank and how it moved
  transfer_window(transfer, transfers, ...)  the GWs a transfer is judged over
  transfer_record(...)                       each transfer (a Wildcard week as one block): points, net gain, hit
  captain_week(gw, picks, points)            one GW's armband against the best captain in the XI, in hindsight
  *_rows(...)                                the same as table rows to show
"""
from __future__ import annotations

import fpl_season

HIT_PTS = 4          # FPL's cost of each transfer beyond the free ones
CAPTAIN_MULT = 2     # the armband doubles a player's points
TRIPLE_MULT = 3      # Triple Captain trebles them
XI_SLOTS = 11        # pick positions 1-11 are the XI, 12-15 the bench
FREE_HIT, WILDCARD, TRIPLE = "freehit", "wildcard", "3xc"   # FPL's chip names (history "chips", picks "active_chip")
PLAYER_LIST_MAX = 3  # a Wildcard block names this many players a side, then "+N more"

NO_FINISHED_GW_LINE = "Your season record starts here once all your first gameweek's matches have been played."
RECORDS_DOWN_LINE = "FPL didn't answer for your transfer and captain records. Try again in a few minutes."
SEASON_NOTE = ("From FPL's own history, each GW once all its matches are played. Points: FPL's GW points, before hits. "
               "Rank move: how your overall rank changed that GW.")
TRANSFER_RECORD_HELP = (
    "Each transfer: the points the player in scored minus the points the player out scored, over the same GWs: from "
    "the transfer's GW until the player in left your team (or the last GW played, while he's still yours). Free Hit "
    "weeks are left out, and so are their transfers: that squad reverts. A Wildcard week is one block.")
HIT_HELP = (f"FPL charges {HIT_PTS} pts for each transfer beyond your free ones. Each hit goes on a transfer made after "
            f"that GW's free ones, and it paid off when that transfer's net gain beat the {HIT_PTS} pts.")
CAPTAIN_RECORD_HELP = (
    "Points are each player's own, before the armband. FPL's own multipliers: when your captain didn't play, the "
    "vice wore the armband, and a Triple Captain counts three times. Best pick: the player in your XI (as you picked "
    "it, before autosubs) who scored the most. Missed: what the armband would have added on him, his points minus "
    "your captain's once more (twice with a Triple Captain).")


def last_finished(events: list) -> int:
    """The last finished GW from FPL's events (bootstrap-static); 0 before any has finished."""
    return max([int(e["id"]) for e in events or [] if e.get("finished")] or [0])


def counted_gws(events: list, fixtures) -> dict:
    """The GWs the Season page counts: each one FPL has finished, then each next one whose matches have all been played
    by the data job's rule (fpl_season.counted_fixture_ids: finished or finished_provisional, score and stats in). So a
    GW counts the night its last match ends, before FPL finishes it (bonus confirmed, a day or so later). fixtures: FPL's
    fixture records or a DataFrame of them. {"last": the last GW counted (0 before any), "provisional": the counted GWs
    FPL hasn't finished, oldest first}."""
    done = last_finished(events)
    counted = fpl_season.counted_fixture_ids(fixtures)
    rows = fixtures.to_dict("records") if hasattr(fixtures, "to_dict") else fixtures or []
    played: dict[int, bool] = {}
    for f in rows:
        gw = f.get("event")
        if gw is None or gw != gw:      # not scheduled yet (None, or NaN in a DataFrame)
            continue
        played[int(gw)] = played.get(int(gw), True) and int(f["id"]) in counted
    last = done
    while played.get(last + 1):
        last += 1
    return {"last": last, "provisional": list(range(done + 1, last + 1))}


def with_entry_rank(gw_rows: list, entry: dict, last: int) -> list:
    """entry/{id}/history/ rows with the latest counted GW's overall rank set to FPL's entry/{id}/ overall rank, the
    header's figure (team_view.header_figures), when the entry's current GW is that GW: while a GW is provisional the
    two differ (22 Dec, GW16: history 1,883,025, entry 1,981,552), so every page shows one rank and the latest GW's
    rank move follows from it. The season total likewise (batch 1, A3-01): the entry's summary_overall_points, which
    the history's total_points lags while the GW is live (4713363: 1,170 vs 1,174). Past GWs keep their own ranks and
    totals. Unchanged when the entry is for another GW (a later one being played) or gives neither. last:
    counted_gws' "last"."""
    e = entry or {}
    rank, gw, pts = e.get("summary_overall_rank"), e.get("current_event"), e.get("summary_overall_points")
    new = {**({"overall_rank": int(rank)} if rank else {}), **({"total_points": int(pts)} if pts is not None else {})}
    if not new or gw is None or int(gw) != int(last):
        return list(gw_rows or [])
    return [dict(r, **new) if r.get("event") is not None and int(r["event"]) == int(last) else r
            for r in gw_rows or []]


def provisional_text(provisional: list[int]) -> str:
    """'GW16 provisional: bonus may still change' for the counted GWs FPL hasn't finished; '' when there are none."""
    if not provisional:
        return ""
    gws = [f"GW{g}" for g in provisional]
    return f"{gws[0] if len(gws) == 1 else ', '.join(gws[:-1]) + ' and ' + gws[-1]} provisional: bonus may still change"


def _order(t: dict) -> tuple[int, str]:
    """A transfer's place in the season: its GW, then the time it was made."""
    return int(t.get("event") or 0), str(t.get("time", ""))


def _chip_gws(chips_played: list, name: str) -> set[int]:
    return {int(c.get("event") or 0) for c in chips_played or [] if c.get("name") == name}


def signed(v: int) -> str:
    """'+3', '−2' or '0' (never '+0' or '-0')."""
    v = int(v)
    return "0" if v == 0 else f"+{v}" if v > 0 else f"\u2212{abs(v)}"


def rank_move_text(change: int | None) -> str:
    """'Climbed 12,345', 'Dropped 4,321', 'No change'; '–' with nothing to compare."""
    if change is None:
        return "\u2013"
    return f"Climbed {change:,}" if change > 0 else f"Dropped {-change:,}" if change < 0 else "No change"


# ── The season by GW ─────────────────────────────────────────────────────────────────────────────

def season_by_gw(gw_rows: list, last_finished: int) -> list[dict]:
    """Each GW the team played up to last_finished (the page passes counted_gws' "last"), oldest first: {"gw", "points"
    (FPL's GW points, before hits), "hits",
    "total" (season points after hits), "rank" (overall rank after it; None if FPL gave none), "rank_move"
    (the rank before it minus the rank after it: above 0 climbed; None for the first GW)}."""
    rows = sorted((r for r in gw_rows or [] if r.get("event") is not None and int(r["event"]) <= int(last_finished)),
                  key=lambda r: int(r["event"]))
    out, before = [], None
    for r in rows:
        rank = int(r["overall_rank"]) if r.get("overall_rank") else None
        out.append({"gw": int(r["event"]), "points": int(r.get("points") or 0),
                    "hits": int(r.get("event_transfers_cost") or 0), "total": int(r.get("total_points") or 0),
                    "rank": rank, "rank_move": (before - rank) if before and rank else None})
        before = rank or before
    return out


def season_rows(season: list[dict]) -> list[dict]:
    """season_by_gw as table rows, the latest GW first."""
    return [{"GW": f"GW{r['gw']}", "Points": r["points"], "Hits": f"\u2212{r['hits']}" if r["hits"] else "0",
             "Overall rank": f"{r['rank']:,}" if r["rank"] else "\u2013", "Rank move": rank_move_text(r["rank_move"])}
            for r in reversed(season)]


# ── The transfer record ──────────────────────────────────────────────────────────────────────────

def left_in(transfer: dict, transfers: list, fh_gws: set) -> int | None:
    """The GW the transfer's player in was next transferred out (a Free Hit's transfers don't count: that squad
    reverts); None while he's still in your team."""
    pin = int(transfer["element_in"])
    out = [int(t["event"]) for t in transfers or [] if int(t["element_out"]) == pin
           and _order(t) > _order(transfer) and int(t.get("event") or 0) not in fh_gws]
    return min(out) if out else None


def transfer_window(transfer: dict, transfers: list, fh_gws: set, last_finished: int) -> list[int]:
    """The GWs a transfer is judged over: from its GW until the player in left your team (the GW before he was
    transferred out, left_in), or the last GW counted (last_finished: counted_gws' "last") while he's still in it.
    Free Hit GWs are left out: your Free Hit squad played those."""
    left = left_in(transfer, transfers, fh_gws)
    end = int(last_finished) if left is None else min(left - 1, int(last_finished))
    return [g for g in range(int(transfer["event"]), end + 1) if g not in fh_gws]


def hit_verdict(net: int, hit: int) -> str:
    """Whether a hit paid off over its transfer's window: the net gain against the points it cost."""
    if not hit:
        return ""
    return "paid off" if net > hit else "broke even" if net == hit else "didn't pay off"


def transfer_record(transfers: list, chips_played: list, gw_points: dict, hit_costs: dict,
                    last_finished: int) -> list[dict]:
    """Each transfer made in a counted GW (up to last_finished), the latest first. Free Hit transfers are left out
    (that squad reverts); a Wildcard week is one block. gw_points: {gw: {player_id: points}}; hit_costs: {gw: points
    FPL charged}.
    Each entry: {"gw", "wildcard", "moves": [{"out", "in", "gws", "out_pts", "in_pts", "net", "hit", "still_in"}],
    "out_pts", "in_pts", "net", "hit", "verdict"}. A GW's hits go on the transfers made after its free ones
    (the last ones made), HIT_PTS each; "verdict" says whether that transfer's net gain paid for its hit."""
    fh, wc = _chip_gws(chips_played, FREE_HIT), _chip_gws(chips_played, WILDCARD)
    kept = sorted((t for t in transfers or []
                   if 1 <= int(t.get("event") or 0) <= int(last_finished) and int(t["event"]) not in fh), key=_order)
    by_gw: dict[int, list] = {}
    for t in kept:
        by_gw.setdefault(int(t["event"]), []).append(t)
    entries = []
    for gw in sorted(by_gw, reverse=True):
        ts = by_gw[gw]
        n_hits = 0 if gw in wc else min(len(ts), int((hit_costs or {}).get(gw, 0) or 0) // HIT_PTS)
        moves = []
        for k, t in enumerate(ts):
            gws = transfer_window(t, transfers, fh, last_finished)
            pout, pin = int(t["element_out"]), int(t["element_in"])
            out_pts = sum(int((gw_points.get(g) or {}).get(pout, 0)) for g in gws)
            in_pts = sum(int((gw_points.get(g) or {}).get(pin, 0)) for g in gws)
            moves.append({"out": pout, "in": pin, "gws": gws, "out_pts": out_pts, "in_pts": in_pts,
                          "net": in_pts - out_pts, "hit": HIT_PTS if k >= len(ts) - n_hits else 0,
                          "still_in": left_in(t, transfers, fh) is None})
        blocks = [moves] if gw in wc else [[m] for m in reversed(moves)]     # the latest transfer first
        for ms in blocks:
            net, hit = sum(m["net"] for m in ms), sum(m["hit"] for m in ms)
            entries.append({"gw": gw, "wildcard": gw in wc, "moves": ms, "out_pts": sum(m["out_pts"] for m in ms),
                            "in_pts": sum(m["in_pts"] for m in ms), "net": net, "hit": hit,
                            "verdict": hit_verdict(net, hit)})
    return entries


def transfer_totals(record: list[dict]) -> dict:
    """{"transfers" (Free Hits aside), "net" (points over their windows), "hits", "hit_pts", "hits_paid"}."""
    hits = [e for e in record if e["hit"]]
    return {"transfers": sum(len(e["moves"]) for e in record), "net": sum(e["net"] for e in record),
            "hits": sum(e["hit"] for e in record) // HIT_PTS, "hit_pts": sum(e["hit"] for e in record),
            "hits_paid": sum(1 for e in hits if e["verdict"] == "paid off")}


def _names(ids: list[int], names: dict) -> str:
    shown = [str(names.get(i, i)) for i in ids[:PLAYER_LIST_MAX]]
    more = len(ids) - PLAYER_LIST_MAX
    return ", ".join(shown) + (f" +{more} more" if more > 0 else "")


def window_text(gws: list[int], still_in: bool) -> str:
    """'GW7–15', 'GW12', 'GW14–15, still yours'; '–' when the player in left in the GW he came."""
    if not gws:
        return "\u2013"
    span = f"GW{gws[0]}" if gws[0] == gws[-1] else f"GW{gws[0]}\u2013{gws[-1]}"
    return f"{span}, still yours" if still_in else span


def transfer_rows(record: list[dict], names: dict) -> list[dict]:
    """transfer_record as table rows (names: {player_id: FPL short name}), the latest first."""
    rows = []
    for e in record:
        ms = e["moves"]
        if e["wildcard"]:
            gw, window = f"GW{e['gw']} Wildcard", f"each player's own stay ({len(ms)} transfers)"
        else:
            gw, window = f"GW{e['gw']}", window_text(ms[0]["gws"], ms[0]["still_in"])
        hit = f"\u2212{e['hit']}, {e['verdict']}: {signed(e['net'] - e['hit'])} after it" if e["hit"] else ""
        rows.append({"GW": gw, "Out": _names([m["out"] for m in ms], names), "In": _names([m["in"] for m in ms], names),
                     "Window": window, "Out pts": e["out_pts"], "In pts": e["in_pts"], "Net": signed(e["net"]),
                     "Hit": hit})
    return rows


# ── The captain record ───────────────────────────────────────────────────────────────────────────

def captain_week(gw: int, picks: dict, points: dict) -> dict:
    """One GW's armband from FPL's picks (entry/{id}/event/{gw}/picks/), whose multipliers are final once FPL has
    finished the GW (provisional until then):
    when the captain didn't play FPL gives the vice his multiplier, and a Triple Captain's is 3. points:
    {player_id: points} that GW. The best captain in hindsight is the XI player (picks 1-11 as picked, before
    autosubs) with the most points, your captain on a tie. Returns {"gw", "captain" (who wore the armband; None
    when neither captain nor vice played), "named", "vice_took_over", "triple", "multiplier", "captain_pts"
    (his own points), "best", "best_pts", "missed" (the armband points the best pick would have added)}."""
    rows = picks.get("picks") or []
    named = next((int(p["element"]) for p in rows if p.get("is_captain")), None)
    arm = max(rows, key=lambda p: int(p.get("multiplier") or 0), default=None)
    arm = arm if arm is not None and int(arm.get("multiplier") or 0) > 1 else None
    triple = picks.get("active_chip") == TRIPLE
    mult = int(arm["multiplier"]) if arm else (TRIPLE_MULT if triple else CAPTAIN_MULT)
    cap = int(arm["element"]) if arm else None
    subs_in = {int(a["element_in"]) for a in picks.get("automatic_subs") or []}
    subs_out = {int(a["element_out"]) for a in picks.get("automatic_subs") or []}
    xi = [int(p["element"]) for p in rows if int(p.get("position") or 0) <= XI_SLOTS
          and int(p["element"]) not in subs_in] + sorted(subs_out)
    pts = lambda pid: int(points.get(pid, 0)) if pid is not None else 0
    best = max(xi, key=lambda pid: (pts(pid), pid == cap), default=None)
    return {"gw": int(gw), "captain": cap, "named": named, "vice_took_over": cap is not None and cap != named,
            "triple": triple, "multiplier": mult, "captain_pts": pts(cap), "best": best, "best_pts": pts(best),
            "missed": max(0, pts(best) - pts(cap)) * (mult - 1)}


def captain_totals(weeks: list[dict]) -> dict:
    """{"weeks", "armband_pts" (what the armband added), "missed", "best_weeks" (GWs your captain was the best)}."""
    return {"weeks": len(weeks), "armband_pts": sum(w["captain_pts"] * (w["multiplier"] - 1) for w in weeks),
            "missed": sum(w["missed"] for w in weeks), "best_weeks": sum(1 for w in weeks if w["missed"] == 0)}


ORDER_USUAL_BAND = 0.05   # an order match within this of its two-season average reads "about as well as usual"


def accuracy_text(gw: int, rows: list[dict]) -> str:
    """The latest scored GW of the projections' accuracy (tracking.py: one row a position) in plain words: how far
    off they were for players with recent minutes, how well they put players in order against the usual (the
    two-season average) and the share of the points scored they projected. '' without rows."""
    rows = [r for r in rows or [] if r.get("rank_final") == r.get("rank_final") and r.get("rank_final") is not None]
    if not rows:
        return ""
    n = sum(int(r.get("n_active") or 0) for r in rows)
    off = (sum(float(r["mae_active"]) * int(r.get("n_active") or 0) for r in rows) / n) if n else float("nan")
    order = sum(float(r["rank_final"]) for r in rows) / len(rows)
    usual = sum(float(r["two_season_avg"]) for r in rows) / len(rows)
    actual = sum(float(r.get("actual_total") or 0) for r in rows)
    share = sum(float(r.get("pred_total") or 0) for r in rows) / actual if actual else float("nan")
    how = ("better than usual" if order > usual + ORDER_USUAL_BAND
           else "worse than usual" if order < usual - ORDER_USUAL_BAND else "about as well as usual")
    parts = [f"GW{int(gw)}: the app put players in the right order {how} ({order:.2f}, usually {usual:.2f}; "
             "1 is a perfect order, 0 no better than chance)."]
    if off == off:
        parts.append(f"For players with recent minutes it was off by {off:.1f} pts a player.")
    if share == share:
        parts.append(f"In all, it projected {share * 100:.0f}% of the points scored.")
    return " ".join(parts)


def captain_rows(weeks: list[dict], names: dict) -> list[dict]:
    """captain_week as table rows (names: {player_id: FPL short name}), the latest first."""
    rows = []
    for w in sorted(weeks, key=lambda w: w["gw"], reverse=True):
        name = lambda pid: str(names.get(pid, pid))
        if w["captain"] is None:
            cap = f"None ({name(w['named'])} and the vice didn't play)"
        else:
            cap = name(w["captain"]) + (f" (vice, for {name(w['named'])})" if w["vice_took_over"] else "")
        cap += " \u00b7 Triple Captain" if w["triple"] else ""
        best = "your captain" if w["best"] == w["captain"] else name(w["best"])
        rows.append({"GW": f"GW{w['gw']}", "Captain": cap, "His pts": w["captain_pts"], "Best pick": best,
                     "Best pts": w["best_pts"], "Missed": w["missed"]})
    return rows
