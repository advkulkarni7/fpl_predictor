"""Transfer maths: score every transfer as the change in the best XI's points.

"Player in minus player out" is wrong whenever the player sold was on the bench or the player
bought would not start. What counts is how many points the best XI gains, re-picked after the swap
with the captain's double points included. Everything here works on the plan's horizon, HORIZON_GWS
weeks of points: next GW (expected_pts) and the proj_gw weeks after it; a move's gain over the horizon
sums the weekly best-XI changes.

  point_columns(df)            the weekly points columns over the horizon
  shift_to_next_gw(df, gw)     after a deadline, before new data: make proj_gw{gw} the next-GW points
  add_value_columns(df)        value picks: points over the horizon, per £m, start chance, likely starter
  xi_points(squad)             best-XI points per week (captain included)
  lineup(squad)                the best XI for next GW, by position, with the captain flagged
  pick_xi(squad)               My Squad's XI: lineup + captain (Cap EV), vice-captain, bench order
  autosub_points(...)          expected points from FPL autosubs (exact); best_bench(...) the order with the most
  captain_picks(xi)            a safe (high-ownership) and a differential (low-ownership) captain
  formation_totals(squad)      XI points for every legal formation
  single_moves(...)            every legal one-for-one swap, with next-GW and horizon XI gains
  pair_moves(...)              two-move options, with -4 per move beyond the free transfers
  hit_options(...)             options that need a hit and beat the best free option
  recommendation(...)          USE NOW / BORDERLINE / ROLL from the best next-GW gain (the fallback when
                               planner.py's week-by-week plan isn't available)
Budgets use selling prices (sell_price) for the players sold; at most 3 players per club.
"""
from __future__ import annotations

import functools
import itertools
from functools import reduce

import numpy as np
import pandas as pd

HORIZON_GWS = 6   # every multi-week figure covers the week-by-week plan's 6 GWs (planner.HORIZON; a test keeps
                  # them equal: one horizon everywhere, step D of the Floodlit work, 20 Dec 2026)
FIXTURE_WINDOW_GWS = 5   # the data job's fixture run (avg difficulty, blanks, doubles): config.FIXTURE_LOOKAHEAD there

HIT = 4
MAX_PER_CLUB = 3
MAX_FREE_TRANSFERS = 5
POS = ("Goalkeeper", "Defender", "Midfielder", "Forward")
POS_SHORT = {"Goalkeeper": "GK", "Defender": "DEF", "Midfielder": "MID", "Forward": "FWD"}   # FPL's short names
# (GK, DEF, MID, FWD) for every legal FPL formation
FORMATIONS = [(1, d, m, 10 - d - m) for d in range(3, 6) for m in range(2, 6) if 1 <= 10 - d - m <= 3]


def hit_cost(n_moves: int, free_transfers: int) -> int:
    return HIT * max(0, int(n_moves) - int(free_transfers))


def dgw_next(row) -> bool:
    """A double gameweek NEXT GW (two fixtures): n_fixtures, else is_double, from the data files. A
    double later in the 5-GW window (double_gws) doesn't count: captaincy and Triple Captain are for
    the next deadline."""
    try:
        n = row.get("n_fixtures")
        if n is not None and not pd.isna(n):
            return float(n) >= 2
        return bool(row.get("is_double", False) or False)
    except Exception:
        return False


def _proj_weeks(df: pd.DataFrame) -> list[int]:
    return sorted(int(c[7:]) for c in df.columns if c.startswith("proj_gw") and c[7:].isdigit())


def shift_to_next_gw(df: pd.DataFrame, next_gw: int) -> tuple[pd.DataFrame, bool]:
    """After a deadline the data files still describe the week that just started until the next
    precompute run. If proj_gw{next_gw} exists and earlier weeks are still there, make it the next-GW
    points: expected_pts = proj_gw{next_gw}, pts_low/pts_high scaled by the same ratio (the median
    ratio for players at 0 before), captain_ev recomputed (2 x xPts + 0.15 x the high-low gap), and the
    started weeks' proj_gw/start_gw columns dropped. Returns (frame, whether it shifted)."""
    col = f"proj_gw{int(next_gw)}"
    weeks = _proj_weeks(df)
    if col not in df.columns or not weeks or weeks[0] >= int(next_gw):
        return df, False
    new = pd.to_numeric(df[col], errors="coerce")
    if new.notna().sum() == 0:
        return df, False
    out = df.copy()
    new = new.fillna(0.0).clip(lower=0.0)
    old = pd.to_numeric(out.get("expected_pts", pd.Series(np.nan, index=out.index)), errors="coerce")
    has_old = old > 0
    for c in ("pts_low", "pts_high"):
        if c in out.columns:
            v = pd.to_numeric(out[c], errors="coerce")
            ratio = (v / old).where(has_old)
            out[c] = (new * ratio.fillna(ratio.median() if ratio.notna().any() else 1.0)).round(2)
    out["expected_pts"] = new.round(3)
    if {"pts_low", "pts_high"}.issubset(out.columns):
        out["captain_ev"] = captain_ev(new, out["pts_low"], out["pts_high"])
    else:
        out["captain_ev"] = captain_ev(new)
    started = [c for c in out.columns if c.startswith(("proj_gw", "start_gw"))
               and c.split("gw")[-1].isdigit() and int(c.split("gw")[-1]) < int(next_gw)]
    return out.drop(columns=started), True


CAP_EV_RANGE = 0.15   # Cap EV's bonus per point of the high-low gap (fpl_phase2_fixtures' captain score)


UNPROJECTED_COL = "no_projection"     # a squad player FPL added after the last data run (unprojected_rows)
UNPROJECTED_TEXT = "No projection yet: updated at the next data run"
# a projection row's columns that describe the club's fixtures, the same for every player of a club
_CLUB_COLS = ("is_blank", "is_double", "n_fixtures", "is_home", "opponent_encoded", "opp_strength", "difficulty",
              "gw_number", "avg_difficulty", "blank_gws", "double_gws", "non_blank_gws", "is_blank_next_gw",
              "is_home_next_gw", "fixture_trend", "fixture_run_label")


def is_unprojected(row) -> bool:
    """Whether a player's row is one of unprojected_rows' (no projection yet): False for a row without the flag."""
    v = row.get(UNPROJECTED_COL) if hasattr(row, "get") else None
    return v is not None and not pd.isna(v) and bool(v)


def unprojected_rows(df: pd.DataFrame, ids: list, bootstrap: dict) -> pd.DataFrame:
    """Rows for the squad's players the projections don't have (FPL added them after the last data run: audit A8-01),
    so none drops out of the squad or the money: from FPL's own list (name, club, position, price, status), every
    projected figure 0, start chances unknown, the fixture columns his club's (a teammate's row), flagged
    UNPROJECTED_COL. A player FPL doesn't list either gets no row. Empty when none is missing."""
    els = {int(e["id"]): e for e in bootstrap.get("elements", []) or []}
    pos = {int(t["id"]): t.get("singular_name") for t in bootstrap.get("element_types", []) or []}
    clubs = {int(t["id"]): t.get("name") for t in bootstrap.get("teams", []) or []}
    rows = []
    for pid in ids:
        e = els.get(int(pid))
        if e is None:
            continue
        mate = df[pd.to_numeric(df["team_id"], errors="coerce") == int(e["team"])].head(1)
        row = {}
        for c in df.columns:
            club = c in _CLUB_COLS or (c.startswith("gw") and c[2:].split("_")[0].isdigit())
            if club:
                row[c] = mate[c].iloc[0] if not mate.empty else np.nan
            elif c.startswith("start_gw") or not pd.api.types.is_numeric_dtype(df[c]):
                row[c] = np.nan if c.startswith("start_gw") else None
            else:
                row[c] = False if pd.api.types.is_bool_dtype(df[c]) else 0.0
        chance = e.get("chance_of_playing_next_round")
        row.update({"player_id": int(pid), "player_name": f"{e.get('first_name', '')} {e.get('second_name', '')}".strip(),
                    "position": pos.get(int(e["element_type"])), "team_name": clubs.get(int(e["team"])),
                    "team_id": int(e["team"]), "price": float(e.get("now_cost") or 0) / 10.0,
                    "player_status": e.get("status"), "chance_of_playing": 100.0 if chance is None else float(chance),
                    "selected_pct": float(e.get("selected_by_percent") or 0.0), UNPROJECTED_COL: True})
        rows.append(row)
    return pd.DataFrame(rows, columns=[*df.columns, *([UNPROJECTED_COL] if UNPROJECTED_COL not in df.columns else [])])


def captain_ev(pts, low=None, high=None) -> pd.Series:
    """Cap EV, the captain score: 2 x points + CAP_EV_RANGE x the high-low gap (2 x points without one)."""
    base = 2.0 * pd.to_numeric(pts, errors="coerce")
    if low is None or high is None:
        return base.round(2)
    return (base + CAP_EV_RANGE * (pd.to_numeric(high, errors="coerce") - pd.to_numeric(low, errors="coerce"))).round(2)


def point_columns(df: pd.DataFrame) -> list[str]:
    """Next GW (expected_pts) followed by the proj_gw weeks after it: HORIZON_GWS weeks in all."""
    weeks = sorted((c for c in df.columns if c.startswith("proj_gw") and c[7:].isdigit()),
                   key=lambda c: int(c[7:]))
    now = "expected_pts" if "expected_pts" in df.columns else "predicted_pts"
    return [now] + weeks[1:HORIZON_GWS]


VALUE_MIN_START = 0.6   # value lists only show players likely to start: mean start chance over the horizon


def add_value_columns(df: pd.DataFrame, min_start: float = VALUE_MIN_START) -> pd.DataFrame:
    """The one value measure, on the same weeks as the transfer maths (HORIZON_GWS):
      pts_horizon     next GW + the proj_gw weeks after it
      value_horizon   pts_horizon per £m
      start_horizon   mean chance of starting over those weeks (start_gw columns; else p_plays_full)
      likely_starter  start_horizon >= min_start, so cheap players who rarely start don't flood the value lists;
                     False when the start chance is unknown (it reads "start chance unknown", never likely)"""
    if df is None or df.empty or "price" not in df.columns:
        return df
    out = df.copy()
    cols = [c for c in point_columns(out) if c in out.columns]
    pts = out[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).clip(lower=0.0).sum(axis=1)
    out["pts_horizon"] = pts.round(2)
    price = pd.to_numeric(out["price"], errors="coerce")
    out["value_horizon"] = (pts / price.where(price > 0)).fillna(0.0).round(3)
    weeks = [int(c[7:]) for c in cols if c.startswith("proj_gw")]
    first = (min(weeks) - 1) if weeks else None
    start_cols = [f"start_gw{g}" for g in ([first] if first else []) + weeks if f"start_gw{g}" in out.columns]
    if start_cols:
        start = out[start_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    elif "p_plays_full" in out.columns:
        start = pd.to_numeric(out["p_plays_full"], errors="coerce")
    else:
        start = pd.Series(np.nan, index=out.index)
    out["start_horizon"] = start.round(2)
    out["likely_starter"] = start.notna() & (start >= min_start)
    return out


def _matrix(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)


def _prefix(vals: np.ndarray) -> np.ndarray:
    """(..., n, W) -> (..., n+1, W): sum of the top k values for k = 0..n, per week."""
    s = -np.sort(-vals, axis=-2)
    zero = np.zeros(s.shape[:-2] + (1,) + s.shape[-1:])
    return np.concatenate([zero, np.cumsum(s, axis=-2)], axis=-2)


def _xi_from_prefix(pref: dict) -> np.ndarray:
    """Best-XI points (captain doubled) from per-position top-k sums. Every formation starts the
    best player in each position, so the captain is the best of the four position leaders."""
    best = None
    for counts in FORMATIONS:
        if any(pref[p].shape[-2] - 1 < k for p, k in zip(POS, counts)):
            continue
        tot = reduce(np.add, (pref[p][..., k, :] for p, k in zip(POS, counts)))
        best = tot if best is None else np.maximum(best, tot)
    if best is None:
        return np.zeros(1)
    cap = reduce(np.maximum, (pref[p][..., 1, :] for p in POS if pref[p].shape[-2] > 1))
    return best + cap


def _squad_prefix(P: np.ndarray, pos: np.ndarray) -> dict:
    return {p: _prefix(P[..., pos == p, :]) for p in POS}


def xi_points(squad: pd.DataFrame, cols: list[str] | None = None) -> np.ndarray:
    """Best-XI points per week (captain included) for a 15-man squad."""
    cols = cols or point_columns(squad)
    return _xi_from_prefix(_squad_prefix(_matrix(squad, cols), squad["position"].to_numpy()))


def lineup(squad: pd.DataFrame, col: str | None = None) -> tuple[pd.DataFrame, float]:
    """(best XI for one week in position order with a 'captain' column, XI points incl. captain)."""
    col = col or point_columns(squad)[0]
    sq = squad.reset_index(drop=True).copy()
    sq["_pts"] = pd.to_numeric(sq[col], errors="coerce").fillna(0.0)
    ranked = {p: sq[sq["position"] == p].sort_values("_pts", ascending=False, kind="stable") for p in POS}
    best, best_tot = None, -1e9
    for counts in FORMATIONS:
        if any(len(ranked[p]) < k for p, k in zip(POS, counts)):
            continue
        xi = pd.concat([ranked[p].head(k) for p, k in zip(POS, counts)])
        if xi["_pts"].sum() > best_tot + 1e-9:
            best, best_tot = xi, xi["_pts"].sum()
    if best is None:
        return sq.head(0).assign(captain=False), 0.0
    best = best.copy()
    best["captain"] = False
    best.loc[best["_pts"].idxmax(), "captain"] = True
    total = float(best_tot + best["_pts"].max())
    return best.drop(columns="_pts"), round(total, 2)


def reliability(df: pd.DataFrame) -> pd.Series:
    """Chance a player plays his part: p_plays_full, else FPL's chance of playing, else 1."""
    if "p_plays_full" in df.columns:
        return pd.to_numeric(df["p_plays_full"], errors="coerce").fillna(1.0).clip(0.0, 1.0)
    if "chance_of_playing" in df.columns:
        return (pd.to_numeric(df["chance_of_playing"], errors="coerce").fillna(100.0) / 100.0).clip(0.0, 1.0)
    return pd.Series(1.0, index=df.index)


def _pts(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce").fillna(0.0) if col in df.columns else pd.Series(0.0, index=df.index)


def vice_captain(xi: pd.DataFrame, captain_id, col: str = "expected_pts") -> pd.Series | None:
    """The vice: best of the rest of the XI by xPts x reliability, a blank next GW scoring 0."""
    pool = xi[xi["player_id"] != captain_id]
    if pool.empty:
        return None
    score = _pts(pool, col) * reliability(pool)
    if "is_blank_next_gw" in pool.columns:
        score = score.where(~pool["is_blank_next_gw"].fillna(False).astype(bool), 0.0)
    return pool.loc[score.idxmax()]


LOW_START = 0.75   # captain / vice flagged below this chance of starting: FPL's yellow flag is 75%
XI_MIN = {"Defender": 3, "Midfielder": 2, "Forward": 1}   # FPL's legal formation, outfield
XI_MAX = {"Defender": 5, "Midfielder": 5, "Forward": 3}
AUTOSUB_MIN_WEIGHT = 1e-6   # outcomes rarer than this are skipped: ~1.5x faster, the same result to
                            # 0.001 pts on team 5558831 (at most 4,608 outcomes, so < 0.2 pts in theory)


NO_MINUTES_SHARE = 0.58   # of a regular's non-starts, the share with 0 minutes (the rest come off the
                          # bench, and FPL only autosubs 0 minutes): 2025/26, players with 2+ starts in their
                          # previous 4 GWs, 2,302 non-starts; 0.58 for 2, 3 and 4 previous starts alike


def _blank(df: pd.DataFrame) -> pd.Series:
    return (df["is_blank_next_gw"].fillna(False).astype(bool) if "is_blank_next_gw" in df.columns
            else pd.Series(False, index=df.index))


def start_chance(df: pd.DataFrame) -> pd.Series:
    """Chance each player starts next GW: start_gw{next GW} (the minutes model), else reliability; 0
    with no fixture."""
    weeks = _proj_weeks(df)
    col = f"start_gw{min(weeks)}" if weeks else None       # the first proj_gw week is next GW
    p = (pd.to_numeric(df[col], errors="coerce").fillna(reliability(df)) if col in df.columns
         else reliability(df)).clip(0.0, 1.0)
    return p.where(~_blank(df), 0.0)


def play_chance(df: pd.DataFrame) -> pd.Series:
    """Chance each player gets any minutes next GW (what FPL's autosubs go by): a non-start is 0
    minutes NO_MINUTES_SHARE of the time; 0 with no fixture."""
    return (1.0 - (1.0 - start_chance(df)) * NO_MINUTES_SHARE).where(~_blank(df), 0.0)


def autosubs(xi_pos: list[str], absent: list[bool], bench_pos: list[str], bench_plays: list[bool]) -> list[bool]:
    """FPL autosubs for one outcome: which bench players come on. The bench goalkeeper replaces an
    absent goalkeeper; each absent outfield starter, in XI order, is replaced by the first unused
    bench outfield player who played and keeps a legal formation (absent starters still count)."""
    on = [False] * len(bench_pos)
    count = {p: sum(1 for q in xi_pos if q == p) for p in XI_MIN}
    for pos, gone in zip(xi_pos, absent):
        if not gone:
            continue
        for j, (bp, plays) in enumerate(zip(bench_pos, bench_plays)):
            if on[j] or not plays or (bp == "Goalkeeper") != (pos == "Goalkeeper"):
                continue
            if pos != "Goalkeeper":
                after = {**count, pos: count[pos] - 1}
                after[bp] += 1
                if any(after[p] < XI_MIN[p] or after[p] > XI_MAX[p] for p in XI_MIN):
                    continue
                count = after
            on[j] = True
            break
    return on


def _absent_count_dist(probs: list[float]) -> np.ndarray:
    """Distribution of how many of these players miss the GW (each plays with his own chance)."""
    dist = np.array([1.0])
    for p in probs:
        dist = np.convolve(dist, [p, 1.0 - p])
    return dist


def autosub_points(xi: pd.DataFrame, bench: pd.DataFrame, col: str = "expected_pts",
                   chance_xi: pd.Series | None = None, chance_bench: pd.Series | None = None) -> float:
    """Expected points the bench adds through FPL autosubs, exactly: the starters' absences per
    position x every bench outcome. bench in autosub order; a sub who plays scores xPts / chance."""
    cx = (play_chance(xi) if chance_xi is None else chance_xi).to_numpy(dtype=float)
    cb = (play_chance(bench) if chance_bench is None else chance_bench).to_numpy(dtype=float)
    pts_b = _pts(bench, col).to_numpy(dtype=float)
    if_plays = np.where(cb > 0, pts_b / np.where(cb > 0, cb, 1.0), 0.0)
    xi_pos = xi["position"].tolist()
    bench_pos = bench["position"].tolist()
    by_pos = {p: [c for q, c in zip(xi_pos, cx) if q == p] for p in POS}
    dists = {p: _absent_count_dist(v) for p, v in by_pos.items()}
    order = tuple(p for p in POS for _ in by_pos[p])     # XI order: GK, DEF, MID, FWD
    bench_t = tuple(bench_pos)
    # every bench outcome (who plays) with its chance, worked out once rather than per absence pattern
    outcomes = []
    for plays in itertools.product((False, True), repeat=len(bench_pos)):
        chance = 1.0
        for j, s in enumerate(plays):
            chance *= cb[j] if s else 1.0 - cb[j]
        outcomes.append((plays, chance))
    total = 0.0
    for counts in np.ndindex(*(len(dists[p]) for p in POS)):
        w = 1.0
        for p, k in zip(POS, counts):
            w *= dists[p][k]
        if w < AUTOSUB_MIN_WEIGHT:
            continue
        absent = []
        for p, k in zip(POS, counts):
            absent += [True] * k + [False] * (len(by_pos[p]) - k)
        absent = tuple(absent)
        for plays, chance in outcomes:
            pw = w * chance
            if pw < AUTOSUB_MIN_WEIGHT:
                continue
            on = _autosubs_on(order, absent, bench_t, plays)
            total += pw * sum(if_plays[j] for j in range(len(on)) if on[j])
    return round(total, 3)


@functools.lru_cache(maxsize=65536)
def _autosubs_on(xi_pos: tuple, absent: tuple, bench_pos: tuple, plays: tuple) -> tuple:
    """autosubs() for one outcome, cached: it depends only on positions, so the same outcomes come up
    again across bench orders, squads and GWs."""
    return tuple(autosubs(list(xi_pos), list(absent), list(bench_pos), list(plays)))


def low_start_warnings(roles: dict) -> list[str]:
    """One line per captain / vice-captain (role -> player row or None) whose chance of starting is
    under LOW_START, e.g. "Captain Saka has a 60% chance to start: a safer pick may score more"."""
    out = []
    for role, row in roles.items():
        if row is None:
            continue
        chance = float(start_chance(pd.DataFrame([row])).iloc[0])
        if chance < LOW_START:
            out.append(f"{role} {row['player_name']} has a {round(chance * 100):.0f}% chance to start: a safer pick may score more")
    return out


SAFE_OWNERSHIP = 15.0          # % owned: a "template" captain most rivals also have (the usual FPL line)
DIFFERENTIAL_OWNERSHIP = 10.0  # % owned: few rivals have him
DIFFERENTIAL_MIN_SHARE = 0.8   # a differential captain must project >= 80% of the best captain's points


def captain_picks(xi: pd.DataFrame, col: str = "expected_pts") -> dict:
    """{"safe": row or None, "differential": row or None} from the XI's expected points and FPL
    ownership (selected_pct): safe = the best scorer owned by >= SAFE_OWNERSHIP (none if nobody is),
    differential = the best scorer owned by < DIFFERENTIAL_OWNERSHIP if he projects at least
    DIFFERENTIAL_MIN_SHARE of the best. Players with no fixture or under LOW_START are left out."""
    pts = _pts(xi, col)
    own = (pd.to_numeric(xi["selected_pct"], errors="coerce") if "selected_pct" in xi.columns
           else pd.Series(np.nan, index=xi.index)).fillna(0.0)
    ok = (pts > 0) & (start_chance(xi) >= LOW_START)
    if not ok.any():
        return {"safe": None, "differential": None}
    best = pts[ok].max()
    template = ok & (own >= SAFE_OWNERSHIP)
    safe = xi.loc[pts[template].idxmax()] if template.any() else None
    has_own = "selected_pct" in xi.columns           # no ownership data: no differential
    rare = ok & has_own & (own < DIFFERENTIAL_OWNERSHIP) & (pts >= DIFFERENTIAL_MIN_SHARE * best)
    return {"safe": safe, "differential": xi.loc[pts[rare].idxmax()] if rare.any() else None}


def best_bench(xi: pd.DataFrame, bench: pd.DataFrame, col: str = "expected_pts") -> tuple[pd.DataFrame, float]:
    """(the bench in the outfield order with the most expected autosub points, goalkeeper last;
    those points)."""
    if bench.empty:
        return bench.reset_index(drop=True), 0.0
    gk = bench[bench["position"] == "Goalkeeper"]
    out = bench[bench["position"] != "Goalkeeper"]
    cx = play_chance(xi)
    cb_out, cb_gk = play_chance(out), play_chance(gk)      # each player's own chance: once, not per order
    best, best_pts = None, -1.0
    for perm in itertools.permutations(range(len(out))):
        order = pd.concat([out.iloc[list(perm)], gk])
        chance = pd.concat([cb_out.iloc[list(perm)], cb_gk])
        pts = autosub_points(xi, order, col, chance_xi=cx, chance_bench=chance)
        if pts > best_pts + 1e-9:
            best, best_pts = order, pts
    return best.reset_index(drop=True), best_pts


def _lineup_blanks_zero(squad: pd.DataFrame, col: str) -> tuple[pd.DataFrame, float]:
    """lineup, with a player who has no fixture next GW (is_blank_next_gw) counting 0."""
    if "is_blank_next_gw" not in squad.columns:
        return lineup(squad, col)
    blank = squad["is_blank_next_gw"].fillna(False).astype(bool)
    xi, total = lineup(squad.assign(_xi_pts=_pts(squad, col).where(~blank, 0.0)), "_xi_pts")
    return xi.drop(columns="_xi_pts"), total


def xi_total_and_range(squad: pd.DataFrame, col: str = "expected_pts") -> tuple[float, float | None, float | None]:
    """(XI total, low, high) for next GW: the XI pick_xi starts, its top scorer doubled, plus the
    expected autosub points, and the 80% 'likely' range of that total simulated from each player's
    own low / high projections (None, None without pts_low / pts_high). My Squad and Season Tracker
    show this."""
    xi, total = _lineup_blanks_zero(squad, col)
    auto = best_bench(xi, squad[~squad["player_id"].isin(xi["player_id"])], col)[1] if not xi.empty else 0.0
    total = total + auto                 # unrounded: the pages round once, to one decimal
    if xi.empty or not {"pts_low", "pts_high"}.issubset(xi.columns):
        return total, None, None
    lo, hi = xi_total_range(xi, col)
    return total, max(0.0, lo + auto), hi + auto


def _captain_score(xi: pd.DataFrame, col: str) -> tuple[pd.Series, str]:
    """(the score the captain is picked on, its name): Cap EV when the data has it, else xPts."""
    score = pd.to_numeric(xi["captain_ev"], errors="coerce") if "captain_ev" in xi.columns else None
    return (_pts(xi, col), "xPts") if score is None or score.isna().all() else (score, "Cap EV")


def captain_score(xi: pd.DataFrame, col: str = "expected_pts") -> pd.Series:
    """The score the captain is picked on: Cap EV when the data has it, else the points column."""
    return _captain_score(xi, col)[0]


def captain_gain(xi: pd.DataFrame, col: str = "expected_pts", mult: int = 2) -> tuple[str, float, float, str] | None:
    """(the next-best captain's name, the points the armband on the pick gains over him, the pick's projection less
    his, the score the pick is made on: "Cap EV" or "xPts"); None with fewer than two players. The next best is
    the second on the captain score; the projections are as shown (one decimal). The captain's points count mult
    times (2, a Triple Captain 3) and the other's still once, so the gain is (mult - 1) x the difference. A
    difference below 0: the captain score's bonus for a higher ceiling is what puts the pick first."""
    if len(xi) < 2:
        return None
    score, unit = _captain_score(xi, col)
    top2 = score.fillna(-1e9).nlargest(2)
    pts = _pts(xi, col)
    lead = round(round(float(pts.loc[top2.index[0]]), 1) - round(float(pts.loc[top2.index[1]]), 1), 1)
    return str(xi.loc[top2.index[1], "player_name"]), round((int(mult) - 1) * lead, 1), lead, unit


# Scout's two-player compare: (label, column, format, which is better). Each figure in its own units.
COMPARE_ROWS = [
    ("Projected points next GW", "expected_pts", "{:.2f}", "higher"),
    (f"Points over {HORIZON_GWS} GWs", "pts_horizon", "{:.1f}", "higher"),
    ("Price", "price", "£{:.1f}M", "lower"),
    (f"Points per £m, {HORIZON_GWS} GWs", "value_horizon", "{:.2f}", "higher"),
    # the data job's fixture run covers its own window (FIXTURE_WINDOW_GWS), not the horizon
    (f"Avg fixture difficulty, next {FIXTURE_WINDOW_GWS} GWs", "avg_difficulty", "{:.2f}", "lower"),
    (f"Blank GWs, next {FIXTURE_WINDOW_GWS}", "blank_gws", "{:.0f}", "lower"),
    (f"Double GWs, next {FIXTURE_WINDOW_GWS}", "double_gws", "{:.0f}", "higher"),
]


def compare_players(a: pd.Series, b: pd.Series) -> tuple[list[dict], list[str]]:
    """(rows [{"label", "a", "b", "better": "a"/"b"/None}], facts): two players side by side, each
    figure in its own units, and plain facts on points and points per £m over the horizon (no blend, no %)."""
    rows = []
    for label, col, fmt, better in COMPARE_ROWS:
        va, vb = pd.to_numeric(a.get(col), errors="coerce"), pd.to_numeric(b.get(col), errors="coerce")
        if pd.isna(va) or pd.isna(vb):
            continue
        win = None if va == vb else ("a" if (va > vb) == (better == "higher") else "b")
        rows.append({"label": label, "a": fmt.format(va), "b": fmt.format(vb), "better": win})
    facts = []
    for col, what, dp in (("pts_horizon", f"points over {HORIZON_GWS} GWs", 1),
                          ("value_horizon", f"points per £m over {HORIZON_GWS} GWs", 2)):
        va, vb = float(a.get(col, 0) or 0), float(b.get(col, 0) or 0)
        if round(va - vb, dp) != 0:
            lead, gap = (a, va - vb) if va > vb else (b, vb - va)
            facts.append(f"{lead['player_name']}: {gap:.{dp}f} more {what}.")
    return rows, facts


def pick_xi(squad: pd.DataFrame, col: str = "expected_pts") -> dict:
    """My Squad's XI for next GW: the exact best XI (lineup), captain by Cap EV (xPts without it),
    vice-captain, the bench in the order with the most expected autosub points (autosub_xpts).
    total_xpts is lineup's total (top scorer doubled), before autosubs (xi_total_and_range adds them). A player
    with no fixture next GW (is_blank_next_gw) counts 0. start_warnings: captain / vice-captain with a
    start chance under LOW_START."""
    xi, _ = _lineup_blanks_zero(squad, col)
    return set_xi(xi.drop(columns="captain"), squad[~squad["player_id"].isin(xi["player_id"])], col)


def set_xi(xi: pd.DataFrame, bench: pd.DataFrame, col: str = "expected_pts") -> dict:
    """pick_xi's answer for a given starting XI (in position order) and bench: captain by Cap EV (xPts
    without it), vice-captain, the bench in autosub order; total_xpts the XI with its top scorer
    doubled, a blank counting 0."""
    if xi.empty:
        return {"formation": "", "starting_xi": xi, "bench": bench.head(0), "captain": None,
                "vice_captain": None, "total_xpts": 0.0, "autosub_xpts": 0.0, "blank_on_bench": 0,
                "start_warnings": []}
    pts = _pts(xi, col).where(~_blank(xi), 0.0)
    captain = xi.loc[captain_score(xi, col).fillna(-1e9).idxmax()]
    bench, auto = best_bench(xi, bench, col)
    vice = vice_captain(xi, captain["player_id"], col)
    counts = xi["position"].value_counts()
    return {
        "formation": f"{counts.get('Defender', 0)}-{counts.get('Midfielder', 0)}-{counts.get('Forward', 0)}",
        "starting_xi": xi.reset_index(drop=True),
        "bench": bench,
        "captain": captain,
        "vice_captain": vice,
        "total_xpts": round(float(pts.sum() + pts.max()), 2),
        "autosub_xpts": auto,
        "start_warnings": low_start_warnings({"Captain": captain, "Vice-captain": vice}),
        "blank_on_bench": int(bench["is_blank_next_gw"].fillna(False).astype(bool).sum())
        if "is_blank_next_gw" in bench.columns else 0,
    }


def actual_points(xi: pd.DataFrame, bench: pd.DataFrame, captain_id, vice_id, live: dict) -> dict:
    """What a line-up scored in a finished GW, as FPL counts it: the XI's points, autosubs (autosubs: a
    starter with 0 minutes is replaced by the first bench player who played, keeping a legal formation)
    and the captain's points once more, or the vice-captain's if the captain played 0 minutes. live:
    {player_id: {"points", "minutes"}}. Returns {"points", "autosubs", "captain_played"}."""
    def stat(i, key: str) -> float:
        return float((live.get(int(i)) or {}).get(key, 0) or 0)
    ids, b_ids = [int(i) for i in xi["player_id"]], [int(i) for i in bench["player_id"]]
    absent = [stat(i, "minutes") <= 0 for i in ids]
    on = autosubs(xi["position"].tolist(), absent, bench["position"].tolist(), [stat(j, "minutes") > 0 for j in b_ids])
    total = (sum(stat(i, "points") for i, a in zip(ids, absent) if not a)
             + sum(stat(j, "points") for j, o in zip(b_ids, on) if o))
    cap_played = captain_id is not None and stat(captain_id, "minutes") > 0
    if cap_played:
        total += stat(captain_id, "points")
    elif vice_id is not None and stat(vice_id, "minutes") > 0:
        total += stat(vice_id, "points")
    return {"points": round(total, 1), "autosubs": int(sum(on)), "captain_played": bool(cap_played)}


def formation_totals(squad: pd.DataFrame, col: str = "expected_pts") -> list[dict]:
    """[{formation, xpts}] for every legal formation the squad can field, best first; xpts counts
    the formation's top scorer twice, as lineup does."""
    sq = squad.assign(_p=_pts(squad, col))
    ranked = {p: sq[sq["position"] == p].sort_values("_p", ascending=False, kind="stable") for p in POS}
    out = []
    for counts in FORMATIONS:
        if any(len(ranked[p]) < k for p, k in zip(POS, counts)):
            continue
        xi = pd.concat([ranked[p].head(k) for p, k in zip(POS, counts)])
        out.append({"formation": f"{counts[1]}-{counts[2]}-{counts[3]}",
                    "xpts": float(xi["_p"].sum() + xi["_p"].max())})     # unrounded: the page rounds once
    return sorted(out, key=lambda r: r["xpts"], reverse=True)


XI_RANGE_SPREAD = 1.25   # widens each player's spread: teammates' points move together (shared clean
                         # sheets, goals and assists), which independent draws miss; chosen on 2025/26
                         # so 80% of actual XI totals land inside (analysis/exp_xi_range.py)


def xi_total_draws(xi: pd.DataFrame, col: str = "expected_pts", lo_col: str = "pts_low",
                   hi_col: str = "pts_high", sims: int = 20000, seed: int = 0, spread: float | None = None) -> np.ndarray:
    """Simulated totals of the XI's points (captain counted twice). Each player's points come from a
    split normal whose two sides take their spread from his own 10th / 90th percentile projections
    (FPL points are skewed), widened by XI_RANGE_SPREAD, floored at -1 and shifted so they average his
    expected points; so the totals average the XI's expected total. Players are drawn independently
    (the widening makes up for teammates' points moving together)."""
    rng = np.random.default_rng(seed)
    mu = pd.to_numeric(xi[col], errors="coerce").fillna(0.0).to_numpy(float)
    # a missing low / high is the expected value (filled by position: lineup renumbers its rows)
    lo = np.where(np.isnan(v := pd.to_numeric(xi[lo_col], errors="coerce").to_numpy(float)), mu, v) if lo_col in xi else mu
    hi = np.where(np.isnan(v := pd.to_numeric(xi[hi_col], errors="coerce").to_numpy(float)), mu, v) if hi_col in xi else mu
    k = XI_RANGE_SPREAD if spread is None else spread
    sd_lo = k * np.maximum(mu - lo, 0.0) / 1.2816
    sd_hi = k * np.maximum(hi - mu, 0.0) / 1.2816
    z = rng.standard_normal((sims, len(mu)))
    pts = np.maximum(mu + np.where(z < 0, sd_lo, sd_hi) * z, -1.0)
    # A split normal with a wider upper side averages above its centre (by 0.80 x the difference in
    # spreads, plus the floor): shift each player's draws so they average his expected points.
    pts -= pts.mean(axis=0) - mu
    mult = np.where(xi["captain"].astype(bool).values, 2.0, 1.0) if "captain" in xi else np.ones(len(mu))
    return (pts * mult).sum(axis=1)


def xi_total_range(xi: pd.DataFrame, col: str = "expected_pts", lo_col: str = "pts_low",
                   hi_col: str = "pts_high", q=(0.10, 0.90), sims: int = 20000, seed: int = 0,
                   spread: float | None = None) -> tuple[float, float]:
    """The q-quantiles (default 10th and 90th: the 'likely' range) of the simulated XI total."""
    total = xi_total_draws(xi, col, lo_col, hi_col, sims, seed, spread)
    return float(np.quantile(total, q[0])), float(np.quantile(total, q[1]))


def _sell_prices(squad: pd.DataFrame) -> np.ndarray:
    price = pd.to_numeric(squad["price"], errors="coerce")
    if "sell_price" in squad.columns:
        return pd.to_numeric(squad["sell_price"], errors="coerce").fillna(price).to_numpy(float)
    return price.to_numpy(float)


def _name(df: pd.DataFrame) -> pd.Series:
    return df["web_name"] if "web_name" in df.columns else df["player_name"]


def single_moves(squad: pd.DataFrame, pool: pd.DataFrame, bank: float, cols: list[str] | None = None,
                 extra_budget: float = 0.0) -> pd.DataFrame:
    """Every legal one-for-one swap with its best-XI gain next GW (gain_next) and over the horizon
    (gain_horizon). extra_budget widens the price limit (used to build pairs, where the other move
    can free money); rows whose own cost exceeds the bank are then marked fits_alone=False."""
    cols = cols or point_columns(squad)
    squad = squad.reset_index(drop=True)
    owned = set(squad["player_id"])
    pool = pool[~pool["player_id"].isin(owned)].reset_index(drop=True)
    if squad.empty or pool.empty:
        return pd.DataFrame()
    P, Q = _matrix(squad, cols), _matrix(pool, cols)
    pos, ppos = squad["position"].to_numpy(), pool["position"].to_numpy()
    sell = _sell_prices(squad)
    pprice = pd.to_numeric(pool["price"], errors="coerce").fillna(99.0).to_numpy(float).round(1)
    clubs = squad["team_name"].value_counts().to_dict()
    pclub = pool["team_name"].to_numpy()
    club_now = np.array([clubs.get(c, 0) for c in pclub])
    base_pref = _squad_prefix(P, pos)
    base = _xi_from_prefix(base_pref)
    out_names, in_names = _name(squad).to_numpy(), _name(pool).to_numpy()

    parts = []
    for i in range(len(squad)):
        p = pos[i]
        budget = round(float(sell[i]) + float(bank) + float(extra_budget), 1)
        club_after = club_now - (pclub == squad.at[i, "team_name"])
        idx = np.flatnonzero((ppos == p) & (pprice <= budget + 1e-6) & (club_after < MAX_PER_CLUB))
        if not len(idx):
            continue
        same = np.flatnonzero(pos == p)
        rest = P[same[same != i]]
        stack = np.concatenate([np.broadcast_to(rest, (len(idx),) + rest.shape), Q[idx][:, None, :]], axis=1)
        pref = dict(base_pref)
        pref[p] = _prefix(stack)
        gain = _xi_from_prefix(pref) - base
        cost = (pprice[idx] - sell[i]).round(1)
        parts.append(pd.DataFrame({
            "out_id": squad.at[i, "player_id"], "out_name": out_names[i], "out_team": squad.at[i, "team_name"],
            "in_row": idx, "in_id": pool["player_id"].to_numpy()[idx], "in_name": in_names[idx],
            "in_team": pclub[idx], "position": p, "out_sell": round(float(sell[i]), 1),
            "in_price": pprice[idx], "cost": cost, "fits_alone": cost <= round(float(bank), 1) + 1e-6,
            "gain_next": gain[:, 0].round(2), "gain_horizon": gain.sum(axis=1).round(2),
        }))
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    for c_in, c_out in (("fixture_run_label", "fixture_run"), ("is_blank_next_gw", "is_blank"),
                        ("double_gws", "double_gws"), ("is_double", "is_double"), ("n_fixtures", "n_fixtures"), ("predicted_price_change", "price_change"),
                        ("pts_low", "in_pts_low"), ("pts_high", "in_pts_high")):
        if c_in in pool.columns:
            out[c_out] = pool[c_in].to_numpy()[out["in_row"]]
    return out.sort_values(["gain_next", "gain_horizon"], ascending=False, kind="stable").reset_index(drop=True)


def replacements_for(singles: pd.DataFrame, out_id, n: int = 5) -> pd.DataFrame:
    """The best swaps for one player you own that fit your bank alone, best next-GW XI gain first:
    the list My Squad's inspector and the Transfer Planner's focus panel both show."""
    if singles is None or singles.empty:
        return pd.DataFrame(columns=["out_id", "in_id", "in_name", "cost", "gain_next", "gain_horizon"])
    rows = singles[(singles["out_id"] == out_id) & singles["fits_alone"].astype(bool)]
    return rows.sort_values(["gain_next", "gain_horizon"], ascending=False, kind="stable").head(n)


def best_singles(singles: pd.DataFrame) -> tuple[dict | None, dict | None]:
    """(best move for next GW, best move over the horizon) among swaps that fit the bank on their own."""
    if singles is None or singles.empty:
        return None, None
    ok = singles[singles["fits_alone"]] if "fits_alone" in singles.columns else singles
    if ok.empty:
        return None, None
    nxt = ok.sort_values(["gain_next", "gain_horizon"], ascending=False, kind="stable").iloc[0].to_dict()
    ahead = ok.sort_values(["gain_horizon", "gain_next"], ascending=False, kind="stable").iloc[0].to_dict()
    return nxt, ahead


def _shortlist(singles: pd.DataFrame, per_out: int) -> pd.DataFrame:
    keep = []
    for _, g in singles.groupby("out_id", sort=False):
        keep += [g.nlargest(per_out, "gain_next"), g.nlargest(per_out, "gain_horizon"),
                 g[g["cost"] < 0].nlargest(2, "gain_horizon")]
    return pd.concat(keep).drop_duplicates(["out_id", "in_id"]).reset_index(drop=True)


def pair_moves(squad: pd.DataFrame, pool: pd.DataFrame, bank: float, free_transfers: int,
               cols: list[str] | None = None, per_out: int = 5, top_n: int = 10) -> pd.DataFrame:
    """Two-move options scored together by the best-XI change, -4 per move beyond the free
    transfers. Candidates are the strongest swaps for each player sold (next GW, the horizon, and two that
    free money), so a downgrade that pays for an upgrade is found. Each set of moves appears once."""
    cols = cols or point_columns(squad)
    squad = squad.reset_index(drop=True)
    pool_free = pool[~pool["player_id"].isin(set(squad["player_id"]))].reset_index(drop=True)
    sell = _sell_prices(squad)
    pos = squad["position"].to_numpy()
    cheapest = pool_free.groupby("position")["price"].min().to_dict()
    extra = max(0.0, max(float(sell[j]) - float(cheapest.get(pos[j], 99.0)) for j in range(len(squad))))
    singles = single_moves(squad, pool_free, bank, cols, extra_budget=extra)
    if singles.empty:
        return pd.DataFrame()
    sl = _shortlist(singles, per_out)
    n = len(sl)
    a, b = np.triu_indices(n, k=1)
    out_id, in_id = sl["out_id"].to_numpy(), sl["in_id"].to_numpy()
    keep = (out_id[a] != out_id[b]) & (in_id[a] != in_id[b])
    cost = sl["cost"].to_numpy()
    keep &= (cost[a] + cost[b]).round(1) <= round(float(bank), 1) + 1e-6
    # club limit after both moves, checked for the two clubs bought into
    clubs = squad["team_name"].value_counts().to_dict()
    ot, it = sl["out_team"].to_numpy(), sl["in_team"].to_numpy()
    base_cnt = np.array([clubs.get(c, 0) for c in it])
    cnt_a = base_cnt[a] - (ot[a] == it[a]) - (ot[b] == it[a]) + 1 + (it[b] == it[a])
    cnt_b = base_cnt[b] - (ot[a] == it[b]) - (ot[b] == it[b]) + 1 + (it[a] == it[b])
    keep &= (cnt_a <= MAX_PER_CLUB) & (cnt_b <= MAX_PER_CLUB)
    a, b = a[keep], b[keep]
    if not len(a):
        return pd.DataFrame()
    P, Q = _matrix(squad, cols), _matrix(pool_free, cols)
    row_of = {pid: k for k, pid in enumerate(squad["player_id"])}
    ia = np.array([row_of[x] for x in out_id[a]])
    ib = np.array([row_of[x] for x in out_id[b]])
    in_row = sl["in_row"].to_numpy()
    batch = np.broadcast_to(P, (len(a),) + P.shape).copy()
    batch[np.arange(len(a)), ia] = Q[in_row[a]]
    batch[np.arange(len(a)), ib] = Q[in_row[b]]
    gain = _xi_from_prefix(_squad_prefix(batch, pos)) - xi_points(squad, cols)
    h = hit_cost(2, free_transfers)
    res = pd.DataFrame({
        "moves": [f"{sl.at[x, 'out_name']} \u2192 {sl.at[x, 'in_name']} + {sl.at[y, 'out_name']} \u2192 {sl.at[y, 'in_name']}"
                  for x, y in zip(a, b)],
        "a": a, "b": b, "cost": (cost[a] + cost[b]).round(1),
        "gain_next": gain[:, 0].round(2), "gain_horizon": gain.sum(axis=1).round(2), "hit": h,
    })
    res["net_next"] = (res["gain_next"] - h).round(2)
    res["net_horizon"] = (res["gain_horizon"] - h).round(2)
    best_next = res.sort_values(["net_next", "net_horizon"], ascending=False, kind="stable").head(top_n)
    best_5 = res.sort_values(["net_horizon", "net_next"], ascending=False, kind="stable").head(top_n)
    out = pd.concat([best_next, best_5]).drop_duplicates(["a", "b"]).copy()
    out["transfers"] = [[sl.loc[x].to_dict(), sl.loc[y].to_dict()] for x, y in zip(out["a"], out["b"])]
    return out.drop(columns=["a", "b"]).sort_values(["net_next", "net_horizon"], ascending=False,
                                                     kind="stable").reset_index(drop=True)


def hit_options(singles: pd.DataFrame, pairs: pd.DataFrame, free_transfers: int, top_n: int = 5) -> dict:
    """Options that need a hit and beat the best option that needs none, next GW or over the horizon.
    With 0 FTs the free option is to do nothing; with 1 FT it is the best single move; with
    2+ FTs two moves are free, so nothing here needs a hit."""
    ft = int(free_transfers)
    rows = []
    if ft <= 0 and singles is not None and not singles.empty:
        ok = singles[singles["fits_alone"]] if "fits_alone" in singles.columns else singles
        for r in ok.head(200).itertuples(index=False):
            rows.append({"moves": f"{r.out_name} \u2192 {r.in_name}", "n_moves": 1, "cost": r.cost,
                         "gain_next": r.gain_next, "gain_horizon": r.gain_horizon, "hit": hit_cost(1, ft)})
    if ft <= 1 and pairs is not None and not pairs.empty:
        for r in pairs.itertuples(index=False):
            rows.append({"moves": r.moves, "n_moves": 2, "cost": r.cost, "gain_next": r.gain_next,
                         "gain_horizon": r.gain_horizon, "hit": int(r.hit)})
    free_next = free_ahead = 0.0
    free_next_move = free_ahead_move = None     # the move each free figure belongs to (they can differ)
    if ft == 1:
        nxt, ahead = best_singles(singles)
        free_next = float(nxt["gain_next"]) if nxt else 0.0
        free_ahead = float(ahead["gain_horizon"]) if ahead else 0.0
        free_next_move = f"{nxt['out_name']} \u2192 {nxt['in_name']}" if nxt else None
        free_ahead_move = f"{ahead['out_name']} \u2192 {ahead['in_name']}" if ahead else None
    free = {"free_next": free_next, "free_horizon": free_ahead,
            "free_next_move": free_next_move, "free_horizon_move": free_ahead_move}
    df = pd.DataFrame(rows)
    if df.empty:
        return {"options": df, **free}
    df["net_next"] = (df["gain_next"] - df["hit"]).round(2)
    df["net_horizon"] = (df["gain_horizon"] - df["hit"]).round(2)
    df = df[(df["net_next"] > free_next + 1e-9) | (df["net_horizon"] > free_ahead + 1e-9)]
    df = df.sort_values(["net_next", "net_horizon"], ascending=False, kind="stable").head(top_n)
    return {"options": df.reset_index(drop=True), **free}


def apply_moves(squad: pd.DataFrame, pool: pd.DataFrame, moves: list[dict]) -> pd.DataFrame:
    """The squad after the moves (dicts with out_id and in_id); a player bought sells at his price."""
    for move in moves:
        row = pool[pool["player_id"] == move["in_id"]].copy()
        row["sell_price"] = row["price"]
        keep = [c for c in squad.columns if c in row.columns]
        squad = pd.concat([squad[squad["player_id"] != move["out_id"]][keep], row[keep]], ignore_index=True)
    return squad


CHIP_WEEKS = ("Free Hit", "Wildcard")   # weeks whose transfers aren't paid with free transfers


def kept_text(free_transfers: int) -> str:
    """What a Free Hit or Wildcard week leaves of your free transfers, in words."""
    ft = int(free_transfers)
    return f"your {ft} free transfer{'s' if ft != 1 else ''} carr{'y' if ft != 1 else 'ies'} over" if ft > 0 \
        else "no free transfers are used"


def recommendation(best_next_gain: float, free_transfers: int, dgw_next_week_gw: int | None = None,
                   squad_has_blank: bool = False, chip_this_week: str | None = None) -> tuple[str, list[str]]:
    """USE NOW / BORDERLINE / ROLL / NO FREE TRANSFERS from the best next-GW XI gain (>= 2.0 use,
    < 0.5 roll), or FREE HIT WEEK / WILDCARD WEEK when the chip plan plays one next GW.
    Order: chip week, no FTs, FTs at the cap, a blank in the squad, a strong gain; only then does a
    double the week after next mean rolling."""
    ft = int(free_transfers)
    g = float(best_next_gain or 0.0)
    if chip_this_week in CHIP_WEEKS:
        keep = kept_text(ft)
        how = ("make this week's changes in the Free Hit squad (it reverts after the GW)"
               if chip_this_week == "Free Hit" else "rebuild the squad with the Wildcard")
        return f"{chip_this_week.upper()} WEEK", [f"{chip_this_week} planned next GW: {how}; {keep}."]
    if ft <= 0:
        return "NO FREE TRANSFERS", ["No free transfers left: any move costs a \u22124 hit (see Moves worth a hit "
                                     "on Transfers)."]
    if ft >= MAX_FREE_TRANSFERS and g > 0:
        return "USE NOW", [f"You have {ft} free transfers (the maximum) - rolling would waste one."]
    if squad_has_blank:
        return "USE NOW", ["Squad player with a blank next GW - use your transfer."]
    if g >= 2.0:
        return "USE NOW", [f"Strong gain: your best XI scores {g:+.2f} pts more next GW - use your free transfer."]
    if dgw_next_week_gw:
        return "ROLL", [f"DGW coming in GW{dgw_next_week_gw} - roll to have "
                        f"{min(ft + 1, MAX_FREE_TRANSFERS)} free transfers."]
    if g < 0.5:
        return "ROLL", [f"Best move adds only {g:+.2f} pts to your best XI next GW - roll."]
    return "BORDERLINE", [f"Best move adds {g:+.2f} pts to your best XI next GW - your call."]
