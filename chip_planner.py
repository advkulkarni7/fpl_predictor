"""
Chip planner: schedule the remaining chips of the current half across the
gameweeks left before they expire, one chip per gameweek.

Each gameweek's projection is v2's own weekly number (proj_gw{n}: fixture by fixture, returning
players' chance of playing, doubles summed, blanks 0, scaled per week ahead). Where those columns are
missing (older data files, or a week past the 8 projected) the old fallback scales next-GW xPts by
that week's fixture difficulty (gw{n}_difficulty), 0 for a blank and x2 for a double.

Chip value in a gameweek (points gained over not playing the chip):
  Bench Boost    -> projected points of the 4 bench players
  Triple Captain -> projected points of the best captain in the XI
  Free Hit       -> best one-week XI from all players within the squad budget less the bench
                    reserve (max 3 per club) minus the squad's own best XI, captains (top
                    scorers) included on both sides; Use Chips lists it with the best bench
                    the rest of the money buys

The plan picks one chip per gameweek to maximise total gain over the projected weeks (8 with v2's
columns). Chips whose window ends inside those weeks must be played (an unplayed chip is lost).
A chip whose window runs past them may be held, and holding is worth HOLD_VALUE: what the chip
typically gains when played at a good week in the unseen rest of the half. So a chip is played only
in a week that beats that, e.g. a double, not in the first ordinary week of the second half.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import pandas as pd

import transfer_maths as tm

PLANNABLE_CHIPS = ("Free Hit", "Bench Boost", "Triple Captain")

_POS_LIMITS = {  # position -> (min, max) in a starting XI
    "Goalkeeper": (1, 1),
    "Defender": (3, 5),
    "Midfielder": (2, 5),
    "Forward": (1, 3),
}
_SQUAD_QUOTA = {"Goalkeeper": 2, "Defender": 5, "Midfielder": 5, "Forward": 3}   # FPL's 15
_MIN_PRICE = 4.0          # cheapest player price, for budget feasibility
FH_BENCH_RESERVE = 17.0   # money the Free Hit XI leaves for the bench (GK + 3); the bench then gets all
                          # the money left. Picking all 15 in one solve instead scored -0.34 pts/GW (95%
                          # interval -2.49 to +1.81) over 47 replay weeks (analysis/exp_fh_squad.py)
FH_XI_MIN_PTS = 0.5       # the XI picks from players projected over this (the bench from everyone)
FH_RESERVE_STEP = 0.5     # when no legal bench fits the money the XI leaves, the XI leaves £0.5M more
FH_RESERVE_TRIES = 10     # ... up to £5M more (the cheapest legal bench costs £16-18M); 2025/26 GW5 of the
                          # replay needed one step: £17.0M left no bench within 3 per club
# Picking the top projected XI from ~700 players could favour over-projected ones, so the gain was
# halved. Checked on past gameweeks (analysis/exp_fh_shrink.py): actual / predicted Free Hit gain
# 1.03 (95% interval 0.71 to 1.32) over 186 XI-GWs, so no shrink is applied now.
_FH_SHRINK = 1.0

# What holding a chip is worth, by the number of weeks left in its half after the projected ones
# (index n = 0..19; beyond 19 the last value). Optimal stopping on 2025/26's second-half chip gains
# (analysis/exp_chip_hold.py: 110 replay XI-GWs, GW20-38): V_0 = 0, V_n = E[max(gain, V_{n-1})].
# Median week: Bench Boost 9.1, Triple Captain 6.1, Free Hit 5.4 points.
HOLD_VALUE = {
    "Bench Boost": [0.0, 8.45, 9.82, 10.53, 10.98, 11.31, 11.56, 11.77, 11.94, 12.08, 12.21, 12.32,
                    12.42, 12.5, 12.59, 12.66, 12.73, 12.8, 12.86, 12.92],
    "Triple Captain": [0.0, 7.19, 8.18, 9.02, 9.72, 10.32, 10.86, 11.34, 11.77, 12.15, 12.49, 12.79,
                       13.06, 13.3, 13.52, 13.73, 13.93, 14.12, 14.29, 14.46],
    "Free Hit": [0.0, 7.02, 8.7, 9.94, 10.94, 11.77, 12.48, 13.09, 13.62, 14.08, 14.49, 14.86, 15.19,
                 15.48, 15.75, 15.99, 16.21, 16.41, 16.6, 16.77],
}


# Keeping the Wildcard while weeks are left to play it: the season replay's Wildcard threshold (play
# it when it gains 8+ points), set in advance. No hold study exists for the Wildcard (its gain lasts
# beyond one week), so it is flat rather than by weeks left.
WILDCARD_HOLD_VALUE = 8.0


def hold_value(chip: str, weeks_left: int) -> float:
    """What holding the chip is worth with weeks_left unseen weeks left in its half."""
    if chip == "Wildcard":
        return WILDCARD_HOLD_VALUE if int(weeks_left) > 0 else 0.0
    vals = HOLD_VALUE.get(chip, [0.0])
    return float(vals[max(0, min(int(weeks_left), len(vals) - 1))])


def _num(v, default: float = 0.0) -> float:
    try:
        f = float(v)
        return default if math.isnan(f) else f
    except (TypeError, ValueError):
        return default


def _difficulty_mult(d: float) -> float:
    # Gentle slope: next-GW xPts already prices in its own fixture, and the
    # ratio between two GWs amplifies any slope (max ratio here 1.25/0.75).
    return min(1.25, max(0.75, 1.0 + 0.08 * (3.0 - d)))


def _fixture_factor(row, gw: int) -> float:
    """Number of fixtures x difficulty multiplier for one player in one GW."""
    opp = str(row.get(f"gw{gw}_opponent", "") or "")
    if not opp or opp == "BLANK" or opp.lower() == "nan":
        return 0.0
    n_fix = 2 if "&" in opp else 1
    return n_fix * _difficulty_mult(_num(row.get(f"gw{gw}_difficulty"), 3.0))


def project_gw_points(df: pd.DataFrame, gw: int, next_gw: int) -> pd.Series:
    """Projected points for every row of df in gameweek gw: proj_gw{gw} when the data has it (empty
    values fall back), else next-GW xPts scaled by fixture difficulty."""
    col = f"proj_gw{gw}"
    if col in df.columns:
        v = pd.to_numeric(df[col], errors="coerce")
        if len(v) and v.notna().all():      # no gaps: the row-by-row fallback isn't needed
            return v.clip(lower=0.0)
        if v.notna().any():
            return v.where(v.notna(), _difficulty_projection(df, gw, next_gw)).clip(lower=0.0)
    return _difficulty_projection(df, gw, next_gw)


def _difficulty_projection(df: pd.DataFrame, gw: int, next_gw: int) -> pd.Series:
    """Fallback: next-GW xPts x (this week's fixtures and difficulty / next week's)."""
    def _one(row) -> float:
        base = _num(row.get("expected_pts"), _num(row.get("predicted_pts")))
        if base <= 0:
            return 0.0
        if gw == next_gw:
            return base
        ref = _fixture_factor(row, next_gw)
        if ref <= 0:  # blank next GW: no reference fixture, assume an average one
            ref = 1.0
        return base * _fixture_factor(row, gw) / ref
    if df.empty:
        return pd.Series(dtype=float, index=df.index)
    return df.apply(_one, axis=1)



def gw_view(df: pd.DataFrame, gw: int, next_gw: int) -> pd.DataFrame:
    """df as it stands for GW gw, so transfer_maths' next-GW rules (best XI, captain, vice-captain,
    bench order) apply to that GW: _p its projected points (project_gw_points), and for a later GW
    tm.shift_to_next_gw's view (that GW's start chance, Cap EV from its points) with that GW's
    blanks (gw{n}_opponent) in is_blank_next_gw."""
    out = df.assign(_p=project_gw_points(df, gw, next_gw))
    if int(gw) == int(next_gw):
        return out
    out, shifted = tm.shift_to_next_gw(out, int(gw))
    if not shifted:          # no proj_gw column for that GW: next GW's Cap EV would be the wrong week
        out = out.drop(columns=["captain_ev"], errors="ignore")
    col = f"gw{int(gw)}_opponent"
    if col in out.columns:
        opp = out[col].astype(str).str.strip()
        out["is_blank_next_gw"] = opp.isin(["", "BLANK", "nan", "None"])
    else:
        out = out.drop(columns=["is_blank_next_gw"], errors="ignore")
    return out


def free_hit_xi(df: pd.DataFrame, pts_col: str, budget: float | None = None,
                club_cap: int | None = 3) -> pd.DataFrame:
    """The Free Hit XI: exact best XI by points (captain not included) from the whole player pool
    under formation, budget and club limits (PuLP). Your own squad's XI is transfer_maths.lineup;
    this solver exists only because the Free Hit picks from ~700 players under a budget. Empty if
    PuLP is missing or no XI fits."""
    try:
        import pulp
    except ImportError:
        return df.head(0)
    d = df.reset_index(drop=True)
    pts = pd.to_numeric(d[pts_col], errors="coerce").fillna(0.0).values
    price = pd.to_numeric(d.get("price", _MIN_PRICE), errors="coerce").fillna(_MIN_PRICE).values
    prob = pulp.LpProblem("free_hit_xi", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x{i}", cat="Binary") for i in range(len(d))]
    prob += pulp.lpSum(float(pts[i]) * x[i] for i in range(len(d)))
    prob += pulp.lpSum(x) == 11
    for pos, (lo, hi) in _POS_LIMITS.items():
        idx = [i for i in range(len(d)) if d.at[i, "position"] == pos]
        prob += pulp.lpSum(x[i] for i in idx) >= lo
        prob += pulp.lpSum(x[i] for i in idx) <= hi
    if budget is not None:
        prob += pulp.lpSum(float(price[i]) * x[i] for i in range(len(d))) <= float(budget)
    if club_cap is not None:
        for club, g in d.groupby("team_name").groups.items():
            prob += pulp.lpSum(x[i] for i in g) <= club_cap
    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    if pulp.LpStatus[prob.status] != "Optimal":
        return df.head(0)
    chosen = [i for i in range(len(d)) if (x[i].value() or 0) > 0.5]
    return df.iloc[chosen].sort_values(pts_col, ascending=False)


def free_hit_bench(pool: pd.DataFrame, xi: pd.DataFrame, money: float, pts_col: str = "_p") -> pd.DataFrame:
    """The Free Hit bench: the 4 players (to make 2/5/5/3, at most 3 per club with the XI) with the
    most projected points that money buys, from every player not in the XI (those projected under
    FH_XI_MIN_PTS too). Empty if PuLP is missing or no bench fits."""
    try:
        import pulp
    except ImportError:
        return pool.head(0)
    need = {p: q - int((xi["position"] == p).sum()) for p, q in _SQUAD_QUOTA.items()}
    d = pool[~pool["player_id"].isin(xi["player_id"]) & pd.to_numeric(pool["price"], errors="coerce").notna()]
    d = d.reset_index(drop=True)
    pts = pd.to_numeric(d[pts_col], errors="coerce").fillna(0.0)
    used = xi["team_name"].value_counts().to_dict()
    pos, price = d["position"].tolist(), [float(v) for v in d["price"]]
    m = pulp.LpProblem("free_hit_bench", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x{i}", cat="Binary") for i in range(len(d))]
    m += pulp.lpSum(float(pts[i]) * x[i] for i in range(len(d)))
    for p, q in need.items():
        m += pulp.lpSum(x[i] for i in range(len(d)) if pos[i] == p) == q
    for club, g in sorted(d.groupby("team_name").groups.items()):
        m += pulp.lpSum(x[i] for i in g) <= tm.MAX_PER_CLUB - used.get(club, 0)
    m += pulp.lpSum(price[i] * x[i] for i in range(len(d))) <= float(money) + 1e-6
    m.solve(pulp.PULP_CBC_CMD(msg=0))
    if pulp.LpStatus[m.status] != "Optimal":
        return pool.head(0)
    return d[[(v.value() or 0) > 0.5 for v in x]]


@dataclass
class FreeHitPick:
    """A Free Hit squad for one GW: its XI, the bench the money left buys, and Home's captain,
    vice-captain and bench order (tm.set_xi)."""
    gw: int
    squad: pd.DataFrame          # all 15, with that GW's points in _p
    xi: pd.DataFrame             # the starting XI (free_hit_xi), in position order
    bench: pd.DataFrame          # in autosub order, goalkeeper last
    captain: pd.Series | None
    vice: pd.Series | None
    points: float                # the Free Hit figure's basis: the best XI within the budget less
                                 # FH_BENCH_RESERVE with its top scorer counted twice (main's)
    extra_reserve: float         # £M more the listed XI leaves when no bench fits what the best XI
                                 # leaves (then the list's XI isn't the one points is for); 0 normally
    cost: float                  # what the 15 cost at today's prices
    budget: float


def free_hit_budget(my_team: pd.DataFrame, bank: float) -> float:
    """Money for a Free Hit squad: what the squad sells for (selling prices when known) + bank."""
    price_col = "sell_price" if "sell_price" in my_team.columns else "price"
    return float(pd.to_numeric(my_team[price_col], errors="coerce").fillna(0).sum()) + float(bank)


def free_hit_pick(all_players: pd.DataFrame, gw: int, next_gw: int, budget: float) -> FreeHitPick:
    """The Free Hit squad for one GW: the best XI by projected points (free_hit_xi: players over
    FH_XI_MIN_PTS, within the budget less FH_BENCH_RESERVE, more if no bench fits what's left), the
    best bench the money left buys (free_hit_bench), and Home's captain, vice-captain and bench order
    for that XI. points is the Free Hit figure's basis, as main has it: the best XI, top scorer twice."""
    pool = gw_view(all_players.drop_duplicates("player_id").reset_index(drop=True), gw, next_gw)
    stars = pool[pool["_p"] > FH_XI_MIN_PTS]
    best = free_hit_xi(stars, "_p", budget=float(budget) - FH_BENCH_RESERVE, club_cap=tm.MAX_PER_CLUB)
    points = float(best["_p"].sum()) + (float(best["_p"].max()) if not best.empty else 0.0)
    xi, bench, extra = best, pool.head(0), 0.0
    for step in range(FH_RESERVE_TRIES + 1):
        if step:
            extra = step * FH_RESERVE_STEP
            xi = free_hit_xi(stars, "_p", budget=float(budget) - FH_BENCH_RESERVE - extra, club_cap=tm.MAX_PER_CLUB)
        if len(xi) < 11:
            break
        bench = free_hit_bench(pool, xi, float(budget) - float(xi["price"].sum()))
        if len(bench) == 4:
            break
    if len(xi) < 11 or len(bench) < 4:
        xi, bench = pool.head(0), pool.head(0)          # no legal 15 fits the money
    xi = xi.assign(_o=xi["position"].map(lambda p: tm.POS.index(p) if p in tm.POS else 9))
    xi = xi.sort_values(["_o", "_p"], ascending=[True, False], kind="stable").drop(columns="_o")
    r = tm.set_xi(xi, bench, "_p")
    squad = pd.concat([xi, bench], ignore_index=True)
    return FreeHitPick(gw=int(gw), squad=squad, xi=r["starting_xi"], bench=r["bench"], captain=r["captain"],
                       vice=r["vice_captain"], points=points, extra_reserve=round(extra, 1),   # unrounded, as main: the chip weeks compare it
                       cost=round(float(pd.to_numeric(squad["price"], errors="coerce").sum()), 1),
                       budget=round(float(budget), 1))


def free_hit_gain(my_team: pd.DataFrame, all_players: pd.DataFrame, gw: int, next_gw: int, budget: float) -> float:
    """What a Free Hit adds in one GW: the best XI the money buys minus the squad's own best XI
    (captain twice on both sides), never below 0."""
    best = free_hit_pick(all_players, gw, next_gw, budget).points
    return gw_chip_values(my_team, gw, next_gw, best)["Free Hit"]["gain"]


FH_PRICE_MARGIN = 0.3     # £M: with less than this left, an overnight price rise (FPL moves a price
                          # £0.1M at a time, overnight) could push the Free Hit squad over budget


def _num_or_none(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def free_hit_rows(pick: FreeHitPick, own_ids: set, club_short: dict | None = None,
                  fpl_flags: dict | None = None, owned: dict | None = None) -> list[dict]:
    """The Free Hit squad as you'd enter it in FPL: the XI (GK, DEF, MID, FWD), then the bench
    (goalkeeper, then the outfield in autosub order). Each row: player_id, name, club (FPL's short
    name when club_short maps team_id), pos (GK/DEF/MID/FWD), price, pts (projected that GW), start
    (that GW's start chance, None if unknown), rotation (start under tm.VALUE_MIN_START, the app's
    likely-starter line), flag (FPL's chance of playing from fpl_flags, live; None when not flagged),
    owned (FPL's selected-by %, from owned, else the data's), role ("C", "V" or ""), keep (in own_ids),
    slot ("XI", "Bench GK", "Sub 1".."Sub 3")."""
    cap = pick.captain["player_id"] if pick.captain is not None else None
    vice = pick.vice["player_id"] if pick.vice is not None else None
    bench = pick.bench
    bench_order = ([r for _, r in bench[bench["position"] == "Goalkeeper"].iterrows()]
                   + [r for _, r in bench[bench["position"] != "Goalkeeper"].iterrows()])
    rows = []
    for slot, r in [("XI", r) for _, r in pick.xi.iterrows()] + [
            ("Bench GK" if r["position"] == "Goalkeeper" else f"Sub {k}", r)
            for k, r in enumerate(bench_order)]:
        pid = int(r["player_id"])
        start = _num_or_none(r.get(f"start_gw{pick.gw}"))
        flag = _num_or_none((fpl_flags or {}).get(pid))
        own_pct = _num_or_none((owned or {}).get(pid, r.get("selected_pct")))
        rows.append({
            "player_id": pid, "name": str(r.get("player_name", pid)),
            "club": str((club_short or {}).get(r.get("team_id"), r.get("team_name", ""))),
            "pos": tm.POS_SHORT.get(r["position"], ""), "price": round(float(r["price"]), 1),
            "pts": round(float(r["_p"]), 2), "start": start,
            "rotation": start is not None and start < tm.VALUE_MIN_START,
            "flag": flag if flag is not None and flag < 100 else None, "owned": own_pct,
            "role": "C" if pid == cap else "V" if pid == vice else "", "keep": pid in own_ids, "slot": slot,
        })
    return rows


def free_hit_summary(pick: FreeHitPick, fh: dict, own_ids: set) -> dict:
    """The figures above the Free Hit list, from that GW's Free Hit figure (fh: gw_chip_values'
    "Free Hit": best, own, gain), so they are the figure Home and My Squad show: total (the Free Hit
    XI) and own_total (your best XI), each with its top scorer counted twice, the gain, cost, budget
    and money left, changes from your squad, and tight (money left under FH_PRICE_MARGIN). With a
    gain, own_total is shown as total less the gain, so the line adds up as shown (each rounded on its
    own could differ by 0.1, e.g. 58.2 vs 51.0 for a +7.1 gain)."""
    left = round(pick.budget - pick.cost, 1)
    keeps = int(pick.squad["player_id"].isin(own_ids).sum())
    total, gain = round(float(fh["best"]), 1), float(fh["gain"])
    return {"total": total, "own_total": xi_shown(fh),
            "gain": gain, "cost": pick.cost, "budget": pick.budget,
            "left": left, "changes": len(pick.squad) - keeps, "tight": left < FH_PRICE_MARGIN}


def xi_shown(fh: dict) -> float:
    """Use Chips' "your XI" figure from a GW's Free Hit figure (gw_chip_values' "Free Hit": best, own, gain): with a
    gain, the Free Hit XI less the gain, so its line adds up as shown; else the XI's own total (captain twice)."""
    total, gain = round(float(fh["best"]), 1), float(fh["gain"])
    return round(total - gain, 1) if gain > 0 else round(float(fh["own"]), 1)


def xi_projection(squad: pd.DataFrame, gw: int, next_gw: int, fh_best: float | None = None) -> float:
    """A squad's best XI's projected points in GW gw, captain twice, as Use Chips writes "your XI" (xi_shown, from
    gw_chip_values): fh_best, the Free Hit XI's points that GW when there's one, makes it the very figure that page
    shows beside it (the header's projection)."""
    return xi_shown(gw_chip_values(squad, gw, next_gw, fh_best if fh_best is not None else 0.0)["Free Hit"])


def chip_week_rows(chip_plan: dict | None, chips: tuple[str, ...] = ("Free Hit", "Bench Boost")) -> list[dict]:
    """One row per GW of the chip plan's horizon, up to the chips' expiry: {"gw", chip: its gain, "planned":
    the chips planned that GW}: the same figures and basis as My Squad's chip plan and Home."""
    if not chip_plan:
        return []
    values = chip_plan.get("values") or {}
    planned = {r["chip"]: r.get("gw") for r in chip_plan.get("plan", [])}
    last = int(chip_plan.get("expires_gw") or 38)
    return [{"gw": g, **{c: float(values.get(c, {}).get(g, {}).get("gain", 0.0)) for c in chips},
             "planned": [c for c in chips if planned.get(c) == g]}
            for g in chip_plan.get("horizon", []) if g <= last]


FH_BACKTEST_PTS_PER_GW = 64.21   # the Free Hit squad's actual points a GW over 47 replay weeks with £100.0M
                                 # (analysis/exp_fh_squad.py, 20 Dec 2026): the baseline beside your Free Hits


def prices_at(history: pd.DataFrame | None, when) -> dict[int, float]:
    """Every player's price (£m) at time when (UTC), from data/price_changes.csv's history (run is
    YYMMDDHHMM UTC, cost in tenths, blank when unchanged): his last cost logged at or before it; {}
    with no history before then."""
    if history is None or history.empty:
        return {}
    t = pd.Timestamp(when)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    h = history[pd.to_numeric(history["run"], errors="coerce") <= int(t.strftime("%y%m%d%H%M"))]
    h = h.dropna(subset=["cost"])
    if h.empty:
        return {}
    last = h.sort_values("run", kind="stable").groupby("player_id")["cost"].last()
    return {int(pid): round(float(c) / 10.0, 1) for pid, c in last.items()}


def free_hit_review(snapshot: pd.DataFrame, prices: dict, budget: float, gw: int, own_ids: set,
                    live: dict) -> dict | None:
    """A finished Free Hit GW looked back on, from the projections saved before its deadline (snapshot)
    with the prices then and your money (budget): the squad the app would have suggested
    (free_hit_pick) and your own squad's XI (own_ids: the squad the Free Hit stood in for), each set
    up as Home sets it and scored with that GW's actual points (live, tm.actual_points), and the Free
    Hit figure the app gave (gw_chip_values: projected XIs and gain). {"gw", "suggested",
    "suggested_projected", "own", "own_projected", "predicted_gain"}; None without prices."""
    pool = snapshot.assign(price=snapshot["player_id"].map(prices)).dropna(subset=["price"])
    if pool.empty:
        return None
    if {"pts_low", "pts_high"} <= set(pool.columns):          # the Cap EV the app ranked captains by
        pool = pool.assign(captain_ev=tm.captain_ev(pool["expected_pts"], pool["pts_low"], pool["pts_high"]))
    pick = free_hit_pick(pool, gw, gw, budget)
    own_squad = pool[pool["player_id"].isin(own_ids)]
    own = tm.pick_xi(gw_view(own_squad, gw, gw), "_p")
    if pick.squad.empty or own["starting_xi"].empty:
        return None
    fh = gw_chip_values(own_squad, gw, gw, pick.points)["Free Hit"]
    pid = lambda r: None if r is None else r["player_id"]
    sugg = tm.actual_points(pick.xi, pick.bench, pid(pick.captain), pid(pick.vice), live)
    mine = tm.actual_points(own["starting_xi"], own["bench"], pid(own["captain"]), pid(own["vice_captain"]), live)
    return {"gw": int(gw), "suggested": sugg["points"], "suggested_projected": round(fh["best"], 1),
            "own": mine["points"], "own_projected": round(fh["own"], 1), "predicted_gain": fh["gain"]}


def gw_chip_values(squad: pd.DataFrame, gw: int, next_gw: int, fh_best: float,
                   captain: int | None = None) -> dict:
    """{chip: {"gain", "detail"}} in one GW for this squad: Bench Boost its bench, Triple Captain its
    captain (the given player, else the best XI's top scorer), Free Hit fh_best (the best XI the
    money buys, captain twice: FreeHitPick.points) less its own best XI ("own", captain twice)."""
    sq = squad.copy()
    sq["_p"] = project_gw_points(sq, gw, next_gw)
    xi, own = tm.lineup(sq, "_p")
    bench = sq[~sq["player_id"].isin(xi["player_id"])]
    chosen = sq[sq["player_id"] == captain]
    cap = chosen.iloc[0] if not chosen.empty else xi[xi["captain"]].iloc[0] if not xi.empty else None
    cap_detail = ""
    if cap is not None:
        opp = str(cap.get(f"gw{gw}_opponent", "") or "")
        cap_detail = f"{cap['player_name']}" + (" (double)" if "&" in opp else f" vs {opp}" if opp else "")
    n_blank = int((xi["_p"] <= 0).sum())
    return {
        "Bench Boost": {
            "gain": round(float(bench["_p"].sum()), 1),
            "detail": ", ".join(str(n) for n in bench.sort_values("_p", ascending=False)["player_name"].head(4)),
        },
        "Triple Captain": {"gain": round(float(cap["_p"]) if cap is not None else 0.0, 1), "detail": cap_detail},
        "Free Hit": {
            "gain": round(max(0.0, float(fh_best) - own) * _FH_SHRINK, 1),
            "detail": f"{n_blank} of your XI blank" if n_blank else "vs your best XI",
            "best": float(fh_best),
            "own": float(own),          # the squad's own best XI, captain twice (Use Chips shows it)
        },
    }


def chip_values_by_gw(my_team: pd.DataFrame, all_players: pd.DataFrame,
                      gws: list, next_gw: int, bank: float) -> tuple[dict, dict[int, FreeHitPick]]:
    """({chip: {gw: {"gain": float, "detail": str}}} for the plannable chips with today's squad (the
    Free Hit's also keep "best", the Free Hit squad's points, for planner.chip_plan_after), {gw: the
    Free Hit squad}: one pick a GW, which the planner and Use Chips reuse)."""
    values: dict = {c: {} for c in PLANNABLE_CHIPS}
    picks: dict[int, FreeHitPick] = {}
    fh_budget = free_hit_budget(my_team, bank)
    for gw in gws:
        picks[gw] = free_hit_pick(all_players, gw, next_gw, fh_budget)
        week = gw_chip_values(my_team, gw, next_gw, picks[gw].points)
        for c in PLANNABLE_CHIPS:
            values[c][gw] = week[c]
    return values, picks


def plan_chips(my_team: pd.DataFrame, all_players: pd.DataFrame, chip_info: dict,
               current_gw: int, bank: float) -> dict | None:
    """
    Schedule the available Free Hit / Bench Boost / Triple Captain chips.

    Returns None when no plannable chip is available, else a dict with:
      horizon      list of GWs considered
      expires_gw   last GW the chips can be played (window end)
      plan         [{"chip", "gw", "gain", "detail"}] sorted by gw (gw None = not played)
      values       {chip: {gw: {"gain", "detail"}}}
      free_hit     {gw: FreeHitPick}: the Free Hit squad each GW (empty without the chip)
      this_gw      {"chip", "gain", "detail"} planned for the next deadline, or None
      next_gw      the next deadline's GW
      must_use     True when the chips expire inside the horizon
    A plan row with gw None is held: hold_value is what it typically gains later in the half.
    """
    available = list(chip_info.get("available_chips", []) or [])
    expiry = dict(chip_info.get("chip_expiry", {}) or {})
    chips = [c for c in PLANNABLE_CHIPS if c in available]
    if not chips or my_team is None or my_team.empty:
        return None

    next_gw = int(chip_info.get("chip_target_gw") or (int(current_gw) + 1))
    # Weeks with a projection: v2's proj_gw{n} (8 weeks), else the fixture-difficulty columns.
    projected = sorted(int(c[7:]) for c in my_team.columns if c.startswith("proj_gw") and c[7:].isdigit()
                       and pd.to_numeric(my_team[c], errors="coerce").notna().any())
    if not projected:
        projected = sorted(
            int(c[2:].split("_")[0]) for c in my_team.columns
            if c.startswith("gw") and c.endswith("_difficulty") and c[2:].split("_")[0].isdigit()
        )
    last_projected = max([g for g in projected if g >= next_gw], default=next_gw)
    expires_gw = max(int(expiry.get(c, 38)) for c in chips)
    horizon = list(range(next_gw, min(expires_gw, last_projected) + 1))
    must_use = expires_gw <= last_projected

    values, picks = chip_values_by_gw(my_team, all_players, horizon, next_gw, bank)
    # FPL: no Free Hit the GW after one (the first half's in GW19 and the second half's in GW20)
    fh_after = {int(g) + 1 for g in (chip_info.get("chips_used") or {}).get("freehit", [])}

    # One chip per GW: try every assignment of chips to distinct GWs (or None).
    slots = horizon + [None] * len(chips)
    best_total, best_assign = -1.0, None
    for assign in set(itertools.permutations(slots, len(chips))):
        total, ok = 0.0, True
        for chip, gw in zip(chips, assign):
            chip_end = int(expiry.get(chip, 38))
            if gw is None:
                # A chip that expires inside the projected weeks must be played (if they have room);
                # one that outlives them is worth what it typically gains later in the half.
                if chip_end <= last_projected:
                    if len(horizon) >= len(chips):
                        ok = False
                        break
                    continue
                total += hold_value(chip, chip_end - last_projected)
                continue
            if gw > chip_end or (chip == "Free Hit" and gw in fh_after):
                ok = False
                break
            total += values[chip][gw]["gain"]
        if ok and total > best_total:
            best_total, best_assign = total, assign
    if best_assign is None:
        best_assign = tuple([None] * len(chips))

    plan = []
    for chip, gw in zip(chips, best_assign):
        v = values[chip].get(gw, {}) if gw is not None else {}
        chip_end = int(expiry.get(chip, 38))
        plan.append({
            "chip": chip, "gw": gw,
            "gain": float(v.get("gain", 0.0)),
            "detail": str(v.get("detail", "")),
            "expires_gw": chip_end,
            # held: what it typically gains later in the half (0 when it simply doesn't fit)
            "hold_value": hold_value(chip, chip_end - last_projected) if gw is None and chip_end > last_projected else 0.0,
        })
    plan.sort(key=lambda r: (r["gw"] is None, r["gw"] or 0))
    this_gw = next((r for r in plan if r["gw"] == next_gw), None)

    return {
        "horizon": horizon,
        "expires_gw": expires_gw,
        "plan": plan,
        "values": values,
        "free_hit": picks if "Free Hit" in chips else {},
        "this_gw": this_gw,
        "next_gw": next_gw,
        "must_use": must_use,
    }
