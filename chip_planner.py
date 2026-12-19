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
  Free Hit       -> best one-week XI from all players within the squad budget
                    (max 3 per club) minus the squad's own best XI, captains
                    included on both sides

The plan picks one chip per gameweek to maximise total gain over the projected weeks (8 with v2's
columns). Chips whose window ends inside those weeks must be played (an unplayed chip is lost).
A chip whose window runs past them may be held, and holding is worth HOLD_VALUE: what the chip
typically gains when played at a good week in the unseen rest of the half. So a chip is played only
in a week that beats that, e.g. a double, not in the first ordinary week of the second half.
"""

from __future__ import annotations

import itertools
import math

import pandas as pd

import transfer_maths as tm

PLANNABLE_CHIPS = ("Free Hit", "Bench Boost", "Triple Captain")

_POS_LIMITS = {  # position -> (min, max) in a starting XI
    "Goalkeeper": (1, 1),
    "Defender": (3, 5),
    "Midfielder": (2, 5),
    "Forward": (1, 3),
}
_MIN_PRICE = 4.0          # cheapest player price, for budget feasibility
_FH_BENCH_RESERVE = 17.0  # money kept back for a cheap Free Hit bench (GK + 3)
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
    fallback = _difficulty_projection(df, gw, next_gw)
    col = f"proj_gw{gw}"
    if col in df.columns:
        v = pd.to_numeric(df[col], errors="coerce")
        if v.notna().any():
            return v.where(v.notna(), fallback).clip(lower=0.0)
    return fallback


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



def free_hit_budget(my_team: pd.DataFrame, bank: float) -> float:
    """Money for a Free Hit XI: what the squad sells for (selling prices when known) + bank, less the
    reserve for a cheap bench."""
    price_col = "sell_price" if "sell_price" in my_team.columns else "price"
    return float(pd.to_numeric(my_team[price_col], errors="coerce").fillna(0).sum()) + float(bank) - _FH_BENCH_RESERVE


def free_hit_pick(all_players: pd.DataFrame, gw: int, next_gw: int, budget: float) -> tuple[pd.DataFrame, float]:
    """(the best Free Hit XI for one GW with its points in _p, its total with the captain twice):
    exact, 3 per club, within budget."""
    pool = all_players.assign(_p=project_gw_points(all_players, gw, next_gw))
    fh_xi = free_hit_xi(pool[pool["_p"] > 0.5], "_p", budget=budget, club_cap=3)
    return fh_xi, float(fh_xi["_p"].sum()) + (float(fh_xi["_p"].max()) if not fh_xi.empty else 0.0)


def free_hit_gain(my_team: pd.DataFrame, all_players: pd.DataFrame, gw: int, next_gw: int, budget: float) -> float:
    """What a Free Hit adds in one GW: the best XI the money buys minus the squad's own best XI
    (captain twice on both sides), never below 0."""
    best = free_hit_pick(all_players, gw, next_gw, budget)[1]
    return gw_chip_values(my_team, gw, next_gw, best)["Free Hit"]["gain"]


def gw_chip_values(squad: pd.DataFrame, gw: int, next_gw: int, fh_best: float,
                   captain: int | None = None) -> dict:
    """{chip: {"gain", "detail"}} in one GW for this squad: Bench Boost its bench, Triple Captain its
    captain (the given player, else the best XI's top scorer), Free Hit fh_best (the best XI the
    money buys, captain twice) less its own best XI."""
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
        },
    }


def chip_values_by_gw(my_team: pd.DataFrame, all_players: pd.DataFrame,
                      gws: list, next_gw: int, bank: float) -> dict:
    """{chip: {gw: {"gain": float, "detail": str}}} for the plannable chips, with today's squad (the
    Free Hit's also keep "best", the best XI's points, for planner.chip_plan_after)."""
    values: dict = {c: {} for c in PLANNABLE_CHIPS}
    fh_budget = free_hit_budget(my_team, bank)
    for gw in gws:
        week = gw_chip_values(my_team, gw, next_gw, free_hit_pick(all_players, gw, next_gw, fh_budget)[1])
        for c in PLANNABLE_CHIPS:
            values[c][gw] = week[c]
    return values


def plan_chips(my_team: pd.DataFrame, all_players: pd.DataFrame, chip_info: dict,
               current_gw: int, bank: float) -> dict | None:
    """
    Schedule the available Free Hit / Bench Boost / Triple Captain chips.

    Returns None when no plannable chip is available, else a dict with:
      horizon      list of GWs considered
      expires_gw   last GW the chips can be played (window end)
      plan         [{"chip", "gw", "gain", "detail"}] sorted by gw (gw None = not played)
      values       {chip: {gw: {"gain", "detail"}}}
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

    values = chip_values_by_gw(my_team, all_players, horizon, next_gw, bank)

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
            if gw > chip_end:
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
        "this_gw": this_gw,
        "next_gw": next_gw,
        "must_use": must_use,
    }
