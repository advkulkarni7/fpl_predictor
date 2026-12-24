"""Multi-week planner: transfers, rolls, hits and chips for the next GWs, planned together.

One integer programme (PuLP with the HiGHS solver: PuLP's CBC hangs on it) over a shortlist, in the
style of the multi-period model in sertalpbilal/FPL-Optimization-Tools. Each week it decides the
transfers (0 = roll), any hits and at most one chip; free transfers bank +1 a week up to 5, a Wildcard or Free Hit week keeps them without
the +1, and every paid transfer costs 4. Budgets use selling prices plus the bank; the squad is
2/5/5/3 with at most 3 per club; every week scores its best XI with the captain counted twice.

  Free Hit        that week scores the best Free Hit XI with its top scorer twice (chip_planner's
                  pick, today's money: FreeHitPick.points, the chip plan's figure; its bench isn't
                  counted, which changed calls for the worse in the replay); the permanent squad is
                  unchanged that week
  Wildcard        that week's transfers are free and no hits are allowed
  Bench Boost     the bench counts
  Triple Captain  the captain counts three times

Chips not used inside the horizon are worth chip_planner's hold values (the Wildcard a fixed value),
so the plan doesn't spend a chip just because the horizon ends; free transfers left at the end are
worth FT_END_VALUE each, so it doesn't burn them for nothing. Inside the horizon a player you own
is only sold and one you don't is only bought (no buying back), and each chip is played only in one
given week or held: both cut the solver's work several times over. Each solve stops within GAP_ABS
points of the best plan, so the roll / use call is exact to that margin (a few seconds a solve).

  plan_weeks(...)        the best plan (optionally with week-1 transfers forced or ruled out)
  roll_or_use(...)       the best plan that uses a transfer next GW vs the best that rolls (vs the Wildcard)
  plan_team(...)         roll_or_use for a team's chip status and chip_planner's chip weeks (chips that expire
                         within the plan: the best of every placement, best_chip_placement)
  transfer_call(...)     the call and its reasons, both totals side by side
  week_rows(...)         a plan as table rows; chip_plan_after(...): the chip schedule as the plan plays it
"""
from __future__ import annotations

import itertools
import logging
import time
from dataclasses import dataclass, field

import pandas as pd

import chip_planner
import transfer_maths as tm
import ui_html

log = logging.getLogger(__name__)

HORIZON = 6               # GWs planned together (the data has 8 proj_gw weeks)
SHORTLIST_PER_POS = 5     # best players per position you don't own, by points over the horizon
SHORTLIST_CHEAP = 1       # plus the cheapest one per position who scores (a downgrade that funds upgrades)
BENCH_WEIGHT = 0.1        # bench points outside Bench Boost weeks: the season replay's squad rule
FH_BENCH = False          # a Free Hit week counts its pick's bench at BENCH_WEIGHT too, as every other week does
PLACE_ALL_CHIPS = False   # every Free Hit / Bench Boost / Triple Captain the team holds gets the placement search's
                          # week, not only those expiring within the plan (else chip_planner's week)
FT_END_VALUE = 1.0        # points per free transfer left after the horizon: the best of 0 / 1 / 2 in the replay (MODEL_CHECK.md)
TIME_LIMIT_S = 20.0       # per solve, a safety net: team 5558831's solves take ~5-7 s each to GAP_ABS; at
                          # the limit the best plan found so far is used (logged, and a close call if the
                          # solver can't rule out the other plan)
GAP_ABS = 0.2             # stop within 0.2 pts of the best plan: the roll / use call compares two plans'
                          # totals, so each must be nearly exact (a 0.5% gap left ~2 pts, more than many calls)
FAST_GAP = 0.005          # the first, fast solve: within 0.5%; solved again to GAP_ABS only when the
                          # plans' bounds can't settle the call (1% and 2% were no faster)
QUOTE_CLOSE = 2.0         # a plan the cards quote within this many points of the chosen one is solved to GAP_ABS too,
                          # so the gap they show is right (audit A2-06: a fast solve could be ~1.7 pts short)
SPECULATE_FREE = True     # solve the no-hit "free" plan with the others, not after them (wall ~7.4 -> 5.2 s)
NEAR_TIE_PTS = 0.5        # use and roll totals closer than this over the horizon are shown as a close call
                          # (Advait's threshold: well inside the projections' error); display only
CLOSE_CALL_LABEL = "CLOSE CALL \u2013 either is fine"
HIT_MARGIN = 2.0          # points over the horizon a plan with a hit next GW must gain over the best plan
                          # without one. Replay (MODEL_CHECK.md): 2 ties with 0 and beats 4 and 6, none clearly
                          # helps; 2 stops the closest hits without costing points
CHIPS = ("Wildcard", "Free Hit", "Bench Boost", "Triple Captain")
CHIP_SHORT = {"Free Hit": "FH", "Bench Boost": "BB", "Triple Captain": "TC", "Wildcard": "WC"}
PLACEMENTS_MAX = 24       # expiring chips' placements re-solved (chip_placements): every one up to this (2 chips
                          # over 5 GWs, 3 over 4); past it the best by chip_planner's per-week gains, and each
                          # Wildcard week's best (the Wildcard has no per-week figure)
PLACEMENT_THREADS = 3     # their solves at once (team 5558831, 21 Dec: 6 placements in 2.1 s, 4.1 s one at a time)
SHORTLIST_ALL = 6         # up to this many placements are all solved precisely; past it (the Wildcard in the search:
                          # 30 for four chips over GW17-19) each is solved quickly and only those that could still
                          # decide again precisely (best_chip_placement)
FT_CHIPS = ("Free Hit", "Wildcard")   # expiring chips the search may let expire: their week adds no free transfer
                          # (FPL), so a small gain can cost more than it brings. A Wildcard that doesn't expire
                          # within the plan has its own solves (roll_or_use)
EXPIRE_MARGIN = GAP_ABS   # let one expire only when that beats playing it by more than the solver's margin, so the
                          # call doesn't flip between runs on noise (a constant: tests set GAP_ABS to ~0)
SQUAD_QUOTA, XI_LIMITS = tm.SQUAD_QUOTA, tm.XI_LIMITS     # FPL's rules (transfer_maths)


@dataclass
class Week:
    """One GW of a plan."""
    gw: int
    chip: str | None
    moves: list[tuple[int, int]]          # (player out, player in), permanent squad
    free_transfers: int                   # before this week's transfers
    hit: int                              # points paid for extra transfers
    points: float                         # XI + captain (+ TC, + BB bench); bench weight not included
    xi: list[int]                         # empty in a Free Hit week (that week plays the Free Hit XI)
    captain: int | None
    squad: list[int]                      # the permanent squad that week


@dataclass
class Plan:
    """A plan over the horizon."""
    weeks: list[Week]
    total: float                          # points - hits over the horizon
    objective: float                      # what the solver maximised (+ hold values, end FT value)
    ft_end: int                           # free transfers left after the horizon
    chips_held: dict[str, float] = field(default_factory=dict)   # chip -> hold value counted
    seconds: float = 0.0
    bound: float = float("inf")           # the most any plan of this kind can score (the solver's bound)
    precise: bool = True                  # solved to GAP_ABS (else to FAST_GAP)

    @property
    def first(self) -> Week:
        return self.weeks[0]


def week_columns(df: pd.DataFrame, next_gw: int, horizon: int = HORIZON) -> dict[int, str]:
    """{gw: points column}: expected_pts for the next GW, proj_gw{gw} for the weeks after."""
    cols = {int(next_gw): "expected_pts" if "expected_pts" in df.columns else f"proj_gw{next_gw}"}
    for g in range(int(next_gw) + 1, int(next_gw) + horizon):
        if f"proj_gw{g}" not in df.columns:
            break
        cols[g] = f"proj_gw{g}"
    return cols


def chip_name(label: str) -> str | None:
    """'Wildcard (second half)' -> 'Wildcard'; None for anything that isn't one of the four chips."""
    return next((c for c in CHIPS if label.startswith(c)), None)


def _gw_set(weeks: int | list[int] | None) -> set[int]:
    """A chip's allowed GWs as a set: one GW, a list of them, or none."""
    if weeks is None:
        return set()
    return {int(g) for g in weeks} if isinstance(weeks, (list, tuple, set, frozenset)) else {int(weeks)}


def _hold_value(chip: str, expiry: int, last_gw: int, next_gw: int) -> float:
    """What keeping a chip is worth (chip_planner.hold_value): 0 if it expires inside the horizon (it's
    lost), for the Wildcard too: it is tried next GW and in a later week before it expires
    (wildcard_later_week), so the plan plays it in the better of the two rather than losing it."""
    if expiry <= last_gw:
        return 0.0
    return chip_planner.hold_value(chip, expiry - last_gw)


def shortlist(squad: pd.DataFrame, pool: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """The squad plus, per position, the best players by horizon points and the cheapest scorers."""
    others = pool[~pool["player_id"].isin(squad["player_id"])].copy()
    others["_h"] = others[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).clip(lower=0).sum(axis=1)
    keep = []
    for pos in SQUAD_QUOTA:
        g = others[others["position"] == pos]
        keep += g.nlargest(SHORTLIST_PER_POS, "_h")["player_id"].tolist()
        keep += g[g["_h"] > 0].nsmallest(SHORTLIST_CHEAP, "price")["player_id"].tolist()
    picked = others[others["player_id"].isin(set(keep))].drop(columns="_h")
    return pd.concat([squad.assign(_owned=True), picked.assign(_owned=False)], ignore_index=True)


def plan_weeks(squad: pd.DataFrame, pool: pd.DataFrame, bank: float, free_transfers: int,
               chips: dict[str, int], next_gw: int, horizon: int = HORIZON, week1: str | None = None,
               ft_end_value: float = FT_END_VALUE, time_limit: float = TIME_LIMIT_S,
               chip_weeks: dict[str, int | list[int]] | None = None, precise: bool = True,
               free_hit: dict[int, chip_planner.FreeHitPick] | None = None,
               play: tuple[tuple[str, ...], int] | None = None, relax: bool = False,
               short: pd.DataFrame | None = None) -> Plan | float | None:
    """The best plan for the next `horizon` GWs. chips: {chip: last GW it can be played} for the chips
    you have; chip_weeks: {chip: the GW, or GWs, it may be played} (play it in one of them or hold it; a GW
    outside the horizon holds it); free_hit: {GW: the Free Hit squad} from chip_planner's schedule (made here
    for a GW it lacks); play: (chips, n): at least n of these chips are played (expiring_play: an expiring
    chip isn't held while a week gains from it; the model picks their weeks with the transfers, one chip a
    GW). week1: None (free), "use" (at least one transfer next GW), "free" (at
    least one, no hit), "roll" (none), "wildcard" (the Wildcard next GW) or "wc_later" (the Wildcard
    in the one later week chip_weeks allows). precise: stop within
    GAP_ABS points of the best plan, else within FAST_GAP (the plan's bound says how far it can be).
    relax: return only the most any such plan can score, the same model with every variable continuous (its LP
    relaxation, ~0.1 s: PlacementSearch). short: the shortlist (shortlist(squad, pool, the horizon's columns)) when
    the caller has it (plan_team makes it once for all its solves). None if HiGHS is missing or no plan is feasible."""
    try:
        import pulp
        gaps = {"gapRel": 0.0, "gapAbs": GAP_ABS} if precise else {"gapRel": FAST_GAP, "gapAbs": GAP_ABS}
        solver = pulp.HiGHS(msg=False, timeLimit=time_limit, threads=1, **({"mip": False} if relax else gaps))
        if not solver.available():
            raise ImportError("highspy")
    except ImportError as exc:
        # CBC (PuLP's bundled solver) hangs on this model past 2 GWs, so it isn't a fallback
        log.warning("Planner: HiGHS isn't available (%s)", exc)
        return None
    t0 = time.time()
    wk = week_columns(squad, next_gw, horizon)
    gws = sorted(wk)
    sl = (shortlist(squad, pool, list(wk.values())) if short is None else short).reset_index(drop=True)
    n = len(sl)
    P, T = range(n), range(len(gws))
    pos = sl["position"].tolist()
    club = sl["team_name"].tolist()
    buy = pd.to_numeric(sl["price"], errors="coerce").fillna(99.0).round(1).tolist()
    sell_col = sl["sell_price"] if "sell_price" in sl.columns else sl["price"]
    sell = [round(float(sp), 1) if own else buy[i]
            for i, (sp, own) in enumerate(zip(pd.to_numeric(sell_col, errors="coerce").fillna(sl["price"]), sl["_owned"]))]
    pts = [[max(0.0, float(v)) if pd.notna(v) else 0.0 for v in pd.to_numeric(sl[wk[g]], errors="coerce")] for g in gws]
    owned = sl["_owned"].astype(bool).tolist()
    cap_ev = (pd.to_numeric(sl["captain_ev"], errors="coerce").fillna(-1.0).tolist()
              if "captain_ev" in sl.columns and int(next_gw) in wk and wk[int(next_gw)] == "expected_pts" else None)
    owned_per_club = sl.loc[sl["_owned"].astype(bool), "team_name"].value_counts().to_dict()
    have = {c: int(e) for c, e in chips.items() if c in CHIPS}
    can = {c: [t for t in T if gws[t] <= have[c]] for c in have}
    for c, g in (chip_weeks or {}).items():
        if c in can:
            allowed = set(g) if isinstance(g, (list, tuple, set, frozenset)) else {g}
            can[c] = [t for t in can[c] if gws[t] in allowed]

    m = pulp.LpProblem("fpl_planner", pulp.LpMaximize)
    B = pulp.LpBinary
    s = pulp.LpVariable.dicts("s", (P, T), cat=B)          # permanent squad in week t
    tin = pulp.LpVariable.dicts("in", (P, T), cat=B)
    tout = pulp.LpVariable.dicts("out", (P, T), cat=B)
    lin = pulp.LpVariable.dicts("l", (P, T), cat=B)        # starting XI
    cap = pulp.LpVariable.dicts("c", (P, T), cat=B)
    # bench (weighted) outside BB / FH weeks: its own variables only when a Free Hit week can empty the XI
    fh_possible = "Free Hit" in have and bool(can.get("Free Hit"))
    bq = pulp.LpVariable.dicts("bq", (P, T), cat=B) if fh_possible else None
    chip = {c: {t: pulp.LpVariable(f"chip_{c[:2]}_{t}", cat=B) for t in can[c]} for c in have}
    use = lambda c, t: chip[c][t] if c in chip and t in chip[c] else 0
    fh_pick = ({t: (free_hit or {}).get(gws[t]) or chip_planner.free_hit_pick(
                    pd.concat([squad, pool], ignore_index=True), gws[t], next_gw, chip_planner.free_hit_budget(squad, bank))
                for t in can["Free Hit"]} if "Free Hit" in chip else {})
    x3 = pulp.LpVariable.dicts("x3", (P, T), cat=B) if "Triple Captain" in chip else None
    bbx = pulp.LpVariable.dicts("bb", (P, T), cat=B) if "Bench Boost" in chip else None
    ft = pulp.LpVariable.dicts("ft", range(len(gws) + 1), lowBound=0, upBound=tm.MAX_FREE_TRANSFERS, cat="Integer")
    # Bounded integers: CBC 2.10's feasibility pump can loop on unbounded ones.
    u = pulp.LpVariable.dicts("u", T, lowBound=0, upBound=tm.MAX_FREE_TRANSFERS, cat="Integer")  # free ones used
    e = pulp.LpVariable.dicts("e", T, lowBound=0, upBound=15, cat="Integer")       # paid transfers (-4 each)
    w = pulp.LpVariable.dicts("w", T, lowBound=0, upBound=15, cat="Integer")       # Wildcard transfers
    lost = pulp.LpVariable.dicts("lost", T, lowBound=0, upBound=1)                  # a free transfer past 5
    # Budget, in whole tenths of £M: with no buying back, the squad each week (owned players at their
    # selling price, bought ones at their price) costs at most the bank plus the squad's selling value.
    cost10 = [int(round(10 * (sell[i] if owned[i] else buy[i]))) for i in P]
    budget10 = int(round(10 * float(bank))) + sum(cost10[i] for i in P if owned[i])

    m += ft[0] == int(free_transfers)
    for t in T:
        prev = (lambda i: 1 if owned[i] else 0) if t == 0 else (lambda i, t=t: s[i][t - 1])
        wc, fh = use("Wildcard", t), use("Free Hit", t)
        for i in P:
            m += s[i][t] - prev(i) == tin[i][t] - tout[i][t]
            # Within the horizon a player you own can only be sold and one you don't can only be bought
            # (no buying and selling the same player back: the Free Hit covers one-week swaps). This
            # cuts the solver's work several times over.
            m += (tin[i][t] == 0) if owned[i] else (tout[i][t] == 0)
        for p, q in SQUAD_QUOTA.items():
            m += pulp.lpSum(s[i][t] for i in P if pos[i] == p) == q
        for cl in sorted(set(club)):          # sorted: the same model (and plan) every run
            # FPL lets you keep a 4th player from a club after a real-life transfer (until you sell one)
            m += pulp.lpSum(s[i][t] for i in P if club[i] == cl) <= max(tm.MAX_PER_CLUB, owned_per_club.get(cl, 0))
        n_in = pulp.lpSum(tin[i][t] for i in P)
        m += n_in == u[t] + e[t] + w[t]
        m += u[t] <= ft[t]
        m += u[t] <= tm.MAX_FREE_TRANSFERS * (1 - wc)       # a Wildcard week's moves are the Wildcard's
        m += w[t] <= 15 * wc
        m += e[t] <= 15 * (1 - wc)                          # no hits in a Wildcard week
        if isinstance(fh, pulp.LpVariable):
            m += n_in <= 15 * (1 - fh)                      # Free Hit week: permanent squad unchanged
        # +1 a week, none in WC / FH weeks, at most 5: the count is exact (FPL's), so the week-by-week column is
        # the planner's own. lost: the +1 a week with 5 already loses (only then: ft[t + 1] is 5)
        m += ft[t + 1] == ft[t] - u[t] + 1 - wc - fh - lost[t]
        m += tm.MAX_FREE_TRANSFERS * lost[t] <= ft[t + 1]
        m += pulp.lpSum(cost10[i] * s[i][t] for i in P) <= budget10
        # starting XI from the squad (none in a Free Hit week: that week scores the Free Hit XI)
        for i in P:
            m += lin[i][t] <= s[i][t]
            m += cap[i][t] <= lin[i][t]
            if bq is not None:
                m += bq[i][t] <= s[i][t] - lin[i][t]
                m += bq[i][t] <= 1 - fh - use("Bench Boost", t)
            if x3 is not None:
                m += x3[i][t] <= cap[i][t]
            if bbx is not None:
                m += bbx[i][t] <= s[i][t] - lin[i][t]
                m += bbx[i][t] <= use("Bench Boost", t)
        m += pulp.lpSum(lin[i][t] for i in P) == 11 * (1 - fh)
        for p, (lo, hi) in XI_LIMITS.items():
            m += pulp.lpSum(lin[i][t] for i in P if pos[i] == p) >= lo * (1 - fh)
            m += pulp.lpSum(lin[i][t] for i in P if pos[i] == p) <= hi * (1 - fh)
        m += pulp.lpSum(cap[i][t] for i in P) == 1 - fh
        if x3 is not None:
            m += pulp.lpSum(x3[i][t] for i in P) <= use("Triple Captain", t)
        m += pulp.lpSum(chip[c][t] for c in chip if t in chip[c]) <= 1      # one chip per GW
    for c in chip:
        m += pulp.lpSum(chip[c].values()) <= 1
    if play is not None:
        forced, n_play = play
        m += pulp.lpSum(chip[c][t] for c in forced if c in chip for t in chip[c]) >= int(n_play)
    if week1 == "wildcard":
        m += use("Wildcard", 0) == 1
    elif week1 == "wc_later":
        m += pulp.lpSum(chip.get("Wildcard", {}).values()) == 1
    elif week1 in ("use", "free"):
        m += pulp.lpSum(tin[i][0] for i in P) >= 1
        if week1 == "free":
            m += e[0] == 0
    elif week1 == "roll":
        m += pulp.lpSum(tin[i][0] for i in P) == 0

    last = gws[-1]
    hold = {c: _hold_value(c, have[c], last, gws[0]) for c in have}
    week_pts = {t: pulp.lpSum(pts[t][i] * (lin[i][t] + cap[i][t]
                                           + (x3[i][t] if x3 is not None else 0)
                                           + (bbx[i][t] if bbx is not None else 0)) for i in P)
                   + (fh_pick[t].points * use("Free Hit", t) if t in fh_pick else 0.0) for t in T}
    fh_bench = (pulp.lpSum(BENCH_WEIGHT * float(fh_pick[t].bench["_p"].sum()) * use("Free Hit", t)
                           for t in fh_pick if not fh_pick[t].bench.empty) if FH_BENCH else 0.0)
    m += (pulp.lpSum(week_pts.values()) + fh_bench
          + BENCH_WEIGHT * pulp.lpSum(pts[t][i] * (bq[i][t] if bq is not None else s[i][t] - lin[i][t]
                                                   - (bbx[i][t] if bbx is not None else 0))
                                       for i in P for t in T)
          - tm.HIT * pulp.lpSum(e.values())
          + pulp.lpSum(hold[c] * (1 - pulp.lpSum(chip[c].values())) for c in chip)
          + ft_end_value * ft[len(gws)])
    try:
        m.solve(solver)
    except KeyError as exc:
        # PuLP 3.3 has no status for some HiGHS stops (e.g. kMemoryLimit) and raises KeyError: no plan
        log.warning("Planner: %s plan stopped by the solver (%s)", week1, exc)
        return None
    if relax:
        return float(pulp.value(m.objective)) if pulp.LpStatus[m.status] == "Optimal" else None
    if pulp.LpStatus[m.status] != "Optimal" and m.sol_status <= 0:
        log.warning("Planner: no plan (%s)", pulp.LpStatus[m.status])
        return None
    if time.time() - t0 >= time_limit:
        log.warning("Planner: %s plan stopped at the %.1f s limit (best plan found so far)", week1, time_limit)

    val = lambda v: (v.value() or 0) if hasattr(v, "value") else v
    on = lambda v: val(v) > 0.5
    ids = sl["player_id"].tolist()
    weeks, total = [], 0.0
    for t in T:
        played = [i for i in P if on(s[i][t])]
        outs = [ids[i] for i in P if on(tout[i][t])]
        ins = [ids[i] for i in P if on(tin[i][t])]
        by_pos = lambda lst: sorted(lst, key=lambda pid: (pos[ids.index(pid)], pid))
        moves = list(zip(by_pos(outs), by_pos(ins)))
        used = next((c for c in chip if t in chip[c] and on(chip[c][t])), None)
        hit = int(round(val(e[t]))) * tm.HIT
        p = float(val(week_pts[t]))
        xi = [i for i in P if on(lin[i][t])]
        c = next((i for i in P if on(cap[i][t])), None)
        if t == 0 and c is not None and cap_ev is not None:
            # next GW's captain by Cap EV, the rule Home and My Squad use (tm.pick_xi); the points follow
            best = max(xi, key=lambda i: (cap_ev[i], pts[0][i]))
            p += (pts[0][best] - pts[0][c]) * (2 if used == "Triple Captain" else 1)
            c = best
        total += p - hit
        weeks.append(Week(gw=gws[t], chip=used, moves=moves, free_transfers=int(round(val(ft[t]))), hit=hit,
                          points=round(p, 2), xi=[ids[i] for i in xi], captain=ids[c] if c is not None else None,
                          squad=[ids[i] for i in played]))
    used_chips = {wk_.chip for wk_ in weeks if wk_.chip}
    objective = float(pulp.value(m.objective))
    try:    # the solver's proof: no plan scores more than its dual bound (the gap left when it stopped)
        info = m.solverModel.getInfo()
        bound = objective + abs(info.objective_function_value - info.mip_dual_bound)
    except AttributeError:
        bound = float("inf")
    return Plan(weeks=weeks, total=round(total, 2), objective=round(objective, 4),
                ft_end=int(round(val(ft[len(gws)]))),
                chips_held={c: round(hold[c], 2) for c in have if c not in used_chips},
                seconds=round(time.time() - t0, 2), bound=round(bound, 4), precise=precise)


def _candidates(plans: dict, margin: float) -> list[tuple[str, float, float]]:
    """(key, score, bound) for the call: each plan's objective and the most a plan of its kind can
    score. A plan with a hit next GW pays the margin. When the best "use" plan takes no hit, no plan
    without a hit can beat its bound: the better of it and the free plan stands for them, and a hit
    plan can score at most that bound less the margin ("hit?", no plan). The plan with the Wildcard
    in a later week ("wc_later") pays the margin if it takes a hit next GW; its bound covers its own
    kind (the Wildcard that week, whatever it does next GW), so no margin comes off it."""
    use, free = plans.get("use"), plans.get("free")
    out = [(k, p.objective, p.bound) for k in ("roll", "wildcard") if (p := plans.get(k)) is not None]
    if (later := plans.get("wc_later")) is not None:
        out.append(("wc_later", later.objective - (margin if later.first.hit else 0.0), later.bound))
    if use is not None and not use.first.hit:
        best, key = (free, "free") if free is not None and free.objective > use.objective else (use, "use")
        out += [(key, best.objective, use.bound), ("hit?", float("-inf"), use.bound - margin)]
    else:
        if free is not None:
            out.append(("free", free.objective, free.bound))
        if use is not None:
            out.append(("use", use.objective - margin, use.bound - margin))
    return out


def _decide(plans: dict, margin: float) -> tuple[str, bool, set[str]]:
    """(the winning key, settled, the keys to solve again to settle it). Ties go to rolling, then to
    plans without a hit. Settled: no other kind of plan can reach the winner's score (its bound)."""
    order = {"roll": 0, "free": 1, "wildcard": 2, "wc_later": 3, "use": 4}
    cands = _candidates(plans, margin)
    win = max((c for c in cands if c[0] != "hit?"), key=lambda c: (c[1], -order[c[0]]))
    rivals = {("use" if k == "hit?" else k) for k, _, b in cands if k != win[0] and b >= win[1]}
    return win[0], not rivals, (rivals | {win[0]}) if rivals else set()


def roll_or_use(squad: pd.DataFrame, pool: pd.DataFrame, bank: float, free_transfers: int,
                chips: dict[str, int], next_gw: int, chip_weeks: dict[str, int] | None = None,
                hit_margin: float | None = None, precise: bool = True, given: dict | None = None,
                **kw) -> dict | None:
    """The roll-or-use call from the best plans of each kind: "use" (a transfer next GW), "roll" (none),
    "wildcard" (the Wildcard next GW, if chip_weeks allows it then), "wc_later" (the Wildcard in the
    later week chip_weeks allows, if any; next GW as it likes) and, when the best use plan takes a hit,
    "free" (transfers next GW without a hit). Use, free and roll keep the Wildcard (its hold value).
    A plan with a hit next GW must beat the best plan without one by hit_margin points (HIT_MARGIN);
    else the call goes to the best plan without a hit and hit_close says the hit was close.

    Every plan is solved fast first (FAST_GAP). If the plans' bounds can't settle the call, the plans
    that could change it are solved again to GAP_ABS (precise=True; with precise=False the call is
    left unsettled: "close"). Returns {"use": the use plan shown (the called one if the call is
    use), "roll" (likewise), "wildcard", "wc_later", "hit": the best plan with a hit next GW or None,
    "no_wc": the plan the call would take without a Wildcard (for its gain), "call": "use" / "roll" /
    "wildcard", "close", "precise": whether a precise solve settled or tried to, "hit_close",
    "margin", "resolved": the keys solved again, "seconds"}; None if nothing could be planned. With
    the Free Hit scheduled next GW there is no use plan (no transfers in a Free Hit week). given: {key: plan} already
    solved (plan_team: the search's plan with the Wildcard placed next GW), used as they are."""
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time()
    margin = HIT_MARGIN if hit_margin is None else float(hit_margin)
    weeks = dict(chip_weeks or {})
    wc_weeks = _gw_set(weeks.get("Wildcard")) if "Wildcard" in chips else set()
    # plan_team placed the Wildcard (it expires within the plan): every plan plays it in its week (kw "play")
    wc_set = bool(wc_weeks) and "Wildcard" in (kw.get("play") or ((), 0))[0]
    wc_now = int(next_gw) in wc_weeks
    wc_later = min(wc_weeks - {int(next_gw)}, default=None) if not wc_set else None
    # The Wildcard next GW and in the later week each get their own solve, the Wildcard forced: an
    # optional Wildcard week inside the other plans makes each solve 2-4x slower. Those keep it.
    held_wc = weeks if wc_set else {**weeks, "Wildcard": []} if wc_weeks else weeks
    fh_now = _gw_set(weeks.get("Free Hit")) == {int(next_gw)} and "Free Hit" in chips
    week_chips = ({} if fh_now or wc_set and wc_now else {"use": held_wc, "free": held_wc}) \
        | ({} if wc_set and wc_now else {"roll": held_wc}) \
        | ({"wildcard": {**weeks, "Wildcard": int(next_gw)}} if wc_now else {}) \
        | ({"wc_later": {**weeks, "Wildcard": wc_later}} if wc_later is not None else {})
    args = (squad, pool, bank, free_transfers, chips, next_gw)

    def solve(keys: set[str], fine: bool) -> None:
        with ThreadPoolExecutor(max_workers=max(1, len(keys))) as ex:   # HiGHS runs outside the GIL
            futures = {k: ex.submit(plan_weeks, *args, week1=k, chip_weeks=week_chips[k], precise=fine, **kw)
                       for k in keys}
            plans.update({k: f.result() for k, f in futures.items()})

    def need_free(fine: bool) -> set[str]:
        """The free plan, when the use plan takes a hit and free transfers allow one without."""
        use = plans.get("use")
        if use is None or not use.first.hit or int(free_transfers) < 1:
            return set()
        if "free" not in plans:
            return {"free"}
        free = plans["free"]
        return {"free"} if fine and free is not None and not free.precise else set()

    plans: dict = {k: p for k, p in (given or {}).items() if k in week_chips}   # given: plans already solved
    solve({k for k in week_chips if k not in plans and (k != "free" or SPECULATE_FREE and int(free_transfers) >= 1)},
          False)
    solve(need_free(False), False)
    found = {k: p for k, p in plans.items() if p is not None}
    if not found:
        return None
    key, settled, again = _decide(found, margin)
    resolved: set[str] = set()
    if not settled and precise:
        resolved = {k for k in again if found[k].precise is False}
        solve(resolved, True)
        extra = need_free(True)
        solve(extra, True)
        resolved |= extra
        found = {k: p for k, p in plans.items() if p is not None}
        key, settled, _ = _decide(found, margin)
    if precise:   # the plans quoted close to the chosen one, solved to GAP_ABS (none can overtake it: the call stands)
        close = {k for k, p in found.items() if k != key and k in week_chips and not p.precise
                 and p.bound - p.objective > GAP_ABS and found[key].total - p.total <= QUOTE_CLOSE}
        solve(close, True)
        resolved |= close
        found = {k: p for k, p in plans.items() if p is not None}
        key, settled, _ = _decide(found, margin)
    use, free = found.get("use"), found.get("free")
    hit = use if use is not None and use.first.hit else None
    no_hit_use = free if free is not None else (use if hit is None else None)
    called = found[key]
    call = ("roll" if not called.first.moves else "use") if key == "wc_later" else \
        "use" if key in ("use", "free") else key
    holding = {k: p for k, p in found.items() if k not in ("wildcard", "wc_later")}
    no_wc = holding[_decide(holding, margin)[0]] if holding else None
    shown = {"use": no_hit_use or use, "roll": found.get("roll")}
    if call in shown:
        shown[call] = called
    return {**shown, "wildcard": found.get("wildcard"), "wc_later": found.get("wc_later"), "hit": hit,
            "no_wc": no_wc, "call": call, "close": not settled, "precise": precise, "margin": margin,
            "hit_close": hit is not None and key != "use" and hit.objective > called.objective,
            "resolved": sorted(resolved), "seconds": round(time.time() - t0, 2)}


def team_chips(chip_info: dict | None) -> dict[str, int]:
    """{chip: last GW it can be played} for the chips in chip_info (build_chip_status's labels)."""
    info = chip_info or {}
    expiry = info.get("chip_expiry", {}) or {}
    have = {}
    for label in info.get("available_chips", []) or []:
        c = chip_name(str(label))
        if c:
            have[c] = int(expiry.get(label, 38))
    return have


def scheduled_chip_weeks(chip_plan: dict | None, chips: dict[str, int], next_gw: int) -> dict[str, int | list[int]]:
    """{chip: the GW(s) the planner may play it}: chip_planner's schedule for the Free Hit, Bench
    Boost and Triple Captain (chips it holds are left out); next GW for the Wildcard unless another
    chip is scheduled then (plan_team adds its later week)."""
    weeks = {r["chip"]: int(r["gw"]) for r in (chip_plan or {}).get("plan", []) if r.get("gw")}
    if "Wildcard" in chips:
        weeks["Wildcard"] = [] if int(next_gw) in weeks.values() else [int(next_gw)]
    return {c: g for c, g in weeks.items() if c in chips}


def wildcard_later_week(squad: pd.DataFrame, pool: pd.DataFrame, bank: float, next_gw: int, expiry: int,
                        blocked: set[int], chip_plan: dict | None = None) -> int | None:
    """The one later GW the planner tries the Wildcard in: inside the horizon, up to its expiry, not a
    GW with another chip, where the squad falls furthest behind the best XI its money buys
    (chip_planner.free_hit_gain, from chip_plan's values when they have it). None if no such GW."""
    gws = [g for g in week_columns(squad, next_gw) if int(next_gw) < g <= int(expiry) and g not in blocked]
    if not gws:
        return None
    known = ((chip_plan or {}).get("values") or {}).get("Free Hit") or {}
    all_players = pd.concat([squad, pool], ignore_index=True)
    budget = chip_planner.free_hit_budget(squad, bank)
    gap = {g: float(known[g]["gain"]) if g in known else
           chip_planner.free_hit_gain(squad, all_players, g, next_gw, budget) for g in gws}
    return max(gws, key=lambda g: (gap[g], -g))


def expiring_chips(have: dict[str, int], gws: list[int]) -> dict[str, list[int]]:
    """{chip: the GWs of the plan it can be played in} for the chips that expire within the plan's weeks gws (the
    first half's chips, last playable in GW19, from GW14 on): the Free Hit, Bench Boost, Triple Captain and
    Wildcard."""
    last = max(gws, default=0)
    return {c: [g for g in gws if g <= have[c]] for c in (*chip_planner.PLANNABLE_CHIPS, "Wildcard")
            if c in have and have[c] <= last and any(g <= have[c] for g in gws)}


def gains_before_expiry(chip_plan: dict | None, chip: str, weeks: list[int]) -> bool:
    """Whether the chip gains in any of these weeks (chip_planner's figures, today's squad). The Wildcard has no
    per-week figure (its gain is the re-solved plan's), so it counts as gaining: the search weighs it."""
    if chip == "Wildcard":
        return True
    values = ((chip_plan or {}).get("values") or {}).get(chip) or {}
    return any(float((values.get(g) or {}).get("gain", 0.0)) > 0 for g in weeks)


def expiring_play(chip_plan: dict | None, expiring: dict[str, list[int]]) -> tuple[tuple[str, ...], int] | None:
    """(the expiring chips that gain in a week before they expire (the Wildcard always), how many of them fit: one
    chip a GW). None without any."""
    gaining = tuple(c for c, w in expiring.items() if gains_before_expiry(chip_plan, c, w))
    if not gaining:
        return None
    return gaining, min(len(gaining), len({g for c in gaining for g in expiring[c]}))


def chip_placements(expiring: dict[str, list[int]], play: tuple[tuple[str, ...], int], blocked: set[int],
                    chip_plan: dict | None = None, limit: int = PLACEMENTS_MAX) -> list[dict[str, int]]:
    """Every way to play play's chips (n of them) in distinct GWs up to each one's expiry, none in a blocked GW
    (another chip's week): [{chip: GW}]. Over limit placements, the limit best by chip_planner's own per-week
    gains (today's squad), so the re-solves stay a few seconds (3 chips over 6 GWs would be 120). The Wildcard has
    no per-week gain, so each of its weeks keeps its best placement of the other chips: the cap never drops it."""
    chips, n = play
    out = []
    for group in itertools.combinations(chips, n):
        options = [[g for g in expiring[c] if g not in blocked] for c in group]
        for weeks in itertools.product(*options):
            if len(set(weeks)) == len(weeks):
                out.append(dict(zip(group, weeks)))
    return _capped(out, chip_plan, limit)


def _capped(out: list[dict[str, int]], chip_plan: dict | None, limit: int) -> list[dict[str, int]]:
    """Over limit placements, the limit best by chip_planner's per-week gains; each Wildcard week keeps its best."""
    if len(out) > limit:
        values = (chip_plan or {}).get("values") or {}
        score = lambda p: sum(float((values.get(c, {}).get(g) or {}).get("gain", 0.0)) for c, g in p.items())
        ranked = sorted(out, key=score, reverse=True)
        wc_best = [next(p for p in ranked if p.get("Wildcard") == g)
                   for g in sorted({p["Wildcard"] for p in out if "Wildcard" in p})]
        rest = [p for p in ranked if p not in wc_best][:max(0, limit - len(wc_best))]
        out = [p for p in ranked if p in wc_best or p in rest]
    return out


def with_optional(placements: list[dict[str, int]], optional: dict[str, list[int]], blocked: set[int],
                  chip_plan: dict | None = None, limit: int = PLACEMENTS_MAX) -> list[dict[str, int]]:
    """PLACE_ALL_CHIPS: each placement with every way to offer the optional chips (held ones that don't expire within
    the plan) a week of their own (the plan plays or holds each there), capped as chip_placements is."""
    if not optional:
        return placements
    out: list[dict[str, int]] = []
    for base in placements:
        options = [[g for g in optional[c] if g not in blocked and g not in base.values()] or [None] for c in optional]
        for wk in itertools.product(*options):
            given = [g for g in wk if g is not None]
            if len(set(given)) == len(given):
                pl = {**base, **{c: g for c, g in zip(optional, wk) if g is not None}}
                if pl not in out:
                    out.append(pl)
    return _capped(out, chip_plan, limit)


def let_go_placements(expiring: dict[str, list[int]], play: tuple[tuple[str, ...], int], blocked: set[int],
                      chip_plan: dict | None = None) -> list[dict[str, int]]:
    """The placements that let the Free Hit or the Wildcard expire (FT_CHIPS), or both: for each, the other gaining
    chips' placements without it ([{}] when none is left); [] when play has no such chip. A Bench Boost or Triple
    Captain costs no free transfer, so one that gains is always played."""
    ft_chips = [c for c in play[0] if c in FT_CHIPS]
    out: list[dict[str, int]] = []
    for k in range(1, len(ft_chips) + 1):
        for drop in itertools.combinations(ft_chips, k):
            keep = tuple(c for c in play[0] if c not in drop)
            pls = (chip_placements(expiring, (keep, min(len(keep), len({g for c in keep for g in expiring[c]}))),
                                   blocked, chip_plan) if keep else [{}])
            out += [p for p in pls if p not in out]
    return out


def plan_value(plan: Plan) -> float:
    """What a plan is worth when deciding to let a chip expire: its points over the plan's GWs (less hits) plus
    FT_END_VALUE for each free transfer left at the end. Not the solver's objective: that also counts the bench
    (BENCH_WEIGHT), and a Free Hit week counts none (Later in docs/PLAN.md)."""
    return plan.total + FT_END_VALUE * plan.ft_end


def pick_placement(played: list[tuple[dict[str, int], float, float]],
                   let_go: list[tuple[dict[str, int], float, float]]
                   ) -> tuple[dict[str, int], dict[str, int], float | None] | None:
    """From (placement, objective, plan_value) triples, each group ranked by the objective: (the placement,
    {chip: the GW it would have been played in} for the chips it lets expire, the best played's plan value less
    the best let_go's, or None without both). The best of let_go wins only when its plan value beats the best of
    played's by more than EXPIRE_MARGIN; else the best of played. None if both are empty."""
    best = max(played, key=lambda x: x[1], default=None)
    alt = max(let_go, key=lambda x: x[1], default=None)
    gain = best[2] - alt[2] if best is not None and alt is not None else None
    if alt is not None and (best is None or alt[2] > best[2] + EXPIRE_MARGIN):
        return alt[0], {c: g for c, g in (best[0] if best else {}).items() if c in FT_CHIPS and c not in alt[0]}, gain
    return (best[0], {}, gain) if best is not None else None


def _move_waits(with_chip: Plan, without: Plan, gw: int) -> str:
    """Why a chip's week costs: what happens to the move the plan without it makes that GW ('the GW17 move waits
    a week'), or that the week adds no free transfer; '' when neither."""
    week = next((w for w in without.weeks if w.gw == gw), None)
    if week is None or not week.moves:
        return "its week adds no free transfer" if with_chip.ft_end < without.ft_end else ""
    later = [w.gw for w in with_chip.weeks if w.gw > gw and set(week.moves) & set(w.moves)]
    what = f"the GW{gw} move{'s' if len(week.moves) != 1 else ''}"
    verb = "waits" if len(week.moves) == 1 else "wait"
    if not later:
        return f"{what} {'is' if len(week.moves) == 1 else 'are'}n't made"
    return f"{what} {verb} a week" if later[0] == gw + 1 else f"{what} {verb} until GW{later[0]}"


BOUND_EPS = 0.01          # a plan is ruled out only when its bound is this far below the best plan it must beat (the
                          # solver's tolerances), so ruling one out never changes the result
PLAYED, LET = ("let_go", False), ("let_go", True)


def placement_groups(pl: dict[str, int], let_go: list[dict[str, int]]) -> tuple[tuple, ...]:
    """The groups best_chip_placement takes a best plan from that this placement is in: played (PLAYED) or let expire
    (LET), and with or without each FT chip ((chip, True / False): each one's gain)."""
    return (("let_go", pl in let_go),) + tuple((c, c in pl) for c in FT_CHIPS)


class PlacementSearch:
    """The placements' plans best_chip_placement reads, solved only as far as they can change its result. The full
    search solves every placement (to FAST_GAP when there are more than SHORTLIST_ALL, else precisely), solves again
    precisely each quick plan not already within GAP_ABS whose bound reaches the best quick plan of a group it's in,
    then takes the best plan of a few groups: played (the pick), let expire (only when it beats the pick by
    EXPIRE_MARGIN), without each FT chip the pick plays (its gain), and with the Wildcard when the pick has none.
    Here a plan is solved only when it could be the best of one of those: no plan of a placement scores more than its
    LP relaxation (plan_weeks' relax, ~0.1 s) or its quick solve's bound, so one below the best plan already found is
    never that group's best. Whether a quick plan would be solved again is worked out from the other plans' bounds the
    same way. The plans returned (run) give best_chip_placement the full search's result; the time saved is in the
    plans never solved. solve(placement, "relax" | "quick" | "precise") -> float | Plan | None."""

    def __init__(self, pls: list[dict[str, int]], let_go: list[dict[str, int]], quick: bool, solve,
                 threads: int = PLACEMENT_THREADS):
        self.pls, self.quick, self.solve, self.threads = pls, quick, solve, threads
        self.keys = [placement_groups(pl, let_go) for pl in pls]
        self.lp: list[float] = []
        self.q: dict[int, Plan | None] = {}       # quick solves (FAST_GAP)
        self.f: dict[int, Plan | None] = {}       # each placement's plan as the full search ends with it
        self.solves = {"relax": 0, "quick": 0, "precise": 0}

    def members(self, k: tuple) -> list[int]:
        return [i for i in range(len(self.pls)) if k in self.keys[i]]

    def bound(self, i: int) -> float:
        """The most i's plan can score: its plan's own score once known, else its quick solve's bound, else its LP's."""
        for d, val in ((self.f, lambda p: p.objective), (self.q, lambda p: p.bound)):
            if i in d:
                return float("-inf") if d[i] is None else val(d[i])
        return self.lp[i]

    def final(self, i: int) -> list[tuple[str, int]]:
        """Settle i's plan if what is known allows (self.f), else the solves that would: [(how, placement)]."""
        if i in self.f:
            return []
        if not self.quick:
            return [("precise", i)]
        if i not in self.q:
            return [("quick", i)]
        p = self.q[i]
        if p is None or p.precise:
            self.f[i] = p
            return []
        wants: list[tuple[str, int]] = []
        for k in self.keys[i]:     # solved again iff its bound reaches the best quick plan of a group it's in
            rivals = [y for y in self.members(k) if y != i]
            if any(self.q.get(y) is not None and self.q[y].objective > p.bound for y in rivals):
                continue
            unknown = [y for y in rivals if y not in self.q and self.lp[y] > p.bound - BOUND_EPS]
            if not unknown:
                return [("precise", i)]
            wants += [("quick", y) for y in unknown]
        if not wants:
            self.f[i] = p
        return wants

    def best(self, k: tuple) -> tuple[int | None, list[tuple[str, int]]]:
        """(group k's best plan, the first one on a tie as max takes it; [] ) once settled, else (None, the solves
        it waits on)."""
        while True:
            mem = self.members(k)
            known = [i for i in mem if i in self.f and self.f[i] is not None]
            top = max(known, key=lambda i: (self.f[i].objective, -i), default=None)
            floor = self.f[top].objective - BOUND_EPS if top is not None else float("-inf")
            open_ = sorted((i for i in mem if i not in self.f and self.bound(i) >= floor), key=lambda i: -self.bound(i))
            if not open_:
                return top, []
            wants: list[tuple[str, int]] = []
            for i in open_:
                w = self.final(i)
                if not w:
                    break             # settled without a solve: look again
                wants += w
            else:
                return None, list(dict.fromkeys(wants))

    def wants(self) -> list[tuple[str, int]]:
        """The solves best_chip_placement's result still waits on (pick_placement, then each FT chip's gain), [] when
        none."""
        played, w = self.best(PLAYED)
        if w:
            return w
        pv = plan_value(self.f[played]) if played is not None else None
        let = None
        if self.members(LET) and (pv is None or max(self.bound(i) for i in self.members(LET))
                                  >= pv + EXPIRE_MARGIN - BOUND_EPS):
            let, w = self.best(LET)
            if w:
                return w
        wins = let is not None and (pv is None or plan_value(self.f[let]) > pv + EXPIRE_MARGIN)
        placed = self.pls[let] if wins else self.pls[played] if played is not None else None
        if placed is None:
            return []
        gone = {c for c in self.pls[played] if c in FT_CHIPS and c not in placed} if wins and played is not None \
            else set()
        out: list[tuple[str, int]] = []
        for c in FT_CHIPS:
            if c in placed:
                out += self.best((c, False))[1]
            elif (c == "Wildcard" or c in gone) and not (played is not None and c in self.pls[played]):
                out += self.best((c, True))[1]
        return list(dict.fromkeys(out))

    def run(self) -> list[tuple[dict[str, int], Plan]]:
        """[(placement, its plan)] for the placements settled, in their order: what best_chip_placement reads."""
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=self.threads) as ex:      # HiGHS runs outside the GIL
            self.lp = [float("inf") if b is None else b for b in ex.map(lambda pl: self.solve(pl, "relax"), self.pls)]
            self.solves["relax"] = len(self.pls)
            while batch := sorted(self.wants(), key=lambda w: -self.bound(w[1]))[:self.threads]:
                for (how, i), p in zip(batch, ex.map(lambda w: self.solve(self.pls[w[1]], w[0]), batch)):
                    self.solves[how] += 1
                    if how == "quick":
                        if p is not None:     # within GAP_ABS of its bound: not solved again
                            p.precise = p.precise or p.bound - p.objective <= GAP_ABS
                        self.q[i] = p
                    else:                     # a precise re-solve that fails keeps the quick plan
                        self.f[i] = p if p is not None or not self.quick else self.q[i]
        return [(self.pls[i], self.f[i]) for i in sorted(self.f) if self.f[i] is not None]


def best_chip_placement(squad: pd.DataFrame, pool: pd.DataFrame, bank: float, free_transfers: int,
                        chips: dict[str, int], next_gw: int, weeks: dict, placements: list[dict[str, int]],
                        free_hit: dict | None = None, let_go: list[dict[str, int]] = (),
                        short: pd.DataFrame | None = None, optional: frozenset = frozenset()
                        ) -> tuple[dict[str, int], dict[str, int], dict[str, dict], dict[str, Plan]] | None:
    """pick_placement over every placement's best plan (plan_weeks, precise, next GW free, a Wildcard that doesn't
    expire kept): each placement's transfers re-solved around its chip weeks, the chips' gains in the plan's
    points; the let_go placements (let_go_placements) solved the same way. Returns (the placement, the chips let
    expire {chip: GW}, {chip: {"gw", "pts", "why"}}: each Free Hit's or Wildcard's gain over the plan against the
    best plan without it (plan_value), played or let expire, {chip: that best plan without it} for the chips
    played). An expiring Wildcard the placement leaves out (let expire, or its weeks went to chips that score more)
    is let expire at its best plan's week. None if none is feasible. Only the plans this reads are solved
    (PlacementSearch: ~half of them for four chips over GW17-19, the same result)."""
    # every chip held but the placement's and the fixed weeks' (one left out of a placement isn't played anywhere)
    held = {**{c: [] for c in chips}, **weeks, **({"Wildcard": []} if "Wildcard" in weeks else {})}
    let_go = [pl for pl in let_go if pl not in placements]
    # a placement's chips are played in their weeks, but an optional one (PLACE_ALL_CHIPS) is only offered there
    forced_of = lambda pl: (lambda f: (f, len(f)) if f else None)(tuple(c for c in pl if c not in optional))
    search = PlacementSearch(placements + let_go, let_go, len(placements) + len(let_go) > SHORTLIST_ALL,
                             lambda pl, how: plan_weeks(squad, pool, bank, free_transfers, chips, next_gw,
                                                        chip_weeks={**held, **pl}, free_hit=free_hit,
                                                        play=forced_of(pl), precise=how == "precise",
                                                        relax=how == "relax", short=short))
    done = search.run()
    log.info("Chip placement search: %d placements, %d solved quickly, %d precisely", len(search.pls),
             search.solves["quick"], search.solves["precise"])
    scored = lambda grp: [(pl, p.objective, plan_value(p)) for pl, p in done if (pl in let_go) == grp]
    picked = pick_placement(scored(False), scored(True))
    if picked is None:
        return None
    placed, gone, _ = picked
    best = lambda rows: max(rows, key=lambda x: x[1].objective, default=None)
    chosen = next(p for pl, p in done if pl == placed)
    played = best([(pl, p) for pl, p in done if pl not in let_go])
    gains, without = {}, {}
    for c in FT_CHIPS:
        if c in optional:    # only offered: no gain or expiry of its own here
            continue
        if c in placed:      # played: against the best plan without it
            alt = best([(pl, p) for pl, p in done if c not in pl])
            if alt is not None:
                gains[c] = {"gw": placed[c], "pts": plan_value(chosen) - plan_value(alt[1]),
                            "why": _move_waits(chosen, alt[1], placed[c]) if c != "Wildcard" else ""}
                without[c] = alt[1]
            continue
        # let expire: the best plan that plays it against the plan chosen (the best full placement's, if it has it)
        alt = played if played is not None and c in played[0] else best([(pl, p) for pl, p in done if c in pl])
        if alt is None or (c != "Wildcard" and c not in gone):
            continue
        gone = {**gone, c: alt[0][c]}
        gains[c] = {"gw": alt[0][c], "pts": plan_value(alt[1]) - plan_value(chosen),
                    "why": _move_waits(alt[1], chosen, alt[0][c]) if c != "Wildcard" else ""}
    return placed, gone, gains, {**without, "_chosen": chosen}


def plan_team(squad: pd.DataFrame, pool: pd.DataFrame, bank: float, free_transfers: int,
              chip_info: dict | None, chip_plan: dict | None, next_gw: int, use_chips: bool = True) -> dict | None:
    """roll_or_use for a team; no chips when use_chips is False (backup-model data). Chips that expire within the
    plan's weeks (expiring_chips) and gain in one of them (expiring_play) are played: every placement, one chip a
    GW up to the expiry (chip_placements), is re-solved with its transfers (best_chip_placement) and the highest
    total's weeks are the plan's, so a planned move never blocks a chip (in a Free Hit week the move waits and
    the free transfer carries over). The Free Hit or the Wildcard may also be let expire (let_go_placements,
    pick_placement: only when that beats playing it by more than EXPIRE_MARGIN on points plus free transfers,
    plan_value); the result then says so ("let_expire": {chip: the GW it would have been played in}), and
    "chip_gain" holds each one's gain over the plan against the best plan without it ({chip: {"gw", "pts",
    "why"}}). A Wildcard the search places is played in its week by every plan (roll_or_use), and "no_wc" is the
    best plan without it. Only then is the plan solved more than once. Other chips keep chip_planner's week (or
    are held), as before; a Wildcard that doesn't expire within the plan is tried next GW and in one later week."""
    have = team_chips(chip_info) if use_chips else {}
    weeks = scheduled_chip_weeks(chip_plan, have, next_gw)
    expiring = expiring_chips(have, sorted(week_columns(squad, next_gw)))
    short = shortlist(squad, pool, list(week_columns(squad, next_gw).values()))   # the same for every solve below
    play = expiring_play(chip_plan, expiring)
    gws = sorted(week_columns(squad, next_gw))
    optional = ({c: [g for g in gws if g <= have[c]] for c in chip_planner.PLANNABLE_CHIPS
                 if c in have and c not in expiring and any(g <= have[c] for g in gws)} if PLACE_ALL_CHIPS else {})
    free_hit = (chip_plan or {}).get("free_hit")
    gone: dict[str, int] = {}
    gains: dict[str, dict] = {}
    without: dict[str, Plan] = {}
    searched = False
    # an expiring chip that gains in no week isn't played (chip_plan_after: "won't gain anything before it expires")
    weeks = {c: g for c, g in weeks.items() if c not in expiring or (play is not None and c in play[0])}
    if play is not None or optional:
        fixed = {c: g for c, g in weeks.items() if c not in expiring and c not in optional and c != "Wildcard"}
        blocked = set().union(*(_gw_set(g) for g in fixed.values()))
        wc_own = "Wildcard" in weeks and "Wildcard" not in expiring     # its own solves, after the search
        chips = {c: have[c] for c in {*fixed, *(play[0] if play else ()), *optional, *(["Wildcard"] if wc_own else [])}}
        best = best_chip_placement(squad, pool, bank, free_transfers, chips, next_gw,
                                   {**fixed, **({"Wildcard": weeks["Wildcard"]} if wc_own else {})},
                                   with_optional(chip_placements(expiring, play, blocked, chip_plan) if play else [{}],
                                                 optional, blocked, chip_plan), free_hit,
                                   with_optional(let_go_placements(expiring, play, blocked, chip_plan) if play else [],
                                                 optional, blocked, chip_plan), short, frozenset(optional))
        if best is not None:
            placed, gone, gains, without = best
            weeks = {c: g for c, g in weeks.items() if c not in expiring and c not in optional} | placed
            forced = {c: g for c, g in placed.items() if c not in optional}
            play = (tuple(forced), len(forced)) if forced else None
            searched = True
        else:
            play = None
    if "Wildcard" in weeks and not (searched and "Wildcard" in expiring):
        blocked = {g for c, g in weeks.items() if c != "Wildcard"}
        later = wildcard_later_week(squad, pool, bank, next_gw, have["Wildcard"], blocked, chip_plan)
        weeks["Wildcard"] = weeks["Wildcard"] + ([later] if later is not None else [])
    # a Wildcard the search places next GW: its plan is the Wildcard plan (the same model), not solved again
    given = {"wildcard": without["_chosen"]} if weeks.get("Wildcard") == int(next_gw) and "_chosen" in without else None
    result = roll_or_use(squad, pool, bank, free_transfers, {c: have[c] for c in weeks}, next_gw, chip_weeks=weeks,
                         free_hit=free_hit, play=play, given=given, short=short)
    if result is not None:
        result.update({k: v for k, v in (("let_expire", gone), ("chip_gain", gains)) if v})
        if "Wildcard" in without:
            result["no_wc"] = without["Wildcard"]
    return result


def best_plan(result: dict | None) -> Plan | None:
    """The plan roll_or_use calls for (None without a result)."""
    return (result or {}).get((result or {}).get("call"))


def plan_squad_at(plan: Plan | None, gw: int, squad: pd.DataFrame, pool: pd.DataFrame,
                  bank: float) -> tuple[pd.DataFrame, float]:
    """(the plan's squad in GW gw, after that week's transfers, and the bank then): today's squad and
    bank without a plan. A player the plan buys sells at his price (tm.apply_moves)."""
    bank = float(bank)
    if plan is None:
        return squad, bank
    pool_all = pd.concat([squad, pool], ignore_index=True).drop_duplicates("player_id")
    price = pool_all.set_index("player_id")["price"].astype(float)
    for w in plan.weeks:
        if w.gw > int(gw):
            break
        if not w.moves:
            continue
        sell = squad.set_index("player_id")["sell_price" if "sell_price" in squad.columns else "price"].astype(float)
        bank += sum(sell[o] for o, _ in w.moves) - sum(price[i] for _, i in w.moves)
        squad = tm.apply_moves(squad, pool_all, [{"out_id": o, "in_id": i} for o, i in w.moves])
    return squad, round(bank, 1)


def playing_xi(plan: Plan | None, squad: pd.DataFrame, pool: pd.DataFrame, bank: float,
               free_hit: chip_planner.FreeHitPick | None = None) -> tuple[dict | None, str]:
    """(the XI pick of the squad that plays the plan's first GW, its name) when the plan plays the Free Hit or the
    Wildcard then: the Free Hit list (free_hit: the pick Chips lists, its captain and vice by tm.set_xi) or the plan's
    Wildcard squad (plan_squad_at, tm.pick_xi: Home's captain rule). (None, '') otherwise: your squad plays. Home's
    captain card and the AI Analyst (batch 1, A2-03)."""
    if plan is None or plan.first.chip not in ("Free Hit", "Wildcard"):
        return None, ""
    if plan.first.chip == "Free Hit":
        ok = free_hit is not None and not free_hit.squad.empty
        return (tm.set_xi(free_hit.xi, free_hit.bench, "_p"), "Free Hit squad") if ok else (None, "")
    sq, _ = plan_squad_at(plan, plan.first.gw, squad, pool, bank)
    return tm.pick_xi(sq), "Wildcard squad"


def free_hit_squad_at(plan: Plan | None, gw: int, squad: pd.DataFrame, pool: pd.DataFrame,
                      bank: float) -> tuple[pd.DataFrame, float]:
    """(the squad a Free Hit in GW gw is measured against, and the bank then): the plan's squad going into that
    GW, before that week's transfers, which a Free Hit replaces (a Free Hit week the plan plays has none). For
    next GW it's your squad as it stands, so Use Chips' "your XI" is the header's projection
    (chip_planner.xi_projection: best lineup, captain twice)."""
    return plan_squad_at(plan, int(gw) - 1, squad, pool, bank)


def chip_basis_text(chip_plan: dict | None) -> str:
    """The squad the chip figures are worked out with, in words."""
    return "with the plan's squad" if (chip_plan or {}).get("basis") == "plan" else "with today's squad"


def _values_on_plan(chip_plan: dict, plan: Plan, squad: pd.DataFrame, pool: pd.DataFrame,
                    bank: float, next_gw: int) -> dict:
    """chip_plan's values with each GW the plan covers worked out on the plan's squad that GW
    (chip_planner.gw_chip_values, the formula the schedule uses) and the plan's captain (next GW's
    by Cap EV, as on Home); the Free Hit against the squad going into that GW (free_hit_squad_at);
    later GWs as they were."""
    values = {c: dict(v) for c, v in (chip_plan.get("values") or {}).items()}
    week_of = {w.gw: w for w in plan.weeks}
    for gw in sorted({g for v in values.values() for g in v} & set(week_of)):
        best = values.get("Free Hit", {}).get(gw, {}).get("best")
        if best is None:
            continue
        sq, _ = plan_squad_at(plan, gw, squad, pool, bank)
        week = chip_planner.gw_chip_values(sq, gw, next_gw, best, week_of[gw].captain)
        if week_of[gw].moves:      # a Free Hit replaces that week's transfers
            fh_sq, _ = free_hit_squad_at(plan, gw, squad, pool, bank)
            week["Free Hit"] = chip_planner.gw_chip_values(fh_sq, gw, next_gw, best)["Free Hit"]
        for c in values:
            if gw in values[c]:
                values[c][gw] = week[c]
    return values


def chip_plan_after(chip_plan: dict | None, result: dict | None, squad: pd.DataFrame | None = None,
                    pool: pd.DataFrame | None = None, bank: float = 0.0) -> dict | None:
    """chip_planner's schedule as roll_or_use's called plan plays it: each chip the plan plays is in the plan's
    week (an expiring chip's week is the plan's choice, plan_team), chips it holds inside its weeks become held
    (an expiring one marked no_gain when no week before its expiry gains from it, or let_expire {"gw", "gain"}
    when plan_team let it expire: its gain that week doesn't cover its cost; a Free Hit played or let expire also
    carries its gain over the plan, plan_gain {"pts", "why", "gws"}, in let_expire's "plan"), weeks after the plan's
    horizon stay as scheduled, a Wildcard it plays is added (its gain: the plan's total over the best plan
    without it), and this_gw is the plan's chip next GW. Given today's squad, pool and bank, every chip figure
    in the plan's weeks is restated with the plan's squad ("basis": "plan")."""
    plan = best_plan(result)
    if not chip_plan or plan is None:
        return chip_plan
    wc = wildcard_week(plan)
    last = plan.weeks[-1].gw
    played = {w.chip: w.gw for w in plan.weeks if w.chip}     # an expiring chip's week is the plan's (plan_team)
    expiring = expiring_chips({r["chip"]: int(r.get("expires_gw") or 38) for r in chip_plan.get("plan", [])},
                              [w.gw for w in plan.weeks])
    extra = {}
    if squad is not None and pool is not None:
        extra = {"values": _values_on_plan(chip_plan, plan, squad, pool, bank, plan.first.gw), "basis": "plan"}

    values = extra.get("values") or chip_plan.get("values") or {}
    gone = (result or {}).get("let_expire") or {}          # plan_team: the Free Hit let expire, and its week
    # plan_team: the Free Hit's gain over the plan against the best plan without it
    over = {c: {"pts": float(g["pts"]), "why": g.get("why", ""), "gws": len(plan.weeks)}
            for c, g in ((result or {}).get("chip_gain") or {}).items()}

    def restate(r: dict) -> dict:
        week = values.get(r["chip"], {}).get(r.get("gw"))
        return {**r, "gain": week["gain"], "detail": week["detail"]} if week else r

    def row(r: dict) -> dict:
        c = r["chip"]
        if c in played:
            return restate({**r, "gw": played[c], **({"plan_gain": over[c]} if c in over else {})})
        if c in gone:               # let expire: its gain that week, on the plan's squad, doesn't cover its cost
            gain = float((values.get(c, {}).get(gone[c]) or {}).get("gain", 0.0))
            let = {"gw": gone[c], "gain": gain, **({"plan": over[c]} if c in over else {})}
            return {**r, "gw": None, "hold_value": 0.0,
                    **({"let_expire": let} if round(gain, 1) > 0 else {"no_gain": True})}
        if c in expiring:           # not played before it expires: it gains nowhere, or more chips than weeks
            return {**r, "gw": None, "hold_value": 0.0,
                    "no_gain": not gains_before_expiry(chip_plan, c, expiring[c])}
        if r.get("gw") and r["gw"] <= last and c in plan.chips_held:
            return {**r, "gw": None, "hold_value": plan.chips_held[c]}
        return restate(r)

    rows = [row(r) for r in chip_plan.get("plan", [])]
    if wc:
        rows.append({"chip": "Wildcard", "gw": wc, "gain": wildcard_gain(result), "detail": "rebuild the squad",
                     "hold_value": 0.0, **({"plan_gain": over["Wildcard"]} if "Wildcard" in over else {})})
    elif "Wildcard" in gone:    # plan_team: an expiring Wildcard not played, and its best plan's week
        rows.append({"chip": "Wildcard", "gw": None, "hold_value": 0.0,
                     "let_expire": {"gw": gone["Wildcard"], **({"plan": over["Wildcard"]} if "Wildcard" in over else {})}})
    rows.sort(key=lambda r: (r["gw"] is None, r["gw"] or 0))
    this_gw = next((r for r in rows if r["gw"] == plan.first.gw), None)
    return {**chip_plan, **extra, "plan": rows, "this_gw": this_gw}


def plan_gain_text(g: dict) -> str:
    """An expiring Free Hit's or Wildcard's gain over the whole plan against the best plan without it
    (chip_plan_after's "plan_gain"), in words: '+0.6 over 6 GWs (the GW17 move waits a week)'. On Chips, Home (its
    lead) and for the analyst (first)."""
    return "".join(plan_gain_parts(g))


def plan_gain_parts(g: dict) -> tuple[str, str]:
    """plan_gain_text in two: the figure ('+0.6 over 6 GWs') and why (' (the GW17 move waits a week)', or '')."""
    return f"{ui_html.signed(g['pts'])} over {g['gws']} GWs", (f" ({g['why']})" if g.get("why") else "")


def let_expire_text(let: dict) -> str:
    """Why a chip is let expire (chip_plan_after's "let_expire"), in words: on Chips, Home and for the analyst. A
    Wildcard has no one-week gain: its best plan against the plan without it."""
    if "gain" not in let:
        return (f"its best week, GW{let['gw']}, " + (f"scores {plan_gain_text(let['plan'])} against not playing it"
                                                     if let.get("plan") else "doesn't beat the plan without it"))
    return (f"+{let['gain']:.1f} in GW{let['gw']} doesn't cover the free transfer it costs"
            + (f": {plan_gain_text(let['plan'])}" if let.get("plan") else ""))


def not_played_text(r: dict, rows: list[dict], expires: int | None) -> str:
    """An expiring chip the plan doesn't play (a chip_plan_after row), in words Chips and the AI Analyst share: 'still
    yours until it expires after GW19. The plan doesn't play it, because every week before then has a better chip (WC
    GW17, TC GW18, BB GW19).' (the AI read 'let it expire' as 'has expired', batch 3); a chip let expire or gaining
    nothing says why. rows: the plan's chip rows, for the weeks the other chips take."""
    if r.get("let_expire"):
        why = let_expire_text(r["let_expire"])
    elif r.get("no_gain"):
        why = "it won't gain anything before then"
    else:
        better = [f"{CHIP_SHORT.get(x['chip'], x['chip'])} GW{x['gw']}" for x in rows
                  if x.get("gw") and (expires is None or int(x["gw"]) <= int(expires))]
        why = (f"every week before then has a better chip ({', '.join(better)})" if better
               else "no week before then has room for it")
    return f"still yours until it expires after GW{expires}. The plan doesn't play it, because {why}."


def chip_calls(result: dict | None, chip_plan: dict | None, have: dict[str, int]) -> list[dict]:
    """One row per chip you have: {"chip", "call" ("Play GWx", "Hold" or "Let it expire"), "reason"}, from
    chip_planner's schedule as the plan plays it (chip_plan_after: its figures on the plan's squad)."""
    by_chip = {r["chip"]: r for r in (chip_plan or {}).get("plan", [])}
    rows = []
    for c in CHIPS:
        if c not in have:
            continue
        if c == "Wildcard":
            call, reason = wildcard_call(result, have[c])
        else:
            r = by_chip.get(c, {})
            if r.get("gw"):
                gain = float(r.get("gain", 0.0))
                call = f"Play GW{r['gw']}"
                reason = (f"+{gain:.1f} pts" + (f" ({r['detail']})" if r.get("detail") and c == "Free Hit" else "")
                          + (f" · {plan_gain_text(r['plan_gain'])}" if r.get("plan_gain") else ""))
            elif r.get("let_expire"):
                call, reason = "Let it expire", let_expire_text(r["let_expire"])
            elif r.get("hold_value"):
                call, reason = "Hold", f"No week beats +{r['hold_value']:.1f}, what it typically gains later in the half"
            elif r.get("no_gain"):     # an expiring chip is let expire, never held: it can't be kept
                call, reason = "Let it expire", f"Won't gain anything before it expires after GW{r['expires_gw']}"
            elif r.get("expires_gw"):
                call = "Let it expire"
                reason = not_played_text(r, list(by_chip.values()), r["expires_gw"])
                reason = reason[0].upper() + reason[1:]
            else:
                call, reason = "Hold", "Not in the plan's weeks"
        rows.append({"chip": c, "call": call, "reason": reason})
    return rows


def wildcard_week(plan: Plan | None) -> int | None:
    """The GW a plan plays the Wildcard, or None."""
    return next((w.gw for w in plan.weeks if w.chip == "Wildcard"), None) if plan else None


def wildcard_gain(result: dict | None) -> float:
    """Points the called plan's Wildcard adds over the 6 GWs: its total less the plan without it."""
    plan, no_wc = best_plan(result), (result or {}).get("no_wc")
    return round(plan.total - no_wc.total, 1) if plan is not None and no_wc is not None else 0.0


def wildcard_call(result: dict | None, expiry: int) -> tuple[str, str]:
    """("Play GWx" or "Hold", why): the called plan's Wildcard week, else the best Wildcard plan tried
    (next GW or the later week) against the plan without it."""
    result = result or {}
    plan, no_wc = best_plan(result), result.get("no_wc")
    over = (result.get("chip_gain") or {}).get("Wildcard")     # plan_team: an expiring Wildcard's plan figure
    if plan is not None and over is not None:
        g = {**over, "gws": len(plan.weeks)}
        if "Wildcard" in (result.get("let_expire") or {}):
            return "Let it expire", let_expire_text({"gw": over["gw"], "plan": g})
        return f"Play GW{over['gw']}", f"{plan_gain_text(g)} against not playing it before it expires after GW{expiry}"
    if plan is None or no_wc is None:
        return "Hold", "Planned on Transfers"
    n = len(plan.weeks)
    keep = (f"; keeping it counts as +{chip_planner.WILDCARD_HOLD_VALUE:g}"
            if _hold_value("Wildcard", expiry, plan.weeks[-1].gw, plan.first.gw) else "")
    if (gw := wildcard_week(plan)) is not None:
        return f"Play GW{gw}", f"Wildcard GW{gw}: {plan.total:.1f} pts over {n} GWs vs {no_wc.total:.1f} keeping it{keep}"
    tried = [p for p in (result.get("wildcard"), result.get("wc_later")) if p is not None]
    if not tried:
        return "Hold", "No week for it in the planned GWs (each other GW has a chip)"
    best = max(tried, key=lambda p: p.objective)
    return "Hold", (f"Best Wildcard week GW{wildcard_week(best)}: {best.total:.1f} pts over {n} GWs vs "
                    f"{no_wc.total:.1f} keeping it{keep}")


def bench_upgrades(squad: pd.DataFrame, pool: pd.DataFrame, bank: float, col: str, n: int = 3) -> list[dict]:
    """The best single moves that add bench points in one GW (for a Bench Boost week): a bench player
    out, the best player of his position in, affordable with his selling price + bank, club limit kept."""
    xi, _ = tm.lineup(squad, col)
    bench = squad[~squad["player_id"].isin(xi["player_id"])]
    clubs = squad["team_name"].value_counts()
    others = pool[~pool["player_id"].isin(squad["player_id"])]
    pts = lambda df: pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    rows = []
    for _, b in bench.iterrows():
        sell = float(b.get("sell_price", b["price"]))
        cand = others[(others["position"] == b["position"]) & (others["price"] <= float(bank) + sell + 1e-9)]
        room = cand["team_name"].map(lambda t: clubs.get(t, 0) - (t == b["team_name"])) < tm.MAX_PER_CLUB
        cand = cand[room].assign(_p=pts)
        if cand.empty:
            continue
        best = cand.loc[cand["_p"].idxmax()]
        gain = float(best["_p"]) - float(pts(bench.loc[[b.name]]).iloc[0])
        if gain > 0:
            rows.append({"out_id": b["player_id"], "in_id": best["player_id"], "gain": round(gain, 2),
                         "cost": round(float(best["price"]) - sell, 1)})
    return sorted(rows, key=lambda r: -r["gain"])[:n]


def first_week_line(result: dict, names: dict) -> str:
    """Next GW in one line, from the called plan: its moves, the Wildcard, the Free Hit (and the week its next
    permanent move waits for: no moves in a Free Hit week, the free transfer kept) or a roll."""
    plan = best_plan(result)
    w = plan.first
    if w.chip == "Wildcard":
        return f"Play the Wildcard: {len(w.moves)} change{'s' if len(w.moves) != 1 else ''}"     # the card links the plan
    if w.chip == "Free Hit":
        later = next((x for x in plan.weeks[1:] if x.moves and x.chip not in tm.CHIP_WEEKS), None)
        kept = tm.kept_text(w.free_transfers)
        then = (f". Planned move{'s' if len(later.moves) != 1 else ''} in GW{later.gw}: {_moves_text(later, names)} "
                f"({kept}{'; ' + hit_text(later) if later.hit else ''})" if later is not None else f"; {kept}")
        return f"Play the Free Hit (your squad comes back the GW after){then}"
    if not w.moves:
        return f"No moves in GW{w.gw} (roll)"
    return f"GW{w.gw}: {_moves_text(w, names)}" + (f" ({hit_text(w)})." if w.hit else ".")


def hit_text(week: Week) -> str:
    """'7 moves with 5 free transfers: −8 hit' for a week whose moves are more than its free transfers, else ''.
    Wherever a week's moves are listed: Home's and Transfers' cards, and the AI Analyst's calls."""
    if not week.hit:
        return ""
    n, ft = len(week.moves), week.free_transfers
    return (f"{n} move{'s' if n != 1 else ''} with {ft} free transfer{'s' if ft != 1 else ''}: "
            f"\u2212{week.hit} hit")


def _moves_text(week: Week, names: dict) -> str:
    return ", ".join(f"{names.get(o, o)} \u2192 {names.get(i, i)}" for o, i in week.moves)


def week_rows(plan: Plan, names: dict) -> list[dict]:
    """One row per GW for a table: chip, moves (or roll), free transfers banked, hit, points, captain."""
    rows = []
    for w in plan.weeks:
        if w.chip == "Free Hit":
            moves = "Free Hit squad (your squad comes back the GW after)"
        else:
            moves = _moves_text(w, names) or "Roll"
        rows.append({"GW": w.gw, "Chip": w.chip or "", "Moves": moves, "Free transfers": w.free_transfers,
                     "Hit": f"\u2212{w.hit}" if w.hit else "", "Points": round(w.points, 1),
                     "Captain": names.get(w.captain, "") if w.captain is not None else ""})
    return rows


def near_tie(result: dict | None) -> float | None:
    """The called plan's total less the other's (use vs roll) when they are within NEAR_TIE_PTS over
    the horizon, else None. Display only: the plan shown stays the planner's pick."""
    result = result or {}
    use, roll, call = result.get("use"), result.get("roll"), result.get("call")
    if call not in ("use", "roll") or use is None or roll is None or abs(use.total - roll.total) >= NEAR_TIE_PTS:
        return None
    return (use.total - roll.total) if call == "use" else (roll.total - use.total)


def call_margin(result: dict | None) -> tuple[str, float, bool] | None:
    """(the alternative, in words; how far the called plan is ahead of it over the horizon; whether
    that is on points): use vs roll, a Wildcard now vs the best plan without it. On the plans' points,
    or, when the called plan scores fewer points, on the planner's objective (points plus what a plan
    keeps: free transfers, chips). None for a near tie (the close-call line says it) or without an
    alternative."""
    result = result or {}
    call = result.get("call")
    called = best_plan(result)
    over = (result.get("chip_gain") or {}).get("Wildcard")
    if call == "wildcard" and over is not None:    # an expiring Wildcard: its plan figure, as on Chips and Home's chip card
        return ("not playing the Wildcard", round(float(over["pts"]), 2), False) if round(float(over["pts"]), 1) > 0 \
            else None
    other, words = {"use": (result.get("roll"), "rolling"),
                    "roll": (result.get("use"), "using a transfer now"),
                    "wildcard": (result.get("no_wc"), "keeping the Wildcard")}.get(call, (None, ""))
    if called is None or other is None or other is called or near_tie(result) is not None:
        return None
    gap = called.total - other.total
    on_points = gap > 0
    gap = gap if on_points else called.objective - other.objective
    return (words, round(gap, 2), on_points) if round(gap, 1) > 0 else None   # level: no "beats" line


def transfer_call(result: dict, free_transfers: int, names: dict) -> tuple[str, list[str]]:
    """(call, reasons) from roll_or_use: the plan's totals side by side, e.g. 'Use now: 333.7 pts over
    6 GWs · Roll and make 2 next GW: 332.3 pts'. names: {player_id: short name}."""
    use, roll, wc = result.get("use"), result.get("roll"), result.get("wildcard")
    plan = best_plan(result)
    n = len(plan.weeks)
    parts = {}
    if use is not None:
        hit = f" (\u2212{use.first.hit} hit)" if use.first.hit else ""
        parts["use"] = f"Use now{hit}: {use.total:.1f} pts over {n} GWs"
    if roll is not None:
        after = roll.weeks[1] if len(roll.weeks) > 1 else None
        k = len(after.moves) if after is not None else 0
        later = (f", then {k} move{'s' if k != 1 else ''} in GW{after.gw}"
                 + (f" (\u2212{after.hit} hit)" if after.hit else "") if k else "")
        parts["roll"] = f"Roll{later}: {roll.total:.1f} pts over {n} GWs"
    if wc is not None:
        parts["wildcard"] = f"Wildcard now: {wc.total:.1f} pts over {n} GWs"
    call = result["call"]
    hit, margin = result.get("hit"), float(result.get("margin", HIT_MARGIN))
    if result.get("hit_close") and hit is not None and hit is not use:
        parts["hit"] = f"With a \u2212{hit.first.hit} hit: {hit.total:.1f} pts over {n} GWs"
    line = " \u00b7 ".join([parts[call]] + [v for k, v in parts.items() if k != call])
    reasons = [line]
    if (m := call_margin(result)) is not None:
        words, gap, on_points = m
        keeps = ("" if on_points else ", counting 1 pt per free transfer left at the end" if call == "wildcard"
                 else ", counting the free transfers and chips it keeps for later")
        reasons.insert(0, f"Beats {words} by {gap:.1f} pts over {n} GWs{keeps}.")
    if plan.first.moves and call != "wildcard":
        reasons.append(f"GW{plan.first.gw}: {_moves_text(plan.first, names)}"
                       + (f" ({hit_text(plan.first)})." if plan.first.hit else "."))
    if call != "wildcard" and (gw := wildcard_week(plan)) is not None:
        reasons.append(f"The plan plays the Wildcard in GW{gw}.")
    label = {"use": "USE NOW", "wildcard": "WILDCARD WEEK"}.get(call, "ROLL" if free_transfers > 0 else "NO FREE TRANSFERS")
    if result.get("hit_close") and hit is not None:
        gain = hit.objective - plan.objective
        reasons.append(f"Close: the \u2212{hit.first.hit} hit gains {gain:.1f} pts, under the {margin:g} pts a hit must gain.")
    elif call == "use" and plan.first.hit and margin > 0:
        reasons.append(f"The \u2212{plan.first.hit} hit clears the {margin:g} pts a hit must gain.")
    if (gap := near_tie(result)) is not None:
        side = "using now" if call == "use" else "rolling"
        minus = "\u2212"
        diff = ("Level on points" if round(abs(gap), 1) == 0
                else f"{'+' if gap > 0 else minus}{abs(gap):.1f} pts for {side}")
        label = CLOSE_CALL_LABEL
        reasons.append(f"{diff} over {n} GWs: closer than the projections can tell apart, so either is "
                       "fine. The plan shown is the planner's pick.")
    elif result.get("close") and call != "wildcard":
        # (a quick check's wording went in batch 4, audit A14-12: the app's one caller, plan_team, always solves precisely)
        label = "BORDERLINE"
        reasons.append("The plans are within the planner's precision: your call.")
    return label, reasons
