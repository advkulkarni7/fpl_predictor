"""Multi-week planner: transfers, rolls, hits and chips for the next GWs, planned together.

One integer programme (PuLP with the HiGHS solver: PuLP's CBC hangs on it) over a shortlist, in the
style of the multi-period model in sertalpbilal/FPL-Optimization-Tools. Each week it decides the
transfers (0 = roll), any hits and at most one chip; free transfers bank +1 a week up to 5, a Wildcard or Free Hit week keeps them without
the +1, and every paid transfer costs 4. Budgets use selling prices plus the bank; the squad is
2/5/5/3 with at most 3 per club; every week scores its best XI with the captain counted twice.

  Free Hit        that week scores the best Free Hit XI (chip_planner's exact solver, today's money);
                  the permanent squad is unchanged that week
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
  plan_team(...)         roll_or_use for a team's chip status and chip_planner's chip weeks
  transfer_call(...)     the call and its reasons, both totals side by side
  week_rows(...)         a plan as table rows; chip_plan_after(...): the chip schedule as the plan plays it
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import pandas as pd

import chip_planner
import transfer_maths as tm

log = logging.getLogger(__name__)

HORIZON = 6               # GWs planned together (the data has 8 proj_gw weeks)
SHORTLIST_PER_POS = 5     # best players per position you don't own, by points over the horizon
SHORTLIST_CHEAP = 1       # plus the cheapest one per position who scores (a downgrade that funds upgrades)
BENCH_WEIGHT = 0.1        # bench points outside Bench Boost weeks: the season replay's squad rule
FT_END_VALUE = 1.0        # points per free transfer left after the horizon: the best of 0 / 1 / 2 in the replay (MODEL_CHECK.md)
WC_HOLD_VALUE = 8.0       # keeping the Wildcard: the replay's Wildcard threshold (set in advance)
TIME_LIMIT_S = 20.0       # per solve, a safety net: team 5558831's solves take ~5-7 s each to GAP_ABS; at
                          # the limit the best plan found so far is used (logged, and a close call if the
                          # solver can't rule out the other plan)
GAP_ABS = 0.2             # stop within 0.2 pts of the best plan: the roll / use call compares two plans'
                          # totals, so each must be nearly exact (a 0.5% gap left ~2 pts, more than many calls)
FAST_GAP = 0.005          # the first, fast solve: within 0.5%; solved again to GAP_ABS only when the
                          # plans' bounds can't settle the call (1% and 2% were no faster)
SPECULATE_FREE = True     # solve the no-hit "free" plan with the others, not after them (wall ~7.4 -> 5.2 s)
HIT_MARGIN = 2.0          # points over the horizon a plan with a hit next GW must gain over the best plan
                          # without one. Replay (MODEL_CHECK.md): 2 ties with 0 and beats 4 and 6, none clearly
                          # helps; 2 stops the closest hits without costing points
CHIPS = ("Wildcard", "Free Hit", "Bench Boost", "Triple Captain")
SQUAD_QUOTA = {"Goalkeeper": 2, "Defender": 5, "Midfielder": 5, "Forward": 3}
XI_LIMITS = {"Goalkeeper": (1, 1), "Defender": (3, 5), "Midfielder": (2, 5), "Forward": (1, 3)}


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
    captain_pts: float = 0.0              # the captain's points (what a Triple Captain adds)
    bench_pts: float = 0.0                # the permanent squad's bench points (what a Bench Boost adds)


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


def _hold_value(chip: str, expiry: int, last_gw: int, next_gw: int) -> float:
    """What keeping a chip is worth: 0 if it expires inside the horizon (it's lost). The Wildcard is
    only ever tried for next GW, so keeping it is worth WC_HOLD_VALUE while it can still be played after
    next GW (else a Wildcard expiring inside the horizon would be played at any gain)."""
    if chip == "Wildcard":
        return WC_HOLD_VALUE if expiry > next_gw else 0.0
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
               chip_weeks: dict[str, int] | None = None, precise: bool = True) -> Plan | None:
    """The best plan for the next `horizon` GWs. chips: {chip: last GW it can be played} for the chips
    you have; chip_weeks: {chip: the one GW it may be played} (play it then or hold it; a GW outside
    the horizon holds it). week1: None (free), "use" (at least one transfer next GW), "free" (at
    least one, no hit), "roll" (none) or "wildcard" (the Wildcard next GW). precise: stop within
    GAP_ABS points of the best plan, else within FAST_GAP (the plan's bound says how far it can be).
    None if HiGHS is missing or no plan is feasible."""
    try:
        import pulp
        gaps = {"gapRel": 0.0, "gapAbs": GAP_ABS} if precise else {"gapRel": FAST_GAP, "gapAbs": GAP_ABS}
        solver = pulp.HiGHS(msg=False, timeLimit=time_limit, threads=1, **gaps)
        if not solver.available():
            raise ImportError("highspy")
    except ImportError as exc:
        # CBC (PuLP's bundled solver) hangs on this model past 2 GWs, so it isn't a fallback
        log.warning("Planner: HiGHS isn't available (%s)", exc)
        return None
    t0 = time.time()
    wk = week_columns(squad, next_gw, horizon)
    gws = sorted(wk)
    sl = shortlist(squad, pool, list(wk.values())).reset_index(drop=True)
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
    owned_per_club = sl.loc[sl["_owned"].astype(bool), "team_name"].value_counts().to_dict()
    have = {c: int(e) for c, e in chips.items() if c in CHIPS}
    can = {c: [t for t in T if gws[t] <= have[c]] for c in have}
    for c, g in (chip_weeks or {}).items():
        if c in can:
            can[c] = [t for t in can[c] if gws[t] == g]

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
    fh_total = ({t: chip_planner.free_hit_pick(pd.concat([squad, pool], ignore_index=True), gws[t], next_gw,
                                                chip_planner.free_hit_budget(squad, bank))[1] for t in can["Free Hit"]}
                if "Free Hit" in chip else {})
    x3 = pulp.LpVariable.dicts("x3", (P, T), cat=B) if "Triple Captain" in chip else None
    bbx = pulp.LpVariable.dicts("bb", (P, T), cat=B) if "Bench Boost" in chip else None
    ft = pulp.LpVariable.dicts("ft", range(len(gws) + 1), lowBound=0, upBound=tm.MAX_FREE_TRANSFERS, cat="Integer")
    # Bounded integers: CBC 2.10's feasibility pump can loop on unbounded ones.
    u = pulp.LpVariable.dicts("u", T, lowBound=0, upBound=tm.MAX_FREE_TRANSFERS, cat="Integer")  # free ones used
    e = pulp.LpVariable.dicts("e", T, lowBound=0, upBound=15, cat="Integer")       # paid transfers (-4 each)
    w = pulp.LpVariable.dicts("w", T, lowBound=0, upBound=15, cat="Integer")       # Wildcard transfers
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
        m += w[t] <= 15 * wc
        m += e[t] <= 15 * (1 - wc)                          # no hits in a Wildcard week
        if isinstance(fh, pulp.LpVariable):
            m += n_in <= 15 * (1 - fh)                      # Free Hit week: permanent squad unchanged
        m += ft[t + 1] <= ft[t] - u[t] + 1 - wc - fh        # +1 a week, none in WC / FH weeks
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
    if week1 == "wildcard":
        m += use("Wildcard", 0) == 1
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
                   + fh_total.get(t, 0.0) * use("Free Hit", t) for t in T}
    m += (pulp.lpSum(week_pts.values())
          + BENCH_WEIGHT * pulp.lpSum(pts[t][i] * (bq[i][t] if bq is not None else s[i][t] - lin[i][t]
                                                   - (bbx[i][t] if bbx is not None else 0))
                                       for i in P for t in T)
          - tm.HIT * pulp.lpSum(e.values())
          + pulp.lpSum(hold[c] * (1 - pulp.lpSum(chip[c].values())) for c in chip)
          + ft_end_value * ft[len(gws)])
    m.solve(solver)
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
        total += p - hit
        xi = [i for i in P if on(lin[i][t])]
        c = next((i for i in P if on(cap[i][t])), None)
        weeks.append(Week(gw=gws[t], chip=used, moves=moves, free_transfers=int(round(val(ft[t]))), hit=hit,
                          points=round(p, 2), xi=[ids[i] for i in xi], captain=ids[c] if c is not None else None,
                          squad=[ids[i] for i in played], captain_pts=round(pts[t][c], 2) if c is not None else 0.0,
                          bench_pts=round(sum(pts[t][i] for i in played if i not in xi), 2) if xi else 0.0))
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
    plan can score at most that bound less the margin ("hit?", no plan)."""
    use, free = plans.get("use"), plans.get("free")
    out = [(k, p.objective, p.bound) for k in ("roll", "wildcard") if (p := plans.get(k)) is not None]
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
    order = {"roll": 0, "free": 1, "wildcard": 2, "use": 3}
    cands = _candidates(plans, margin)
    win = max((c for c in cands if c[0] != "hit?"), key=lambda c: (c[1], -order[c[0]]))
    rivals = {("use" if k == "hit?" else k) for k, _, b in cands if k != win[0] and b >= win[1]}
    return win[0], not rivals, (rivals | {win[0]}) if rivals else set()


def roll_or_use(squad: pd.DataFrame, pool: pd.DataFrame, bank: float, free_transfers: int,
                chips: dict[str, int], next_gw: int, chip_weeks: dict[str, int] | None = None,
                hit_margin: float | None = None, precise: bool = True, **kw) -> dict | None:
    """The roll-or-use call from the best plans of each kind: "use" (a transfer next GW), "roll" (none),
    "wildcard" (the Wildcard next GW, only if chip_weeks puts it there) and, when the best use plan
    takes a hit, "free" (transfers next GW without a hit). A plan with a hit next GW must beat the best
    plan without one by hit_margin points (HIT_MARGIN); else the call goes to the best plan without a
    hit and hit_close says the hit was close.

    Every plan is solved fast first (FAST_GAP). If the plans' bounds can't settle the call, the plans
    that could change it are solved again to GAP_ABS (precise=True; with precise=False the call is
    left unsettled: "close"). Returns {"use": the use plan shown (the called one if the call is
    use), "roll", "wildcard", "hit": the best plan with a hit next GW or None, "call": "use" / "roll"
    / "wildcard", "close", "precise": whether a precise solve settled or tried to, "hit_close",
    "margin", "resolved": the keys solved again, "seconds"}; None if nothing could be planned. With
    the Free Hit scheduled next GW there is no use plan (no transfers in a Free Hit week)."""
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time()
    margin = HIT_MARGIN if hit_margin is None else float(hit_margin)
    weeks = dict(chip_weeks or {})
    wc_now = weeks.get("Wildcard") == int(next_gw) and "Wildcard" in chips
    held_wc = {**weeks, "Wildcard": 0} if wc_now else weeks      # GW 0: held over the horizon
    fh_now = weeks.get("Free Hit") == int(next_gw) and "Free Hit" in chips
    week_chips = ({} if fh_now else {"use": held_wc, "free": held_wc}) | {"roll": held_wc} \
        | ({"wildcard": weeks} if wc_now else {})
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

    plans: dict = {}
    solve({k for k in week_chips if k != "free" or SPECULATE_FREE and int(free_transfers) >= 1}, False)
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
    use, free = found.get("use"), found.get("free")
    hit = use if use is not None and use.first.hit else None
    no_hit_use = free if free is not None else (use if hit is None else None)
    called = found[key]
    return {"use": called if key in ("use", "free") else (no_hit_use or use), "roll": found.get("roll"),
            "wildcard": found.get("wildcard"), "hit": hit, "call": "use" if key in ("use", "free") else key,
            "close": not settled, "precise": precise, "margin": margin,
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


def scheduled_chip_weeks(chip_plan: dict | None, chips: dict[str, int], next_gw: int) -> dict[str, int]:
    """{chip: the one GW the planner may play it}: chip_planner's schedule for the Free Hit, Bench
    Boost and Triple Captain (chips it holds are left out), next GW for the Wildcard."""
    weeks = {r["chip"]: int(r["gw"]) for r in (chip_plan or {}).get("plan", []) if r.get("gw")}
    if "Wildcard" in chips:
        # A later Wildcard week is planned when it comes: letting the solver pick any week makes a
        # solve 3-10 s instead of ~2 s (team 5558831), and only next GW's call is acted on now.
        weeks.setdefault("Wildcard", int(next_gw))
    return {c: g for c, g in weeks.items() if c in chips}


def plan_team(squad: pd.DataFrame, pool: pd.DataFrame, bank: float, free_transfers: int,
              chip_info: dict | None, chip_plan: dict | None, next_gw: int, use_chips: bool = True) -> dict | None:
    """roll_or_use for a team, each chip playable only in its scheduled week (or held); no chips
    when use_chips is False (backup-model data)."""
    have = team_chips(chip_info) if use_chips else {}
    weeks = scheduled_chip_weeks(chip_plan, have, next_gw)
    return roll_or_use(squad, pool, bank, free_transfers, {c: have[c] for c in weeks}, next_gw, chip_weeks=weeks)


def best_plan(result: dict | None) -> Plan | None:
    """The plan roll_or_use calls for (None without a result)."""
    return (result or {}).get((result or {}).get("call"))


def chip_plan_after(chip_plan: dict | None, result: dict | None) -> dict | None:
    """chip_planner's schedule as roll_or_use's called plan plays it: chips it holds inside its weeks
    become held (weeks after the plan's horizon stay as scheduled), a Wildcard it plays is added (its
    gain: the plan's total over the best plan without it), and this_gw is the plan's chip next GW."""
    plan = best_plan(result)
    if not chip_plan or plan is None:
        return chip_plan
    last = plan.weeks[-1].gw
    rows = [{**r, "gw": None, "hold_value": plan.chips_held[r["chip"]]}
            if r.get("gw") and r["gw"] <= last and r["chip"] in plan.chips_held else r
            for r in chip_plan.get("plan", [])]
    wc = next((w.gw for w in plan.weeks if w.chip == "Wildcard"), None)
    if wc:
        others = [p.total for k, p in result.items() if k in ("use", "roll") and p is not None]
        rows.append({"chip": "Wildcard", "gw": wc, "gain": round(plan.total - max(others), 1) if others else 0.0,
                     "detail": "rebuild the squad", "hold_value": 0.0})
    rows.sort(key=lambda r: (r["gw"] is None, r["gw"] or 0))
    this_gw = next((r for r in rows if r["gw"] == plan.first.gw), None)
    return {**chip_plan, "plan": rows, "this_gw": this_gw}


def chip_calls(result: dict | None, chip_plan: dict | None, have: dict[str, int]) -> list[dict]:
    """One row per chip you have: {"chip", "call" ("Play GWx" or "Hold"), "reason"}, from the plan
    (its captain and bench points that week) and chip_planner's schedule as the plan plays it."""
    plan = best_plan(result)
    by_chip = {r["chip"]: r for r in (chip_plan or {}).get("plan", [])}
    week_of = {w.gw: w for w in (plan.weeks if plan else [])}
    rows = []
    for c in CHIPS:
        if c not in have:
            continue
        if c == "Wildcard":
            wc = (result or {}).get("wildcard")
            others = [p.total for k, p in (result or {}).items() if k in ("use", "roll") and p is not None]
            n = len(plan.weeks) if plan else HORIZON
            keep = (f"; keeping it counts as +{WC_HOLD_VALUE:g}"
                    if plan is not None and _hold_value(c, have[c], plan.weeks[-1].gw, plan.first.gw) else "")
            if plan is not None and plan.first.chip == "Wildcard":
                call = f"Play GW{plan.first.gw}"
                reason = (f"Wildcard now: {plan.total:.1f} pts over {n} GWs vs {max(others):.1f} without it{keep}"
                          if others else "")
            elif wc is not None and others:
                call, reason = "Hold", f"Wildcard now: {wc.total:.1f} pts over {n} GWs vs {max(others):.1f} without it{keep}"
            else:
                call, reason = "Hold", "Checked again each GW for next GW"
        else:
            r = by_chip.get(c, {})
            w = week_of.get(r.get("gw"))
            if r.get("gw"):
                gain = {"Triple Captain": w.captain_pts if w else None, "Bench Boost": w.bench_pts if w else None}.get(c)
                gain = r.get("gain", 0.0) if gain is None else gain
                call = f"Play GW{r['gw']}"
                reason = f"+{gain:.1f} pts" + (f" ({r['detail']})" if r.get("detail") and c == "Free Hit" else "")
            elif r.get("hold_value"):
                call, reason = "Hold", f"No week beats +{r['hold_value']:.1f}, what it typically gains later in the half"
            else:
                call = "Hold"
                reason = (f"No week left for it before it expires after GW{r['expires_gw']}" if r.get("expires_gw")
                          else "Not in the plan's weeks")
        rows.append({"chip": c, "call": call, "reason": reason})
    return rows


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
    """Next GW in one line, from the called plan: its moves, the Wildcard, the Free Hit or a roll."""
    w = best_plan(result).first
    if w.chip == "Wildcard":
        return f"Play the Wildcard: {len(w.moves)} change{'s' if len(w.moves) != 1 else ''} (see the week-by-week plan)"
    if w.chip == "Free Hit":
        return "Play the Free Hit (your squad comes back the GW after)"
    return f"GW{w.gw}: {_moves_text(w, names)}." if w.moves else f"No moves in GW{w.gw} (roll)"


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
        k = len(roll.weeks[1].moves) if len(roll.weeks) > 1 else 0
        later = f" and make {k} next GW" if k else ""
        parts["roll"] = f"Roll{later}: {roll.total:.1f} pts over {n} GWs"
    if wc is not None:
        parts["wildcard"] = f"Wildcard now: {wc.total:.1f} pts over {n} GWs"
    call = result["call"]
    hit, margin = result.get("hit"), float(result.get("margin", HIT_MARGIN))
    if result.get("hit_close") and hit is not None and hit is not use:
        parts["hit"] = f"With a \u2212{hit.first.hit} hit: {hit.total:.1f} pts over {n} GWs"
    line = " \u00b7 ".join([parts[call]] + [v for k, v in parts.items() if k != call])
    reasons = [line]
    if plan.first.moves and call != "wildcard":
        reasons.append(f"GW{plan.first.gw}: {_moves_text(plan.first, names)}.")
    label = {"use": "USE NOW", "wildcard": "WILDCARD WEEK"}.get(call, "ROLL" if free_transfers > 0 else "NO FREE TRANSFERS")
    if result.get("hit_close") and hit is not None:
        gain = hit.objective - plan.objective
        reasons.append(f"Close: the \u2212{hit.first.hit} hit gains {gain:.1f} pts, under the {margin:g} pts a hit must gain.")
    elif call == "use" and plan.first.hit and margin > 0:
        reasons.append(f"The \u2212{plan.first.hit} hit clears the {margin:g} pts a hit must gain.")
    if result.get("close") and call != "wildcard":
        if result.get("precise", True):
            label = "BORDERLINE"
            reasons.append("The plans are within the planner's precision: your call.")
        else:
            label = "CLOSE CALL"
            reasons.append("Too close for the quick check: the Transfer Planner settles it.")
    return label, reasons
