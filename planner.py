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
given week or held: both keep a solve to ~2 s.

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

HORIZON = 6               # GWs planned together (the data has 8 proj_gw weeks; 6 keeps a solve ~2 s)
SHORTLIST_PER_POS = 5     # best players per position you don't own, by points over the horizon
SHORTLIST_CHEAP = 1       # plus the cheapest one per position who scores (a downgrade that funds upgrades)
BENCH_WEIGHT = 0.1        # bench points outside Bench Boost weeks: the season replay's squad rule
FT_END_VALUE = 1.0        # points per free transfer left after the horizon (chosen with the replay)
WC_HOLD_VALUE = 8.0       # keeping the Wildcard: the replay's Wildcard threshold (set in advance)
TIME_LIMIT_S = 6.0        # per solve, a safety net: team 5558831's 6-GW solves take ~2-2.5 s each, ~3.8 s for
                          # all three side by side; at the limit the best plan found so far is used (logged)
GAP = 0.005               # stop within 0.5% (~2 pts over 6 GWs) of the best plan: 1% (3.5 pts) is too
                          # loose to compare rolling with using, 0.3% no better and sometimes 2x slower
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


@dataclass
class Plan:
    """A plan over the horizon."""
    weeks: list[Week]
    total: float                          # points - hits over the horizon
    objective: float                      # what the solver maximised (+ hold values, end FT value)
    ft_end: int                           # free transfers left after the horizon
    chips_held: dict[str, float] = field(default_factory=dict)   # chip -> hold value counted
    seconds: float = 0.0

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


def _hold_value(chip: str, expiry: int, last_gw: int) -> float:
    """What keeping a chip past the horizon is worth: 0 if it expires inside it (it's lost)."""
    if expiry <= last_gw:
        return 0.0
    if chip == "Wildcard":
        return WC_HOLD_VALUE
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
               chip_weeks: dict[str, int] | None = None) -> Plan | None:
    """The best plan for the next `horizon` GWs. chips: {chip: last GW it can be played} for the chips
    you have; chip_weeks: {chip: the one GW it may be played} (play it then or hold it; a GW outside
    the horizon holds it). week1: None (free), "use" (at least one transfer next GW), "roll" (none) or
    "wildcard" (the Wildcard next GW). None if HiGHS is missing or no plan is feasible."""
    try:
        import pulp
        solver = pulp.HiGHS(msg=False, timeLimit=time_limit, gapRel=GAP, threads=1)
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
    fh_total = ({t: chip_planner.free_hit_total(pd.concat([squad, pool], ignore_index=True), gws[t], next_gw,
                                                chip_planner.free_hit_budget(squad, bank)) for t in can["Free Hit"]}
                if "Free Hit" in chip else {})
    x3 = pulp.LpVariable.dicts("x3", (P, T), cat=B) if "Triple Captain" in chip else None
    bbx = pulp.LpVariable.dicts("bb", (P, T), cat=B) if "Bench Boost" in chip else None
    ft = pulp.LpVariable.dicts("ft", range(len(gws) + 1), lowBound=0, upBound=tm.MAX_FREE_TRANSFERS, cat="Integer")
    # Bounded integers: CBC 2.10's feasibility pump can loop on unbounded ones.
    u = pulp.LpVariable.dicts("u", T, lowBound=0, upBound=tm.MAX_FREE_TRANSFERS, cat="Integer")  # free ones used
    e = pulp.LpVariable.dicts("e", T, lowBound=0, upBound=15, cat="Integer")       # paid transfers (-4 each)
    w = pulp.LpVariable.dicts("w", T, lowBound=0, upBound=15, cat="Integer")       # Wildcard transfers
    money = pulp.LpVariable.dicts("bank", T, lowBound=0, upBound=200)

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
        before = float(bank) if t == 0 else money[t - 1]
        m += money[t] == before + pulp.lpSum(sell[i] * tout[i][t] - buy[i] * tin[i][t] for i in P)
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
    elif week1 == "use":
        m += pulp.lpSum(tin[i][0] for i in P) >= 1
    elif week1 == "roll":
        m += pulp.lpSum(tin[i][0] for i in P) == 0

    last = gws[-1]
    hold = {c: _hold_value(c, have[c], last) for c in have}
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
        weeks.append(Week(gw=gws[t], chip=used, moves=moves, free_transfers=int(round(val(ft[t]))), hit=hit,
                          points=round(p, 2), xi=[ids[i] for i in P if on(lin[i][t])],
                          captain=next((ids[i] for i in P if on(cap[i][t])), None), squad=[ids[i] for i in played]))
    used_chips = {wk_.chip for wk_ in weeks if wk_.chip}
    return Plan(weeks=weeks, total=round(total, 2), objective=round(float(pulp.value(m.objective)), 2),
                ft_end=int(round(val(ft[len(gws)]))),
                chips_held={c: round(hold[c], 2) for c in have if c not in used_chips},
                seconds=round(time.time() - t0, 2))


def roll_or_use(squad: pd.DataFrame, pool: pd.DataFrame, bank: float, free_transfers: int,
                chips: dict[str, int], next_gw: int, chip_weeks: dict[str, int] | None = None,
                **kw) -> dict | None:
    """{"use": the best plan with a transfer next GW, "roll": the best without, "wildcard": the best
    with the Wildcard next GW (None unless chip_weeks puts it there), "call": the best of them (ties
    roll)}, or None if nothing could be planned. The Wildcard gets its own solve: a Wildcard choice
    inside the others makes each 2-3x slower."""
    from concurrent.futures import ThreadPoolExecutor
    weeks = dict(chip_weeks or {})
    wc_now = weeks.get("Wildcard") == int(next_gw) and "Wildcard" in chips
    held_wc = {**weeks, "Wildcard": 0} if wc_now else weeks      # GW 0: held over the horizon
    args = (squad, pool, bank, free_transfers, chips, next_gw)
    runs = {"use": held_wc, "roll": held_wc} | ({"wildcard": weeks} if wc_now else {})
    with ThreadPoolExecutor(max_workers=len(runs)) as ex:   # HiGHS runs outside the GIL: the solves overlap
        futures = {k: ex.submit(plan_weeks, *args, week1=k, chip_weeks=w, **kw) for k, w in runs.items()}
        plans = {k: f.result() for k, f in futures.items()}
    found = {k: p for k, p in plans.items() if p is not None}
    if not found:
        return None
    best = max(("roll", "use", "wildcard"), key=lambda k: found[k].objective if k in found else float("-inf"))
    # Within the solver's tolerance the plans can't be told apart: the call is then a close one.
    runner_up = max((p.objective for k, p in found.items() if k != best), default=float("-inf"))
    close = found[best].objective - runner_up <= GAP * abs(found[best].objective)
    return {"use": plans["use"], "roll": plans["roll"], "wildcard": plans.get("wildcard"), "call": best,
            "close": close}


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


def chip_plan_after(chip_plan: dict | None, plan: Plan | None) -> dict | None:
    """chip_planner's schedule as the plan plays it: chips the plan holds become held, a Wildcard it
    plays is added, and this_gw is the plan's chip next GW."""
    if not chip_plan or plan is None:
        return chip_plan
    rows = [{**r, "gw": None, "hold_value": plan.chips_held[r["chip"]]}
            if r.get("gw") and r["chip"] in plan.chips_held else r for r in chip_plan.get("plan", [])]
    wc = next((w.gw for w in plan.weeks if w.chip == "Wildcard"), None)
    if wc:
        rows.append({"chip": "Wildcard", "gw": wc, "gain": 0.0, "detail": "rebuild the squad", "hold_value": 0.0})
    rows.sort(key=lambda r: (r["gw"] is None, r["gw"] or 0))
    this_gw = next((r for r in rows if r["gw"] == plan.first.gw), None)
    return {**chip_plan, "plan": rows, "this_gw": this_gw}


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
    line = " \u00b7 ".join([parts[call]] + [v for k, v in parts.items() if k != call])
    reasons = [line]
    if plan.first.moves and call != "wildcard":
        reasons.append(f"GW{plan.first.gw}: {_moves_text(plan.first, names)}.")
    label = {"use": "USE NOW", "wildcard": "WILDCARD WEEK"}.get(call, "ROLL" if free_transfers > 0 else "NO FREE TRANSFERS")
    if result.get("close") and call != "wildcard":
        label = "BORDERLINE"
        reasons.append("The two plans are within the planner's precision: your call.")
    return label, reasons
