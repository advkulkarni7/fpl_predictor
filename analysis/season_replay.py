"""Season replay: follow a predictor every GW (transfers, hits, captain, chips) and score it with
actual FPL points. The pass/fail test for model changes (docs/PLAN.md item A).

Predictions are the walk-forward ones from analysis/backtest.py (no look-ahead), so the replay
starts at GW4. Every strategy uses the same decision rules; only the predictions differ:

  squad      ILP: max predicted XI + captain (+0.1 x bench) within selling value + bank,
             2/5/5/3, max 3 per club, at most n transfers
  transfers  n = 0..4: take an extra free transfer if it adds >= 1.0 predicted pts,
             a -4 hit only if it adds >= 5.0
  XI         best formation by prediction; captain = top prediction, vice = second
  scoring    actual points, FPL autosubs (bench order: GK, then outfield by prediction),
             vice-captain if the captain did not play, Bench Boost counts all 15, -4 per hit
  money      per-GW prices, FPL selling prices (purchase + half the rise), bank
  FTs        +1 per GW, max 5, kept without the +1 on Wildcard / Free Hit weeks
  chips      one per GW, each chip once per half (GW1-19, GW20-38):
               Wildcard    full rebuild beats the best normal transfers by >= 8 predicted pts
               Free Hit    one-week squad beats the current one by >= 10 (squad reverts)
               Bench Boost bench predicted >= 9
               Triple Capt captain predicted >= 7
             unused chips are forced in the last four GWs of each half (WC, FH, BB, TC)

All predictors are put on the actual-points scale (fpl_model_v2.to_actual) so one set of
thresholds fits all. Run: .venv\\Scripts\\python analysis\\season_replay.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pulp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import fpl_model_v2 as mv  # noqa: E402
from fpl_phase1_model import selling_price  # noqa: E402

OUT = HERE / "out"
CACHE = HERE / "cache"
POS_LONG = {"GKP": "Goalkeeper", "DEF": "Defender", "MID": "Midfielder", "FWD": "Forward"}
POS_SHORT = {v: k for k, v in POS_LONG.items()}
SQUAD = {"Goalkeeper": 2, "Defender": 5, "Midfielder": 5, "Forward": 3}
XI_MIN = {"Goalkeeper": 1, "Defender": 3, "Midfielder": 2, "Forward": 1}
XI_MAX = {"Goalkeeper": 1, "Defender": 5, "Midfielder": 5, "Forward": 3}
FT_GAIN, HIT_GAIN, HIT = 1.0, 5.0, 4
WC_T, FH_T, BB_T, TC_T = 8.0, 10.0, 9.0, 7.0
POOL_TOP, POOL_CHEAP = 25, 8
HALVES = [(1, 19), (20, 38)]


# ── Data ──────────────────────────────────────────────────────────────────────

def season_data(season: str, v2_path=None):
    """Per player-GW actual points / minutes / price / team, plus walk-forward predictions."""
    d = mv.load_vaastav_season("2025-26", "2024-25") if season == "2025-26" else mv.load_data()
    pm = d.pm
    g = pm.groupby(["player_id", "round"]).agg(points=("total_points", "sum"), minutes=("minutes", "sum"),
                                               price=("value", "first"), team=("team", "last")).reset_index()
    g["price"] = g["price"] / 10.0
    rounds = sorted(d.fixtures["event"].dropna().astype(int).unique())
    price = g.pivot(index="player_id", columns="round", values="price").reindex(columns=rounds).ffill(axis=1).bfill(axis=1)
    team = g.pivot(index="player_id", columns="round", values="team").reindex(columns=rounds).ffill(axis=1).bfill(axis=1)
    pts = g.pivot(index="player_id", columns="round", values="points").reindex(columns=rounds).fillna(0)
    mins = g.pivot(index="player_id", columns="round", values="minutes").reindex(columns=rounds).fillna(0)
    pos = d.players["pos"].map(POS_LONG)

    base = pd.read_csv(OUT / f"bt_base_{season}.csv")
    v2 = pd.read_csv(v2_path or OUT / f"bt_v2_{season}.csv")
    if v2_path is None:
        v2 = v2[v2.tag == "odds0.75"]
    v2 = v2.groupby(["player_id", "round"])["xpts"].sum().rename("v2").reset_index()
    p = base.merge(v2, on=["player_id", "round"], how="left").fillna({"v2": 0.0})
    p["pos"] = p["position"].map(POS_SHORT)
    act = p["active"].astype(bool).values
    one = np.ones(len(p))
    scaled = {}
    for src, col in [("old", "fixed_xpts"), ("v2", "v2"), ("ppg90", "ppg90")]:
        out = np.zeros(len(p))
        for ps in POS_LONG:
            m = (p["pos"] == ps).values
            out[m] = mv.to_actual(p[col].values[m], ps, src, act[m], one[m])
        scaled[src] = out
    p["pred_old"], p["pred_v2"], p["pred_ppg90"] = scaled["old"], scaled["v2"], scaled["ppg90"]
    p["pred_last5"] = p["last5"]
    app = np.zeros(len(p))
    for ps, mix in mv.NEXT_GW_MIX.items():
        m = (p["pos"] == ps).values
        for src, w in mix.items():
            app[m] += w * scaled[src][m]
    p["pred_app"] = app
    return {"price": price, "team": team, "pts": pts, "mins": mins, "pos": pos, "pred": p, "rounds": rounds}


# ── Optimiser ─────────────────────────────────────────────────────────────────

def solve(pool: pd.DataFrame, current: set, cost: dict, money: float, max_transfers: int):
    """pool: player_id, pos, team, pred. cost: per player (selling price if owned, else price).
    Returns (objective, squad ids, starters, captain) or None if infeasible."""
    prob = pulp.LpProblem("squad", pulp.LpMaximize)
    ids = pool["player_id"].tolist()
    x = {i: pulp.LpVariable(f"x{i}", cat="Binary") for i in ids}
    s = {i: pulp.LpVariable(f"s{i}", cat="Binary") for i in ids}
    k = {i: pulp.LpVariable(f"k{i}", cat="Binary") for i in ids}
    pr = dict(zip(ids, pool["pred"]))
    prob += pulp.lpSum(pr[i] * (s[i] + k[i] + 0.1 * x[i]) for i in ids)
    prob += pulp.lpSum(x.values()) == 15
    prob += pulp.lpSum(s.values()) == 11
    prob += pulp.lpSum(k.values()) == 1
    for i in ids:
        prob += s[i] <= x[i]
        prob += k[i] <= s[i]
    for ps, n in SQUAD.items():
        grp = pool.loc[pool["pos"] == ps, "player_id"]
        prob += pulp.lpSum(x[i] for i in grp) == n
        prob += pulp.lpSum(s[i] for i in grp) >= XI_MIN[ps]
        prob += pulp.lpSum(s[i] for i in grp) <= XI_MAX[ps]
    for t, grp in pool.groupby("team")["player_id"]:
        # FPL lets you keep 4 from a club after a real-life transfer until you next change him
        cap_t = max(3, sum(1 for i in grp if i in current))
        prob += pulp.lpSum(x[i] for i in grp) <= cap_t
    prob += pulp.lpSum(cost[i] * x[i] for i in ids) <= money + 1e-6
    if current and max_transfers < 15:
        prob += pulp.lpSum(x[i] for i in ids if i in current) >= len(current) - max_transfers
    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    if pulp.LpStatus[prob.status] != "Optimal":
        return None
    sq = {i for i in ids if x[i].value() > 0.5}
    st = {i for i in ids if s[i].value() > 0.5}
    cap = next(i for i in ids if k[i].value() > 0.5)
    return pulp.value(prob.objective), sq, st, cap


def sell_price(purchase, now):
    """FPL selling price in £m (fpl_phase1_model.selling_price works in tenths)."""
    return selling_price(round(purchase * 10), round(now * 10)) / 10


# ── Replay ────────────────────────────────────────────────────────────────────

def replay(D, predictor: str, start_gw: int, end_gw: int, start_squad=None, start_bank=100.0, start_ft=1,
           chips_used=None, transfers=True, allow_wc_fh=True, transfer_rule=None, chip_rule=None,
           chip_deadline=None):
    """transfer_rule(gw, squad, sell, bank, ft, P) -> the squad after next GW's transfers, in place of
    the marginal rule below (exp_planner_replay.py passes the multi-week planner).
    chip_rule(gw, squad, sell, bank, ft, P, chips_left, half_end) -> (squad after next GW's moves,
    chip or None), in place of both the transfer rule and the fixed chip thresholds (exp_chip_timing.py
    passes the app's chip logic). A Free Hit plays the replay's own best one-week squad, as the fixed
    rules do; a Wildcard plays the rule's squad. chip_deadline: the last GW chips can be played, if
    earlier than the half's end (a replay that stops mid-half, so chips can't be kept past it)."""
    pred_all = D["pred"]
    price, team, pts, mins, pos = D["price"], D["team"], D["pts"], D["mins"], D["pos"]
    col = f"pred_{predictor}"
    chips_left = {h: {"wildcard", "freehit", "bboost", "3xc"} for h in range(len(HALVES))}
    for name, gw in (chips_used or []):
        h = 0 if gw <= 19 else 1
        chips_left[h].discard(name)
    squad, purchase, bank, ft = None, {}, start_bank, start_ft
    log = []
    for k in range(start_gw, end_gw + 1):
        if k not in price.columns:
            continue
        pk = pred_all[pred_all["round"] == k].set_index("player_id")[col]
        P = pd.DataFrame({"player_id": price.index, "price": price[k].values, "team": team[k].values})
        P["pos"] = P["player_id"].map(pos)
        P = P.dropna(subset=["pos", "team", "price"])
        P["pred"] = P["player_id"].map(pk).fillna(0.0)
        half = 0 if k <= 19 else 1
        h_end = min(HALVES[half][1], chip_deadline) if chip_deadline else HALVES[half][1]
        if squad is None:
            if start_squad is None:
                pool = _pool(P, set())
                cost = dict(zip(pool.player_id, pool.price))
                obj, squad, _, _ = solve(pool, set(), cost, start_bank, 15)
                purchase = {i: float(P.set_index("player_id").price[i]) for i in squad}
                bank = round(start_bank - sum(purchase.values()), 1)
            else:
                squad, purchase = set(start_squad["ids"]), dict(start_squad["purchase"])
        Pi = P.set_index("player_id")
        sp = {i: sell_price(purchase[i], float(Pi.price.get(i, purchase[i]))) for i in squad}
        money = bank + sum(sp.values())
        pool = _pool(P, squad)
        cost = {i: (sp[i] if i in squad else float(Pi.price[i])) for i in pool.player_id}

        # normal transfers: marginal rule over n = 0..4
        res = {0: solve(pool, squad, cost, money, 0)}
        if res[0] is None:
            raise RuntimeError(f"GW{k}: current squad infeasible for {predictor}")
        n_best = 0
        rule_chip = None
        if transfers and chip_rule is not None:
            new, rule_chip = chip_rule(k, squad, sp, bank, ft, P, sorted(chips_left[half]), h_end)
            new = set(squad) if rule_chip == "freehit" else set(new)
            n_best = 0 if rule_chip in ("wildcard", "freehit") else len(new - squad)
            if new != squad:   # XI and captain of the new squad (its buys may be outside the top-N pool)
                sub = P[P["player_id"].isin(new)].reset_index(drop=True)
                res[n_best] = solve(sub, new, {i: sp.get(i, float(Pi.price[i])) for i in new}, money, 0)
                if res[n_best] is None:
                    raise RuntimeError(f"GW{k}: the chip rule's squad is infeasible")
        elif transfers and transfer_rule is not None:
            new = set(transfer_rule(k, squad, sp, bank, ft, P))
            n_best = len(new - squad)
            if n_best:   # XI and captain of the new squad (its buys may be outside the top-N pool)
                sub = P[P["player_id"].isin(new)].reset_index(drop=True)
                res[n_best] = solve(sub, new, {i: sp.get(i, float(Pi.price[i])) for i in new}, money, 0)
                if res[n_best] is None:
                    raise RuntimeError(f"GW{k}: the transfer rule's squad is infeasible")
        elif transfers:
            for n in range(1, 5):
                r = solve(pool, squad, cost, money, n)
                if r is None:
                    break
                res[n] = r
                need = FT_GAIN if n <= ft else HIT_GAIN
                if r[0] - res[n_best][0] >= need and n == n_best + 1:
                    n_best = n
                else:
                    break
        chip = None
        cur = res[n_best]
        if chip_rule is not None and transfers:
            chip = rule_chip
            if chip == "freehit":
                cur = solve(pool, squad, cost, money, 15)
        elif allow_wc_fh and transfers:
            unl = solve(pool, squad, cost, money, 15)
            gain = unl[0] - cur[0] if unl else 0
            forced = {h_end - 3: "wildcard", h_end - 2: "freehit"}.get(k)
            if "wildcard" in chips_left[half] and (gain >= WC_T or forced == "wildcard"):
                chip, cur, n_best = "wildcard", unl, 0
            elif "freehit" in chips_left[half] and (gain >= FH_T or forced == "freehit"):
                chip, cur, n_best = "freehit", unl, 0
        obj, new_squad, starters, cap = cur
        bench = new_squad - starters
        predmap = P.set_index("player_id")["pred"]
        bench_pred = float(sum(predmap.get(i, 0) for i in bench))
        cap_pred = float(predmap.get(cap, 0))
        if chip is None and chip_rule is None:
            forced = {h_end - 1: "bboost", h_end: "3xc"}.get(k)
            if "bboost" in chips_left[half] and (bench_pred >= BB_T or forced == "bboost"):
                chip = "bboost"
            elif "3xc" in chips_left[half] and (cap_pred >= TC_T or forced == "3xc"):
                chip = "3xc"
        if chip:
            chips_left[half].discard(chip)

        # score
        hits = max(0, n_best - ft) if chip not in ("wildcard", "freehit") else 0
        gw_pts = _score(new_squad, starters, cap, predmap, pts[k], mins[k], pos, chip) - HIT * hits

        # update state
        if chip == "freehit":
            pass   # squad, purchase and bank revert
        else:
            for i in squad - new_squad:
                bank += sp[i]
                purchase.pop(i, None)
            for i in new_squad - squad:
                bank -= float(Pi.price[i])
                purchase[i] = float(Pi.price[i])
            bank = round(bank, 1)
            squad = new_squad
        ft = ft if chip in ("wildcard", "freehit") else min(5, max(0, ft - n_best) + 1)   # no +1 in WC / FH weeks
        log.append({"gw": k, "points": gw_pts, "transfers": n_best if chip not in ("wildcard", "freehit") else 15,
                    "hits": hits, "chip": chip or "", "pred_obj": round(obj, 2), "bank": bank,
                    "captain": cap, "cap_pts": float(pts[k].get(cap, 0)),
                    "squad": tuple(sorted(new_squad)), "xi": tuple(sorted(starters))})
    return pd.DataFrame(log)


def _pool(P, squad):
    keep = set(squad)
    for ps in SQUAD:
        g = P[P["pos"] == ps]
        keep |= set(g.nlargest(POOL_TOP, "pred")["player_id"])
        keep |= set(g[g["pred"] > 0].nsmallest(POOL_CHEAP, "price")["player_id"])
        keep |= set(g.nsmallest(3, "price")["player_id"])
    return P[P["player_id"].isin(keep)].reset_index(drop=True)


def _score(squad, starters, cap, predmap, pts_k, mins_k, pos, chip):
    if chip == "bboost":
        played = list(squad)
    else:
        played = list(starters)
        bench = sorted(squad - starters, key=lambda i: (pos[i] != "Goalkeeper", -predmap.get(i, 0)))
        for s in sorted(starters, key=lambda i: predmap.get(i, 0)):
            if mins_k.get(s, 0) > 0:
                continue
            for b in bench:
                if mins_k.get(b, 0) <= 0:
                    continue
                trial = [p for p in played if p != s] + [b]
                cnt = pd.Series([pos[p] for p in trial]).value_counts()
                if all(XI_MIN[ps] <= cnt.get(ps, 0) <= XI_MAX[ps] for ps in XI_MIN):
                    played, bench = trial, [x for x in bench if x != b]
                    break
    total = float(sum(pts_k.get(i, 0) for i in played))
    xi_sorted = sorted(starters, key=lambda i: -predmap.get(i, 0))
    vice = next((i for i in xi_sorted if i != cap), cap)
    c = cap if mins_k.get(cap, 0) > 0 else vice
    mult = 3 if chip == "3xc" else 2
    if c in played:
        total += (mult - 1) * float(pts_k.get(c, 0))
    return total


# ── Runs ──────────────────────────────────────────────────────────────────────

STRATEGIES = {"app": {}, "v2": {}, "old": {}, "ppg90": {}, "last5": {},
              "hold": {"predictor": "app", "transfers": False, "allow_wc_fh": False}}


def run_all(D, start_gw, end_gw, **kw):
    out = {}
    for name, opt in STRATEGIES.items():
        o = dict(kw)
        o.update({k: v for k, v in opt.items() if k != "predictor"})
        out[name] = replay(D, opt.get("predictor", name), start_gw, end_gw, **o)
        print(f"    {name:<6} total {out[name].points.sum():.0f}", flush=True)
    return out


def user_start(D):
    """Team 5558831 after GW3: squad, purchase prices, bank, FTs, chips used before GW4."""
    picks = json.loads((CACHE / "entry__5558831__event__3__picks.json").read_text())["picks"] \
        if (CACHE / "entry__5558831__event__3__picks.json").exists() else None
    if picks is None:
        sys.path.insert(0, str(HERE))
        from fpl_cache import get
        picks = get("entry/5558831/event/3/picks/", max_age_hours=24 * 30)["picks"]
    hist = json.loads((CACHE / "entry__5558831__history.json").read_text())
    trs = json.loads((CACHE / "entry__5558831__transfers.json").read_text())
    boot = json.loads((CACHE / "bootstrap-static.json").read_text())
    el = {e["id"]: e for e in boot["elements"]}
    ids = [p["element"] for p in picks]
    buy = {}
    for t in sorted(trs, key=lambda t: (t["event"], t["time"])):
        if t["event"] <= 3:
            buy[t["element_in"]] = t["element_in_cost"] / 10
    purchase = {i: buy.get(i, (el[i]["now_cost"] - el[i]["cost_change_start"]) / 10) for i in ids}
    bank = next(r["bank"] for r in hist["current"] if r["event"] == 3) / 10
    actual = {r["event"]: r["points"] - r["event_transfers_cost"] for r in hist["current"]}
    return {"ids": ids, "purchase": purchase}, bank, actual


def main():
    summary = []
    for season, (s, e) in {"2025-26": (4, 38), "2026-27": (4, 15)}.items():
        print(f"[{season}] fresh squad from GW{s} (GBP 100m)", flush=True)
        D = season_data(season)
        res = run_all(D, s, e)
        for name, df in res.items():
            df.to_csv(OUT / f"replay_{season}_{name}.csv", index=False)
            summary.append({"season": season, "start": "fresh GW4", "strategy": name, "points": df.points.sum(),
                            "per_gw": round(df.points.mean(), 1), "hits": int(df.hits.sum()),
                            "transfers": int(df[df.transfers < 15].transfers.sum()),
                            "chips": " ".join(f"{c}{g}" for c, g in zip(df.chip, df.gw) if c)})
        if season == "2026-27":
            sq, bank, actual = user_start(D)
            print(f"[{season}] from team 5558831's GW3 squad (bank {bank})", flush=True)
            res = run_all(D, 4, 15, start_squad=sq, start_bank=bank, start_ft=2)
            for name, df in res.items():
                df.to_csv(OUT / f"replay_{season}_user_{name}.csv", index=False)
                summary.append({"season": season, "start": "your GW3 squad", "strategy": name,
                                "points": df.points.sum(), "per_gw": round(df.points.mean(), 1),
                                "hits": int(df.hits.sum()), "transfers": int(df[df.transfers < 15].transfers.sum()),
                                "chips": " ".join(f"{c}{g}" for c, g in zip(df.chip, df.gw) if c)})
            summary.append({"season": season, "start": "your GW3 squad", "strategy": "YOUR ACTUAL",
                            "points": sum(actual[g] for g in range(4, 16)), "per_gw": round(np.mean([actual[g] for g in range(4, 16)]), 1),
                            "hits": 0, "transfers": None, "chips": "wildcard6"})
    S = pd.DataFrame(summary)
    S.to_csv(OUT / "replay_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(S.to_string(index=False))


if __name__ == "__main__":
    main()


# ── Multi-start replay (the pass/fail metric) ─────────────────────────────────

STARTS = {"2025-26": ([4, 8, 12, 16, 20, 24], 38), "2026-27": ([4, 6, 8, 10], 15)}
NO_CHIPS = [(c, g) for c in ["wildcard", "freehit", "bboost", "3xc"] for g in (1, 20)]


def multi_start(seasons=("2025-26", "2026-27"), strategies=None, data=None):
    """Points per GW for each strategy, averaged over several start weeks (fresh GBP 100m squad each
    time), with and without chips. Averaging over starts damps the path dependence of one replay."""
    rows = []
    strategies = strategies or STRATEGIES
    for season in seasons:
        D = (data or {}).get(season) or season_data(season)
        starts, end = STARTS[season]
        for s in starts:
            for variant, used in [("chips", None), ("no chips", NO_CHIPS)]:
                for name, opt in strategies.items():
                    o = {k: v for k, v in opt.items() if k != "predictor"}
                    df = replay(D, opt.get("predictor", name), s, end, chips_used=used, **o)
                    rows.append({"season": season, "start": s, "variant": variant, "strategy": name,
                                 "gws": len(df), "points": df.points.sum(), "per_gw": df.points.mean()})
            print(f"  [{season}] start GW{s} done", flush=True)
    return pd.DataFrame(rows)


def summarise(M, ref="app"):
    """Per season and variant: mean points/GW per strategy and the mean paired gap to ref."""
    out = []
    for (season, variant), g in M.groupby(["season", "variant"]):
        piv = g.pivot(index="start", columns="strategy", values="per_gw")
        for strat in piv.columns:
            d = piv[ref] - piv[strat]
            out.append({"season": season, "variant": variant, "strategy": strat,
                        "per_gw": round(piv[strat].mean(), 2),
                        f"{ref}_minus": round(d.mean(), 2), "ref_better_starts": f"{int((d > 0).sum())}/{len(d)}"})
    return pd.DataFrame(out)
