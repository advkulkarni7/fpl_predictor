"""Walk-forward check of the points model on 2026/27, with no look-ahead.

For each target gameweek k, models are trained only on rows from GWs < k, and every
feature used to predict GW k is computed from data available before GW k's deadline:
  - form features are shifted (they never include the row's own match),
  - opponent strength is recomputed from GWs < k only (production uses the full season),
  - price is the player's price at that GW (production stamps today's price on every row),
  - chance_of_playing is unknown historically, so it is taken as 100 for every predictor.

Predictors compared (all get the same rows):
  prod      production as-is: features from the player's latest row before k, i.e. form up
            to GW k-2 (build_current_features reads the last row, whose shifted features stop
            one GW short), fixture context of GW k.
  fixed     same models, features from GW k's own pre-match row (form up to GW k-1).
  last5     mean points over the player's last 5 GWs before k.
  ppg90     season points per 90 before k, times recent minutes share (last 3 GWs).
  fplform   FPL "form": points per match over the 30 days before the GW k deadline.

Run: .venv\\Scripts\\python analysis\\walk_forward.py   (needs pull_data.py first)
Writes analysis/out/*.csv; docs/MODEL_CHECK.md summarises them.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

import fpl_phase1_model as p1  # noqa: E402
from fpl_cache import get  # noqa: E402

CACHE = HERE / "cache"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
TEAM_ID = 5558831
FIRST_K, LAST_K = 4, 15
POSITIONS = ["Goalkeeper", "Defender", "Midfielder", "Forward"]


# ── Data ──────────────────────────────────────────────────────────────────────

def load(name):
    return json.loads((CACHE / name).read_text(encoding="utf-8"))


def engineer(df_h: pd.DataFrame) -> pd.DataFrame:
    """Production feature formulas (fpl_phase1_model._fetch_fresh_history), per player."""
    df_h = df_h.sort_values(["round", "kickoff_time"]).reset_index(drop=True)
    ra, ea = p1.rolling_avg, p1.ewm_avg
    f = lambda c: df_h[c].astype(float)
    df_h["roll3_pts"], df_h["roll5_pts"] = ra(f("total_points"), 3), ra(f("total_points"), 5)
    df_h["roll3_mins"] = ra(f("minutes"), 3)
    for src, dst in [("goals_scored", "roll3_goals"), ("assists", "roll3_assists"),
                     ("clean_sheets", "roll3_clean"), ("bonus", "roll3_bonus"),
                     ("threat", "roll3_threat"), ("creativity", "roll3_creativity"),
                     ("influence", "roll3_influence"), ("saves", "roll3_saves"),
                     ("yellow_cards", "roll3_yellows")]:
        df_h[dst] = ra(f(src), 3)
    df_h["ewm3_pts"], df_h["ewm5_pts"] = ea(f("total_points"), 3), ea(f("total_points"), 5)
    df_h["ewm3_mins"] = ea(f("minutes"), 3)
    for src, dst in [("goals_scored", "ewm3_goals"), ("assists", "ewm3_assists"),
                     ("threat", "ewm3_threat"), ("creativity", "ewm3_creativity")]:
        df_h[dst] = ea(f(src), 3)
    df_h["games_played"] = (f("minutes") > 0).astype(int).shift(1).rolling(5, min_periods=1).sum()
    df_h["home_ratio"] = df_h["was_home"].astype(float).shift(1).rolling(5, min_periods=1).mean()
    df_h["price"] = f("value") / 10.0                      # price at that GW (honest)
    df_h["price_change"] = f("value").diff().fillna(0)
    mr = f("minutes").shift(1).rolling(3, min_periods=1).mean()
    pr = f("total_points").shift(1).rolling(3, min_periods=1).mean()
    df_h["pts_per_90"] = np.where(mr > 0, pr / mr * 90, 0.0)
    df_h["opponent_encoded"] = df_h["opponent_team"].apply(p1.encode_opponent)
    df_h["gw_number"] = df_h["round"]
    df_h["is_home"] = df_h["was_home"].astype(int)
    df_h["target"] = df_h["total_points"]
    return df_h


def build_history() -> tuple[pd.DataFrame, dict]:
    boot = load("bootstrap-static.json")
    pos_map = {p["id"]: p["singular_name"] for p in boot["element_types"]}
    team_map = {t["id"]: t["name"] for t in boot["teams"]}
    frames = []
    for e in boot["elements"]:
        p = CACHE / f"element-summary__{e['id']}.json"
        if not p.exists():
            continue
        h = pd.DataFrame(load(p.name)["history"])
        if h.empty:
            continue
        h = engineer(h)
        h["player_id"] = e["id"]
        h["player_name"] = e["web_name"]
        h["position"] = pos_map[e["element_type"]]
        h["team_name"] = team_map[e["team"]]
        frames.append(h)
    df = pd.concat(frames, ignore_index=True)
    deadlines = {ev["id"]: pd.Timestamp(ev["deadline_time"]) for ev in boot["events"]}
    df["kickoff_time"] = pd.to_datetime(df["kickoff_time"], utc=True)
    return df, deadlines


# ── Models ────────────────────────────────────────────────────────────────────

def train_position_models(avail: pd.DataFrame) -> dict:
    """Production training (prepare_features_for_position + median/q10/q90 + cv_degraded)."""
    models = {}
    for pos in POSITIONS:
        split = p1.prepare_features_for_position(avail, pos)
        if split is None:
            continue
        X_tr, X_te, y_tr, y_te, cols, cv_rmse, cv_r2 = split
        m = {"features": cols, "cv_degraded": bool(cv_r2 is not None and cv_r2 < 0.0), "cv_r2": cv_r2}
        for kind, key in [("mean", "model"), ("q10", "q10_model"), ("q90", "q90_model")]:
            reg = p1._new_regressor(kind)
            p1._fit_regressor(reg, X_tr, y_tr, X_te, y_te)
            m[key] = reg
        models[pos] = m
    return models


def predict(models: dict, rows: pd.DataFrame) -> pd.DataFrame:
    out = rows.copy()
    out["pred"] = 0.0
    out["lo"] = 0.0
    out["hi"] = 0.0
    for pos, m in models.items():
        mask = out["position"] == pos
        if not mask.any():
            continue
        X = out.loc[mask].reindex(columns=m["features"]).fillna(0)
        med = np.clip(m["model"].predict(X), 0, None)
        lo = np.clip(m["q10_model"].predict(X), 0, None)
        hi = np.clip(m["q90_model"].predict(X), 0, None)
        if m["cv_degraded"]:
            naive = np.clip(out.loc[mask, "roll3_pts"].fillna(0).values, 0, None)
            med = 0.6 * med + 0.4 * naive
            lo = 0.6 * lo + 0.4 * naive * 0.6
            hi = 0.6 * hi + 0.4 * naive * 1.4
        out.loc[mask, "pred"], out.loc[mask, "lo"], out.loc[mask, "hi"] = med, lo, hi
    # expected_pts as in compute_expected_pts, with chance_of_playing = 100
    p_full = (out["roll3_mins"].fillna(0).clip(0, 90) / 90.0) ** 0.7
    out["xpts"] = out["pred"] * (0.30 + 0.70 * p_full)
    return out


# ── Walk forward ──────────────────────────────────────────────────────────────

FORM_COLS = ["roll3_pts", "roll5_pts", "roll3_mins", "roll3_goals", "roll3_assists", "roll3_clean",
             "roll3_bonus", "roll3_threat", "roll3_creativity", "roll3_influence", "roll3_saves",
             "roll3_yellows", "ewm3_pts", "ewm5_pts", "ewm3_mins", "ewm3_goals", "ewm3_assists",
             "ewm3_threat", "ewm3_creativity", "games_played", "home_ratio", "price_change", "pts_per_90"]


def baselines(hist_before: pd.DataFrame, rows_k: pd.DataFrame, deadline: pd.Timestamp) -> pd.DataFrame:
    g = hist_before.sort_values(["round", "kickoff_time"]).groupby("player_id")
    last5 = g["total_points"].apply(lambda s: s.tail(5).mean())
    tot_pts = g["total_points"].sum()
    tot_min = g["minutes"].sum()
    recent_min = g["minutes"].apply(lambda s: s.tail(3).mean())
    ppg90 = np.where(tot_min > 0, tot_pts / tot_min.replace(0, np.nan) * 90, 0.0)
    ppg90 = pd.Series(ppg90, index=tot_pts.index) * (recent_min.clip(0, 90) / 90.0)
    recent = hist_before[hist_before["kickoff_time"] >= deadline - pd.Timedelta(days=30)]
    form = recent.groupby("player_id")["total_points"].mean()
    b = pd.DataFrame({"last5": last5, "ppg90": ppg90, "fplform": form}).fillna(0.0)
    return rows_k.join(b, on="player_id")


def run():
    df, deadlines = build_history()
    print(f"history rows {len(df)}, players {df.player_id.nunique()}, rounds {df['round'].min()}-{df['round'].max()}")
    per_player = []
    for k in range(FIRST_K, LAST_K + 1):
        avail = df[df["round"] < k].copy()
        opp = avail.groupby("opponent_team")["goals_scored"].mean().to_dict()
        avail["opp_strength"] = avail["opponent_team"].map(opp).fillna(1.0)
        models = train_position_models(avail)

        rows_k = df[df["round"] == k].copy()
        rows_k["opp_strength"] = rows_k["opponent_team"].map(opp).fillna(1.0)

        # fixed: GW k's own pre-match features
        fixed = predict(models, rows_k)

        # prod: form features from the player's latest row before k (stale by one GW)
        latest = avail.sort_values(["round", "kickoff_time"]).groupby("player_id").tail(1)
        prod_rows = rows_k.drop(columns=FORM_COLS).merge(
            latest[["player_id"] + FORM_COLS], on="player_id", how="left")
        prod = predict(models, prod_rows)

        res = rows_k[["player_id", "player_name", "position", "team_name", "round", "total_points",
                      "minutes", "price"]].copy()
        res["active"] = rows_k["roll3_mins"].fillna(0).values > 0
        res["fixed_xpts"], res["fixed_pred"] = fixed["xpts"].values, fixed["pred"].values
        res["fixed_lo"], res["fixed_hi"] = fixed["lo"].values, fixed["hi"].values
        res["prod_xpts"], res["prod_pred"] = prod["xpts"].values, prod["pred"].values
        res["prod_lo"], res["prod_hi"] = prod["lo"].values, prod["hi"].values
        res = baselines(df[df["round"] < k], res, deadlines[k])
        # double gameweeks: one row per player per GW
        num = [c for c in res.columns if c not in ("player_id", "player_name", "position", "team_name",
                                                   "round", "price", "active")]
        res = res.groupby(["player_id", "player_name", "position", "team_name", "round"], as_index=False).agg(
            {**{c: "sum" for c in num}, "price": "first", "active": "max"})
        per_player.append(res)
        print(f"GW{k}: trained {len(models)} position models; {len(res)} player rows; "
              f"cv_degraded={[p[:3] for p, m in models.items() if m['cv_degraded']]}")
    pp = pd.concat(per_player, ignore_index=True)
    pp.to_csv(OUT / "walk_forward_predictions.csv", index=False)
    return pp, df


PREDICTORS = ["prod_xpts", "fixed_xpts", "last5", "ppg90", "fplform"]


def metrics(pp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (k, pos), g in pp.groupby(["round", "position"]):
        for subset, gg in [("all", g), ("active", g[g["active"]])]:
            if len(gg) < 5:
                continue
            for pred in PREDICTORS:
                rho = spearmanr(gg[pred], gg["total_points"]).correlation
                rows.append({"round": k, "position": pos, "subset": subset, "predictor": pred,
                             "mae": float((gg[pred] - gg["total_points"]).abs().mean()),
                             "spearman": float(rho) if rho == rho else np.nan, "n": len(gg)})
    return pd.DataFrame(rows)


def top20(pp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k, g in pp.groupby("round"):
        actual_top = set(g.nlargest(20, "total_points")["player_id"])
        for pred in PREDICTORS:
            pick = set(g.nlargest(20, pred)["player_id"])
            rows.append({"round": k, "predictor": pred, "hit_rate": len(pick & actual_top) / 20,
                         "picked_avg_pts": float(g[g.player_id.isin(pick)]["total_points"].mean())})
    return pd.DataFrame(rows)


def coverage(pp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for v in ["prod", "fixed"]:
        for pos, g in pp.groupby("position"):
            for subset, gg in [("all", g), ("active", g[g["active"]])]:
                inside = (gg["total_points"] >= gg[f"{v}_lo"]) & (gg["total_points"] <= gg[f"{v}_hi"])
                rows.append({"variant": v, "position": pos, "subset": subset,
                             "coverage": float(inside.mean()), "n": len(gg)})
    return pd.DataFrame(rows)


# ── Decisions for one team ────────────────────────────────────────────────────

def team_decisions(pp: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    hist = get(f"entry/{TEAM_ID}/history/", max_age_hours=12)
    bank = {r["event"]: r["bank"] / 10 for r in hist["current"]}
    chips = {c["event"]: c["name"] for c in hist.get("chips", [])}
    pts = pp.set_index(["round", "player_id"])["total_points"]
    cap_rows, tr_rows = [], []
    for k in range(FIRST_K, LAST_K + 1):
        picks_k = get(f"entry/{TEAM_ID}/event/{k}/picks/", max_age_hours=24 * 30)["picks"]
        squad = [p["element"] for p in picks_k]
        user_cap = next(p["element"] for p in picks_k if p["is_captain"])
        g = pp[(pp["round"] == k) & (pp["player_id"].isin(squad))]
        if g.empty:
            continue
        best = g["total_points"].max()
        row = {"round": k, "best_in_squad": best,
               "user_captain": float(pts.get((k, user_cap), 0.0))}
        for pred in PREDICTORS:
            row[pred] = float(g.loc[g[pred].idxmax(), "total_points"])
        cap_rows.append(row)

        # Recommended single transfer before GW k (squad = GW k-1 picks), as the app ranks it:
        # best next-GW gain on the predictor, same position, within bank, max 3 per club.
        if k - 1 < 1 or chips.get(k) in ("wildcard", "freehit"):
            continue
        prev = [p["element"] for p in get(f"entry/{TEAM_ID}/event/{k - 1}/picks/", max_age_hours=24 * 30)["picks"]]
        gk = pp[pp["round"] == k]
        mine = gk[gk["player_id"].isin(prev)]
        others = gk[~gk["player_id"].isin(prev)]
        clubs = mine["team_name"].value_counts()
        b = bank.get(k - 1, 0.0)
        for pred in PREDICTORS:
            best_gain, best_pair = -1e9, None
            for _, o in mine.iterrows():
                cand = others[(others["position"] == o["position"])
                              & (others["price"].round(1) <= round(o["price"] + b, 1))]
                cand = cand[cand["team_name"].map(lambda t: clubs.get(t, 0) - (t == o["team_name"]) < 3)]
                if cand.empty:
                    continue
                i = cand[pred].idxmax()
                gain = cand.loc[i, pred] - o[pred]
                if gain > best_gain:
                    best_gain, best_pair = gain, (o["player_id"], cand.loc[i, "player_id"])
            if best_pair is None:
                continue
            out_id, in_id = best_pair
            g1 = float(pts.get((k, in_id), 0) - pts.get((k, out_id), 0))
            g3 = (float(sum(pts.get((j, in_id), 0) - pts.get((j, out_id), 0) for j in range(k, k + 3)))
                  if k + 2 <= LAST_K else np.nan)
            tr_rows.append({"round": k, "predictor": pred, "out": out_id, "in": in_id,
                            "pred_gain": round(float(best_gain), 2), "actual_gain_1gw": g1, "actual_gain_3gw": g3})
    return pd.DataFrame(cap_rows), pd.DataFrame(tr_rows)


def main():
    pp, _ = run()
    m = metrics(pp)
    t = top20(pp)
    c = coverage(pp)
    caps, trs = team_decisions(pp)
    m.to_csv(OUT / "wf_metrics.csv", index=False)
    t.to_csv(OUT / "wf_top20.csv", index=False)
    c.to_csv(OUT / "wf_coverage.csv", index=False)
    caps.to_csv(OUT / "wf_captain.csv", index=False)
    trs.to_csv(OUT / "wf_transfers.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n== MAE / Spearman by position (mean over GWs), active players ==")
    print(m[m.subset == "active"].pivot_table(index="position", columns="predictor",
                                               values=["mae", "spearman"]).round(3))
    print("\n== MAE / Spearman, all players ==")
    print(m[m.subset == "all"].pivot_table(index="position", columns="predictor",
                                            values=["mae", "spearman"]).round(3))
    print("\n== Top-20 hit rate (mean over GWs) ==")
    print(t.groupby("predictor")[["hit_rate", "picked_avg_pts"]].mean().round(3))
    print("\n== q10-q90 interval coverage ==")
    print(c.pivot_table(index="position", columns=["variant", "subset"], values="coverage").round(3))
    print("\n== Captain (team 5558831): avg actual captain points ==")
    print(caps.drop(columns="round").mean().round(2))
    print("\n== Recommended transfer: mean actual gain ==")
    print(trs.groupby("predictor")[["pred_gain", "actual_gain_1gw", "actual_gain_3gw"]].mean().round(2))


if __name__ == "__main__":
    main()
