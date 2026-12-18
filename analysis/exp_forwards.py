"""Phase 2 item 6, step 1: why are top forwards under-projected? (diagnosis only, no model change)

For the forwards the production prediction ranks highest each GW (top 10, and every forward in a
GW's overall top 50), on both seasons, compare actual with predicted:
  - final production prediction vs each source after its rescale (v2, old, per-90): the mix / rescale
  - v2 components: appearance points (minutes), goals, assists, bonus, clean sheets/cards
  - goals: predicted xG vs the players' actual xG vs actual goals (xG share vs finishing)
  - penalties missed (FPL has no penalties-scored column; Understat covers taken, see step 2)

  .venv\\Scripts\\python analysis\\exp_forwards.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
warnings.filterwarnings("ignore")
import fpl_model_v2 as mv  # noqa: E402
import backtest as bt  # noqa: E402
from evaluate_change import _table, app_mix  # noqa: E402

OUT = HERE / "out"
SEASONS = ["2025-26", "2026-27"]
COMP = ["pts_app", "pts_goals", "pts_assists", "pts_cs", "pts_gc", "pts_bonus", "pts_cards", "pts_dc"]


def v2_rows(season):
    d = bt.data_for(season)
    m = mv.ModelV2(d)
    out = []
    for k in bt.SEASONS[season]["k"]:
        if k not in d.deadlines:
            continue
        r, _ = m.predict_gw(k, odds_weight=0.75)
        keep = ["player_id", "pos", "xpts", "xg", "xa", "p_60", "p_app", "share_xg", "lam_for", "minutes",
                "goals_scored", "assists", "bonus", "expected_goals", "expected_assists", "total_points",
                "penalties_missed", "clean_sheets"] + COMP
        x = r[[c for c in keep if c in r.columns]].copy()
        x["round"] = k
        out.append(x)
    R = pd.concat(out, ignore_index=True)
    num = [c for c in R.columns if c not in ("player_id", "pos", "round")]
    R[num] = R[num].apply(pd.to_numeric, errors="coerce")
    agg = {c: "sum" for c in num}
    agg.update({"p_60": "mean", "p_app": "mean", "share_xg": "mean", "lam_for": "mean"})
    return R.groupby(["player_id", "pos", "round"]).agg(agg).reset_index()   # DGW -> one row


def main():
    rows = []
    for season in SEASONS:
        t = _table(season, OUT / f"cand_minutes_lean_v2_{season}.csv")
        t["final"] = app_mix(t)
        for src, col in [("v2", "v2"), ("old", "fixed_xpts"), ("ppg90", "ppg90")]:
            one = np.ones(len(t))
            act = t["active"].astype(bool).values
            out = np.zeros(len(t))
            for ps in mv.NEXT_GW_MIX:
                m = (t["pos"] == ps).values
                out[m] = mv.to_actual(t[col].values[m], ps, src, act[m], one[m])
            t[f"scaled_{src}"] = out
        V = v2_rows(season)
        t = t.merge(V.drop(columns=["pos", "total_points"]), on=["player_id", "round"], how="left")
        t["rank_all"] = t.groupby("round")["final"].rank(ascending=False)
        t["rank_pos"] = t.groupby(["round", "position"])["final"].rank(ascending=False)
        sets = {"top10 FWD": (t.position == "Forward") & (t.rank_pos <= 10),
                "FWD in top50": (t.position == "Forward") & (t.rank_all <= 50),
                "top10 MID": (t.position == "Midfielder") & (t.rank_pos <= 10),
                "top10 DEF": (t.position == "Defender") & (t.rank_pos <= 10)}
        for name, mask in sets.items():
            g = t[mask]
            n = len(g)
            act_pts = g.total_points.sum()
            row = {"season": season, "set": name, "rows": n,
                   "actual/final": round(act_pts / g.final.sum(), 3),
                   "actual/v2(scaled)": round(act_pts / g.scaled_v2.sum(), 3),
                   "actual/old(scaled)": round(act_pts / g.scaled_old.sum(), 3),
                   "actual/ppg90(scaled)": round(act_pts / g.scaled_ppg90.sum(), 3),
                   "actual/v2(raw)": round(act_pts / g.xpts.sum(), 3),
                   # components per row: predicted (v2 raw) vs actual
                   "app pred": round(g.pts_app.mean(), 2),
                   "app actual": round((np.where(g.minutes >= 60, 2, np.where(g.minutes > 0, 1, 0))).mean(), 2),
                   "goals pred": round(g.xg.mean(), 3), "xG actual": round(g.expected_goals.mean(), 3),
                   "goals actual": round(g.goals_scored.mean(), 3),
                   "assists pred": round(g.xa.mean(), 3), "xA actual": round(g.expected_assists.mean(), 3),
                   "assists actual": round(g.assists.mean(), 3),
                   "bonus pred": round(g.pts_bonus.mean(), 3), "bonus actual": round(g.bonus.mean(), 3),
                   "pens missed": int(g.penalties_missed.sum())}
            # share of the points gap by component (actual - predicted, raw v2 points)
            gpts = mv.GOAL_PTS["FWD"] if "FWD" in name else (mv.GOAL_PTS["MID"] if "MID" in name else mv.GOAL_PTS["DEF"])
            row["gap pts/row"] = round((g.total_points - g.xpts).mean(), 2)
            row["gap from goals"] = round(gpts * (g.goals_scored - g.xg).mean(), 2)
            row["  of which xG share"] = round(gpts * (g.expected_goals - g.xg).mean(), 2)
            row["  of which finishing"] = round(gpts * (g.goals_scored - g.expected_goals).mean(), 2)
            row["gap from assists"] = round(mv.ASSIST_PTS * (g.assists - g.xa).mean(), 2)
            row["gap from bonus"] = round((g.bonus - g.pts_bonus).mean(), 2)
            row["gap from minutes"] = round(row["app actual"] - row["app pred"], 2)
            rows.append(row)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "exp_forwards_diag.csv", index=False)
    pd.set_option("display.width", 250)
    print(R.T.to_string())


if __name__ == "__main__":
    main()
