"""Build the per-player table for GW1-15 of 2026/27 -> analysis/players_gw15.csv.

Inputs: analysis/cache/ (run pull_data.py first). One row per player.
Defensive-contribution (DC) points are recounted per match from the CBI(T)(R) totals
using the 2025/26 thresholds (DEF >= 10, MID/FWD >= 12, 2 pts, GK none); see
docs/SEASON_REPORT.md for the 2026/27 rule check.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
LAST_GW = 15
NEXT_GWS = list(range(16, 21))
DC_THRESHOLD = {"DEF": 10, "MID": 12, "FWD": 12}


def load(name):
    return json.loads((CACHE / name).read_text(encoding="utf-8"))


def per90(x, mins):
    return np.where(mins > 0, x / mins * 90, np.nan)


def main():
    boot = load("bootstrap-static.json")
    fixtures = pd.DataFrame(load("fixtures.json"))
    teams = {t["id"]: t for t in boot["teams"]}
    pos = {p["id"]: p["singular_name_short"] for p in boot["element_types"]}

    # Next-5 FDR and fixture counts per team (GW16-20).
    nxt = fixtures[fixtures["event"].isin(NEXT_GWS)]
    fdr_rows = []
    for _, f in nxt.iterrows():
        fdr_rows.append((f["team_h"], f["event"], f["team_h_difficulty"]))
        fdr_rows.append((f["team_a"], f["event"], f["team_a_difficulty"]))
    fdr = pd.DataFrame(fdr_rows, columns=["team", "gw", "fdr"])
    team_next = fdr.groupby("team").agg(next5_fdr=("fdr", "mean"), next5_fixtures=("fdr", "size"))

    rows = []
    for e in boot["elements"]:
        p = CACHE / f"element-summary__{e['id']}.json"
        hist = pd.DataFrame(load(p.name)["history"]) if p.exists() else pd.DataFrame()
        past = load(p.name).get("history_past", []) if p.exists() else []
        last_season = next((s for s in past if s.get("season_name") == "2025/26"), None)
        position = pos[e["element_type"]]

        mins = float(e["minutes"])
        r = {
            "id": e["id"], "web_name": e["web_name"],
            "name": f"{e['first_name']} {e['second_name']}",
            "team": teams[e["team"]]["name"], "position": position,
            "price": e["now_cost"] / 10,
            "price_change_start": e["cost_change_start"] / 10,
            "price_change_gw": e["cost_change_event"] / 10,
            "status": e["status"], "chance_next": e["chance_of_playing_next_round"],
            "news": e["news"],
            "minutes": mins, "starts": e["starts"],
            "points": e["total_points"], "ppg": float(e["points_per_game"]),
            "goals": e["goals_scored"], "assists": e["assists"],
            "xg": float(e["expected_goals"]), "xa": float(e["expected_assists"]),
            "xgi": float(e["expected_goal_involvements"]),
            "xgc": float(e["expected_goals_conceded"]),
            "clean_sheets": e["clean_sheets"], "saves": e["saves"],
            "defensive_contribution": e["defensive_contribution"],
            "bonus": e["bonus"], "bps": e["bps"],
            "selected_pct": float(e["selected_by_percent"]),
            "transfers_in_gw": e["transfers_in_event"], "transfers_out_gw": e["transfers_out_event"],
            "net_transfers_gw": e["transfers_in_event"] - e["transfers_out_event"],
            "net_transfers_season": e["transfers_in"] - e["transfers_out"],
            "fpl_form": float(e["form"]),
            "penalties_order": e.get("penalties_order"),
            "corners_order": e.get("corners_and_indirect_freekicks_order"),
            "direct_fk_order": e.get("direct_freekicks_order"),
        }
        if not hist.empty:
            hist = hist[hist["round"] <= LAST_GW]
            thr = DC_THRESHOLD.get(position)
            r["dc_points_matches"] = int((hist["defensive_contribution"] >= thr).sum()) if thr else 0
            last5 = hist[hist["round"] > LAST_GW - 5]
            r["pts_last5"] = int(last5["total_points"].sum())
            r["mins_last5"] = int(last5["minutes"].sum())
            r["starts_last5"] = int(last5["starts"].sum())
            r["xgi_last5"] = float(last5["expected_goal_involvements"].astype(float).sum())
        else:
            r.update(dc_points_matches=0, pts_last5=0, mins_last5=0, starts_last5=0, xgi_last5=0.0)
        tn = team_next.loc[e["team"]] if e["team"] in team_next.index else None
        r["next5_fdr"] = round(float(tn["next5_fdr"]), 2) if tn is not None else np.nan
        r["next5_fixtures"] = int(tn["next5_fixtures"]) if tn is not None else 0
        if last_season:
            r["pts_2526"] = last_season["total_points"]
            r["mins_2526"] = last_season["minutes"]
            r["end_price_2526"] = last_season["end_cost"] / 10
        rows.append(r)

    df = pd.DataFrame(rows)
    m = df["minutes"].astype(float)
    df["pts_per90"] = per90(df["points"], m)
    df["xg_per90"] = per90(df["xg"], m)
    df["xa_per90"] = per90(df["xa"], m)
    df["xgi_per90"] = per90(df["xgi"], m)
    df["dc_per90"] = per90(df["defensive_contribution"], m)
    df["pts_per_m"] = df["points"] / df["price"]
    df["goals_minus_xg"] = df["goals"] - df["xg"]
    df["assists_minus_xa"] = df["assists"] - df["xa"]
    df["minutes_share"] = m / (LAST_GW * 90)
    for c in ["pts_per90", "xg_per90", "xa_per90", "xgi_per90", "dc_per90", "pts_per_m",
              "goals_minus_xg", "assists_minus_xa", "minutes_share"]:
        df[c] = df[c].round(3)
    df = df.sort_values("points", ascending=False)
    out = HERE / "players_gw15.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out} ({len(df)} players, {df.shape[1]} columns)")


if __name__ == "__main__":
    main()
