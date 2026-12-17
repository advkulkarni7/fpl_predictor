"""Independent GW16 projections for the briefing: the corrected model (features include GW15)
and the ppg90 baseline, both scaled by today's chance_of_playing.

Run after pull_data.py. Writes analysis/out/gw16_projections.csv and prints team 5558831's view.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import walk_forward as wf  # noqa: E402
from fpl_cache import get  # noqa: E402

TEAM_ID = 5558831
NEXT = 16


def main():
    boot = wf.load("bootstrap-static.json")
    fx = pd.DataFrame(wf.load("fixtures.json"))
    teams = {t["id"]: t["short_name"] for t in boot["teams"]}
    pos_map = {p["id"]: p["singular_name"] for p in boot["element_types"]}
    el = {e["id"]: e for e in boot["elements"]}

    # Raw histories + one synthetic GW16 row per fixture, then the production feature formulas.
    nxt = fx[fx["event"] == NEXT]
    frames = []
    for e in boot["elements"]:
        p = wf.CACHE / f"element-summary__{e['id']}.json"
        if not p.exists():
            continue
        h = pd.DataFrame(wf.load(p.name)["history"])
        if h.empty:
            continue
        games = nxt[(nxt.team_h == e["team"]) | (nxt.team_a == e["team"])]
        add = []
        for _, g in games.iterrows():
            home = g.team_h == e["team"]
            add.append({"round": NEXT, "kickoff_time": g.kickoff_time, "was_home": home,
                        "opponent_team": g.team_a if home else g.team_h, "value": e["now_cost"],
                        "fixture": g.id})
        h = pd.concat([h, pd.DataFrame(add)], ignore_index=True)
        for c in ["total_points", "minutes", "goals_scored", "assists", "clean_sheets", "bonus", "threat",
                  "creativity", "influence", "saves", "yellow_cards"]:
            h[c] = pd.to_numeric(h[c], errors="coerce")
        h = wf.engineer(h)
        h["player_id"], h["player_name"] = e["id"], e["web_name"]
        h["position"], h["team"] = pos_map[e["element_type"]], teams[e["team"]]
        h["team_name"] = h["team"]
        frames.append(h)
    df = pd.concat(frames, ignore_index=True)
    df["kickoff_time"] = pd.to_datetime(df["kickoff_time"], utc=True)

    past = df[df["round"] < NEXT].copy()
    opp = past.groupby("opponent_team")["goals_scored"].mean().to_dict()
    past["opp_strength"] = past["opponent_team"].map(opp).fillna(1.0)
    models = wf.train_position_models(past)
    rows = df[df["round"] == NEXT].copy()
    rows["opp_strength"] = rows["opponent_team"].map(opp).fillna(1.0)
    pred = wf.predict(models, rows)

    # ppg90 baseline from GW1-15
    g = past.groupby("player_id")
    tot_pts, tot_min = g["total_points"].sum(), g["minutes"].sum()
    recent = g["minutes"].apply(lambda s: s.tail(3).mean())
    ppg90 = (tot_pts / tot_min.replace(0, np.nan) * 90).fillna(0) * (recent.clip(0, 90) / 90)

    out = pred.groupby(["player_id", "player_name", "position", "team"], as_index=False).agg(
        fixed_xpts=("xpts", "sum"), lo=("lo", "sum"), hi=("hi", "sum"))
    out["opp16"] = out["player_id"].map(
        rows.groupby("player_id").apply(lambda r: " ".join(
            f"{teams[int(o)]}({'H' if hm else 'a'})" for o, hm in zip(r.opponent_team, r.was_home))))
    out["ppg90"] = out["player_id"].map(ppg90).fillna(0)
    chance = out["player_id"].map(lambda i: el[i]["chance_of_playing_next_round"])
    out["chance"] = chance.fillna(100)
    out["fixed_xpts"] *= out["chance"] / 100
    out["ppg90"] *= out["chance"] / 100
    out["price"] = out["player_id"].map(lambda i: el[i]["now_cost"] / 10)
    out["news"] = out["player_id"].map(lambda i: el[i]["news"])
    out = out.round(2).sort_values("fixed_xpts", ascending=False)
    out.to_csv(wf.OUT / "gw16_projections.csv", index=False)

    picks = get(f"entry/{TEAM_ID}/event/15/picks/", max_age_hours=6)["picks"]
    squad = out[out.player_id.isin([p["element"] for p in picks])]
    pd.set_option("display.width", 220)
    cols = ["player_name", "position", "team", "price", "opp16", "fixed_xpts", "ppg90", "lo", "hi", "chance", "news"]
    print("== Team 5558831 squad, GW16 ==")
    print(squad[cols].to_string(index=False))
    for name in ["Gabriel", "Calvert-Lewin", "Mukiele", "Branthwaite", "Calafiori", "Kostoulas", "Konsa",
                 "Van Hecke", "Muharemović", "Hill", "Ødegaard", "Saliba", "Timber", "N.Jackson", "Barry",
                 "Thiago", "Isak", "Ajayi", "Silva"]:
        r = out[out.player_name == name]
        if not r.empty:
            print(r[cols].to_string(index=False, header=False))
    for pos in ["Goalkeeper", "Defender", "Midfielder", "Forward"]:
        print(f"\n== Top {pos}s GW16 (corrected model) ==")
        print(out[out.position == pos].head(8)[cols].to_string(index=False))


if __name__ == "__main__":
    main()
