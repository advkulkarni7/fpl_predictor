"""Tables for docs/SEASON_REPORT.md from the cached FPL API data and the May 2026 data/ snapshot.

Run after pull_data.py and build_players.py. Writes analysis/out/season_tables.md.
"""
import io
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = HERE / "cache"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
MAY_2026_COMMIT = "6d43d98"  # data/ at 2026-05-31, end of 2025/26 (GW38)


def load(name):
    return json.loads((CACHE / name).read_text(encoding="utf-8"))


def md(df, floatfmt=2):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].round(floatfmt)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r) + " |"
            for r in df.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def main():
    boot = load("bootstrap-static.json")
    fx = pd.DataFrame(load("fixtures.json"))
    teams = {t["id"]: t["name"] for t in boot["teams"]}
    short = {t["id"]: t["short_name"] for t in boot["teams"]}
    P = pd.read_csv(HERE / "players_gw15.csv")
    out = []

    # Deadlines GW15-25
    ev = pd.DataFrame(boot["events"])[["id", "deadline_time", "finished", "is_current", "is_next"]]
    out.append("## Deadlines\n" + md(ev[(ev.id >= 15) & (ev.id <= 25)]))

    # League table from finished fixtures + team xG/xGA from player history sums
    done = fx[fx["finished"] == True]
    rows = []
    for tid in teams:
        h = done[done.team_h == tid]
        a = done[done.team_a == tid]
        gf = h.team_h_score.sum() + a.team_a_score.sum()
        ga = h.team_a_score.sum() + a.team_h_score.sum()
        w = (h.team_h_score > h.team_a_score).sum() + (a.team_a_score > a.team_h_score).sum()
        d = (h.team_h_score == h.team_a_score).sum() + (a.team_a_score == a.team_h_score).sum()
        played = len(h) + len(a)
        cs = (h.team_a_score == 0).sum() + (a.team_h_score == 0).sum()
        rows.append({"team": teams[tid], "P": played, "W": w, "D": d, "L": played - w - d,
                     "GF": gf, "GA": ga, "GD": gf - ga, "Pts": 3 * w + d, "CS": cs})
    table = pd.DataFrame(rows)
    # team xG / xGC: sum player xG; xGC from the GK/defender-level per-match value (max per match)
    xg_rows = []
    for e in boot["elements"]:
        p = CACHE / f"element-summary__{e['id']}.json"
        if not p.exists():
            continue
        for r in load(p.name)["history"]:
            xg_rows.append({"team": teams[e["team"]], "fixture": r["fixture"], "xg": float(r["expected_goals"]),
                            "xgc": float(r["expected_goals_conceded"]), "minutes": r["minutes"]})
    xg = pd.DataFrame(xg_rows)
    team_xg = xg.groupby("team")["xg"].sum()
    # xGC: per fixture take the value of the player with most minutes (team-level figure)
    xgc = (xg.sort_values("minutes").groupby(["team", "fixture"]).tail(1).groupby("team")["xgc"].sum())
    table["xG"] = table.team.map(team_xg).round(1)
    table["xGA"] = table.team.map(xgc).round(1)
    table = table.sort_values(["Pts", "GD", "GF"], ascending=False).reset_index(drop=True)
    table.index += 1
    table.insert(0, "Pos", table.index)
    out.append("## Table after GW15 (computed from finished fixtures)\n" + md(table, 1))

    # Form last 5 GWs (GW11-15)
    last5 = done[done.event >= 11]
    f_rows = []
    for tid in teams:
        h = last5[last5.team_h == tid]
        a = last5[last5.team_a == tid]
        pts = 3 * ((h.team_h_score > h.team_a_score).sum() + (a.team_a_score > a.team_h_score).sum()) + \
            (h.team_h_score == h.team_a_score).sum() + (a.team_a_score == a.team_h_score).sum()
        f_rows.append({"team": teams[tid], "pts_last5": pts,
                       "GF_last5": h.team_h_score.sum() + a.team_a_score.sum(),
                       "GA_last5": h.team_a_score.sum() + a.team_h_score.sum()})
    form = pd.DataFrame(f_rows).sort_values("pts_last5", ascending=False)
    out.append("## Team form GW11-15\n" + md(form))

    # Top players by position
    cols = ["web_name", "team", "price", "points", "pts_per_m", "pts_per90", "xgi_per90",
            "defensive_contribution", "dc_points_matches", "minutes", "selected_pct"]
    for pos in ["GKP", "DEF", "MID", "FWD"]:
        g = P[(P.position == pos) & (P.minutes >= 450)]
        out.append(f"## Top {pos} by points (450+ min)\n" + md(g.nlargest(10, "points")[cols]))
        out.append(f"## Top {pos} by points per £m (450+ min)\n" + md(g.nlargest(8, "pts_per_m")[cols]))
    # DC leaders
    g = P[P.position.isin(["DEF", "MID", "FWD"]) & (P.minutes >= 450)]
    out.append("## Defensive contribution leaders (matches hitting the threshold)\n" +
               md(g.nlargest(12, "dc_points_matches")[["web_name", "team", "position", "price",
                                                      "dc_points_matches", "dc_per90", "minutes", "selected_pct"]]))
    # Over/under performers
    g = P[(P.minutes >= 450) & P.position.isin(["MID", "FWD", "DEF"])].copy()
    g["gi_minus_xgi"] = (g.goals + g.assists) - g.xgi
    oc = ["web_name", "team", "position", "goals", "assists", "xg", "xa", "gi_minus_xgi", "price", "selected_pct"]
    out.append("## Over-performers (goals+assists minus xGI)\n" + md(g.nlargest(10, "gi_minus_xgi")[oc], 1))
    out.append("## Under-performers (likely to improve if minutes hold)\n" + md(g.nsmallest(10, "gi_minus_xgi")[oc], 1))
    # Minutes / rotation risk among popular players
    g = P[(P.selected_pct >= 5)].copy()
    g["mins_per_start_last5"] = (g.mins_last5 / g.starts_last5.replace(0, np.nan)).round(0)
    g["rotation_flag"] = (g.starts_last5 <= 3) | (g.mins_last5 < 300)
    rc = ["web_name", "team", "position", "selected_pct", "starts_last5", "mins_last5", "status", "chance_next", "news"]
    out.append("## Rotation / minutes risk among players owned by 5%+\n" + md(g[g.rotation_flag].sort_values("selected_pct", ascending=False)[rc]))
    # Injuries / suspensions (API status at pull time)
    g = P[(P.status != "a") & (P.selected_pct >= 1.0)].sort_values("selected_pct", ascending=False)
    out.append("## Flagged players owned by 1%+ (FPL API status at pull time)\n" +
               md(g[["web_name", "team", "position", "status", "chance_next", "selected_pct", "news"]].head(40)))
    # Price movers
    pc = ["web_name", "team", "position", "price", "price_change_start", "points", "selected_pct"]
    out.append("## Biggest risers since GW1\n" + md(P.nlargest(12, "price_change_start")[pc], 1))
    out.append("## Biggest fallers since GW1\n" + md(P.nsmallest(12, "price_change_start")[pc], 1))
    # Ownership and transfers
    tc = ["web_name", "team", "position", "price", "selected_pct", "net_transfers_gw", "points"]
    out.append("## Most owned\n" + md(P.nlargest(15, "selected_pct")[tc]))
    out.append("## Most transferred in this GW (net)\n" + md(P.nlargest(10, "net_transfers_gw")[tc]))
    out.append("## Most transferred out this GW (net)\n" + md(P.nsmallest(10, "net_transfers_gw")[tc]))
    # Set pieces from the API
    sp = []
    for tid, tname in teams.items():
        t = P[P.team == tname]
        def order(col):
            g = t[t[col].notna()].sort_values(col)
            return ", ".join(f"{r.web_name}({int(getattr(r, col))})" for r in g.itertuples())
        sp.append({"team": tname, "penalties": order("penalties_order"),
                   "corners/indirect": order("corners_order"), "direct FK": order("direct_fk_order")})
    out.append("## Set-piece order (FPL API, 1 = first choice)\n" + md(pd.DataFrame(sp)))

    # Fixtures GW16-25: FDR per team per GW + averages for swings
    fut = fx[(fx.event >= 16) & (fx.event <= 25)]
    grid = {tid: {} for tid in teams}
    for _, f in fut.iterrows():
        grid[f.team_h].setdefault(f.event, []).append(f"{short[f.team_a]}(H){f.team_h_difficulty}")
        grid[f.team_a].setdefault(f.event, []).append(f"{short[f.team_h]}(a){f.team_a_difficulty}")
    fdr_rows = []
    for tid in teams:
        r = {"team": short[tid]}
        vals_a, vals_b = [], []
        for gw in range(16, 26):
            cell = grid[tid].get(gw, [])
            r[f"GW{gw}"] = " ".join(cell) if cell else "BLANK"
            ds = [int(c[-1]) for c in cell]
            (vals_a if gw <= 20 else vals_b).extend(ds if ds else [6])
        r["avg16-20"] = round(np.mean(vals_a), 2)
        r["avg21-25"] = round(np.mean(vals_b), 2)
        r["swing"] = round(r["avg21-25"] - r["avg16-20"], 2)
        fdr_rows.append(r)
    fdr = pd.DataFrame(fdr_rows).sort_values("avg16-20")
    out.append("## Fixtures GW16-25 (opponent, H/a, FDR)\n" + md(fdr))
    counts = fut.groupby("event").size()
    out.append("## Fixture counts per GW (10 = normal)\n" + md(counts.rename("fixtures").reset_index()))

    # Last season comparison (May 2026 data/ snapshot)
    raw = subprocess.run(["git", "show", f"{MAY_2026_COMMIT}:data/fpl_predictions.csv"], cwd=ROOT,
                         capture_output=True, check=True).stdout
    old = pd.read_csv(io.BytesIO(raw))
    full = {e["id"]: f"{e['first_name']} {e['second_name']}" for e in boot["elements"]}
    P["full_name"] = P["id"].map(full)
    pos_long = {"GKP": "Goalkeeper", "DEF": "Defender", "MID": "Midfielder", "FWD": "Forward"}
    P["position_long"] = P.position.map(pos_long)
    old_names, new_names = set(old.player_name), set(P.full_name)
    old_teams, new_teams = set(old.team_name), set(P.team)
    out.append("## Teams: promoted (new this season) / relegated (gone)\n"
               f"- New: {', '.join(sorted(new_teams - old_teams))}\n- Gone: {', '.join(sorted(old_teams - new_teams))}")
    both = P.merge(old[["player_name", "position", "team_name", "price"]].rename(
        columns={"player_name": "full_name", "position": "pos_old", "team_name": "team_old", "price": "price_old"}),
        on="full_name", how="inner")
    moved_pos = both[both.position_long != both.pos_old]
    out.append(f"## Position changes vs May 2026 (matched by full name: {len(both)} players)\n" +
               md(moved_pos[["web_name", "team", "pos_old", "position_long", "price", "selected_pct"]]))
    moved_team = both[both.team != both.team_old]
    out.append(f"## Players who changed club (matched by name; {len(moved_team)})\n" +
               md(moved_team.sort_values("points", ascending=False)[["web_name", "team_old", "team", "position", "price", "points"]].head(30)))
    newcomers = P[~P.full_name.isin(old_names)]
    out.append(f"## New to FPL this season (not in the May 2026 file; {len(newcomers)}), top by points\n" +
               md(newcomers.nlargest(20, "points")[["web_name", "team", "position", "price", "points", "minutes"]]))
    departed = old[~old.player_name.isin(new_names)]
    top_dep = departed.sort_values("price", ascending=False).head(20)
    out.append(f"## Departed (in May 2026 file, not now; {len(departed)}), most expensive\n" +
               md(top_dep[["player_name", "team_name", "position", "price"]]))
    both["start_vs_end"] = (both.price - both.price_change_start) - both.price_old
    out.append("## Start price vs end of 2025/26 price, biggest increases\n" +
               md(both.nlargest(12, "start_vs_end")[["web_name", "team", "position", "price_old", "price", "price_change_start", "start_vs_end"]], 1))

    (OUT / "season_tables.md").write_text("\n\n".join(out), encoding="utf-8")
    print(f"wrote {OUT / 'season_tables.md'}")


if __name__ == "__main__":
    main()
