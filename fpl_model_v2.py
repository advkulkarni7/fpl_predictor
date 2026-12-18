"""Model v2: points per fixture, built the way FPL scores them.

  1. Team model   - attack/defence ratings + home advantage from a goals/xG blend
                    (this season, time-decayed; last season as a prior; promoted
                    teams start at the relegated teams' average). Per fixture:
                    expected goals for each side, clean-sheet and to-score chances.
  2. Minutes      - logistic models for P(start), P(appear), P(60+) from recent
                    starts/minutes, last season's start rate and days of rest.
  3. Shares       - each player's share of team xG and xA while on the pitch,
                    blending the last 6 GWs (double weight), the season and last
                    season, shrunk to the position average.
  4. Points       - 2026/27 scoring: appearance, goals/assists by position, clean
                    sheets, goals conceded, saves, defensive-contribution
                    thresholds, bonus, cards. Monte Carlo for a q10-q90 range.

Every quantity for GW k uses only data from before GW k's deadline when called
through predict_gw(k, as_of=k). Live-only inputs (set-piece order, injury flags)
are applied only when live=True.
"""
from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "analysis" / "cache"          # analysis/backtest data (not used in production)
LS_DIR = CACHE / "vaastav_2025-26"

# ── 2026/27 scoring (unchanged from 2025/26 for these items) ─────────────────
GOAL_PTS = {"GKP": 10, "DEF": 6, "MID": 5, "FWD": 4}
CS_PTS = {"GKP": 4, "DEF": 4, "MID": 1, "FWD": 0}
ASSIST_PTS = 3
DC_THRESHOLD = {"DEF": 10, "MID": 12, "FWD": 12}   # 2 pts, capped; GKs not eligible
DC_PTS = 2
# Defensive contributions (Phase 2 item 4). "count": each player's CBIT (DEF) / CBIRT (MID, FWD)
# per 90, shrunk to the position, adjusted for the opponent and venue, turned into the chance of
# reaching the threshold with a negative binomial over his expected minutes. "rate": the old
# shrunk hit rate per 60+ appearance, the same in every fixture.
DC_MODEL = "rate"               # "count" failed the replay guardrail (MODEL_CHECK item 4): not in production
DC_PSEUDO_90S = 4.0             # prior pseudo-90s of the position's rate per 90
# Chosen on 2025/26 by threshold-hit log loss (checked on 2026/27, docs/MODEL_CHECK.md item 4)
DC_DISPERSION = {"DEF": 16.0, "MID": 50.0, "FWD": 20.0}   # negative-binomial size r (None = Poisson)
DC_MU_SCALE = {"DEF": 1.04, "MID": 1.0, "FWD": 1.0}      # expected-count scale (defenders ran 10% short)
DC_OPP = "team"                 # opponent/venue adjustment: "team" or None
DC_OPP_PSEUDO = 6.0             # prior pseudo-matches of an opponent factor of 1

# ── Hyper-parameters (chosen a priori, not tuned on the walk-forward) ────────
XG_WEIGHT = 0.6            # team-model target = 0.6 * xG + 0.4 * goals
HALF_LIFE_DAYS = 90        # time decay for this season's matches
PRIOR_STRENGTH = 6.0       # ridge pull of ratings towards last season's
LS_PRIOR_STRENGTH = 1.0    # light ridge when fitting last season itself
SHARE_PSEUDO_EXPOSURE = 2.0   # team-xG units of position-average prior in shares
RECENT_GWS = 6
W_RECENT, W_SEASON, W_LAST = 2.0, 1.0, 0.5
RATE_PSEUDO_APPS = 4.0     # prior pseudo-appearances for DC / bonus / card rates
N_SIMS = 1000
# Phase 2 item 3 switches (defaults = behaviour before item 3)
DEF_SHRINK = 0.0           # extra ridge pulling defence ratings towards the league average
CS_DISPERSION = None       # None = Poisson goals against; r = negative binomial (more 0s for high lambda)
SAVES_MODEL = "xg"         # "xg": saves per unit of opponent xG; "sot": shots-on-target model

POS_SHORT = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}


def _load_json(name):
    return json.loads((CACHE / name).read_text(encoding="utf-8"))


# ── Data ──────────────────────────────────────────────────────────────────────

@dataclass
class Data:
    boot: dict | None             # FPL bootstrap (current season only; None for past seasons)
    fixtures: pd.DataFrame        # this season, all fixtures
    pm: pd.DataFrame              # this season player-match rows
    tm: pd.DataFrame              # this season team-match rows (finished)
    ls_tm: pd.DataFrame           # last season team-match rows
    ls_player: pd.DataFrame       # last season per-player aggregates (by this season's id)
    team_names: dict
    deadlines: dict
    players: pd.DataFrame = None  # index player_id: pos, name
    odds: pd.DataFrame = None     # per fixture id: lam_h_mkt, lam_a_mkt (optional)
    season: str = ""              # e.g. "2026-27"


def load_data() -> Data:
    boot = _load_json("bootstrap-static.json")
    fx = pd.DataFrame(_load_json("fixtures.json"))
    fx["kickoff"] = pd.to_datetime(fx["kickoff_time"], utc=True)
    team_names = {t["id"]: t["name"] for t in boot["teams"]}
    deadlines = {e["id"]: pd.Timestamp(e["deadline_time"]) for e in boot["events"]}
    fx_by_id = fx.set_index("id")

    rows = []
    for e in boot["elements"]:
        p = CACHE / f"element-summary__{e['id']}.json"
        if not p.exists():
            continue
        h = pd.DataFrame(_load_json(p.name)["history"])
        if h.empty:
            continue
        h["player_id"] = e["id"]
        h["pos"] = POS_SHORT[e["element_type"]]
        rows.append(h)
    pm = pd.concat(rows, ignore_index=True)
    for c in ["expected_goals", "expected_assists", "expected_goals_conceded"]:
        pm[c] = pm[c].astype(float)
    pm["kickoff"] = pd.to_datetime(pm["kickoff_time"], utc=True)
    pm["team"] = np.where(pm["was_home"], pm["fixture"].map(fx_by_id["team_h"]),
                          pm["fixture"].map(fx_by_id["team_a"])).astype(int)

    # Team-match rows from finished fixtures, team xG = sum of players' xG.
    xg = pm.groupby(["fixture", "team"])["expected_goals"].sum()
    done = fx[fx["finished"] == True]
    tm = []
    for _, f in done.iterrows():
        for home in (True, False):
            t, o = (f.team_h, f.team_a) if home else (f.team_a, f.team_h)
            tm.append({"fixture": f.id, "event": f.event, "kickoff": f.kickoff, "team": t, "opp": o,
                       "home": home, "goals": f.team_h_score if home else f.team_a_score,
                       "conceded": f.team_a_score if home else f.team_h_score,
                       "xg": float(xg.get((f.id, t), 0.0))})
    tm = pd.DataFrame(tm)
    tm["xg_opp"] = tm.set_index(["fixture", "opp"]).index.map(
        tm.set_index(["fixture", "team"])["xg"]).values
    tm = _add_sot(tm, pm)

    players = pd.DataFrame([{"player_id": e["id"], "pos": POS_SHORT[e["element_type"]],
                             "name": f"{e['first_name']} {e['second_name']}"} for e in boot["elements"]]).set_index("player_id")
    ls_tm, ls_player = _load_last_season(players, LS_DIR)
    return Data(boot, fx, pm, tm, ls_tm, ls_player, team_names, deadlines, players, season="2026-27")


VAASTAV_POS = {"GK": "GKP", "GKP": "GKP", "DEF": "DEF", "MID": "MID", "FWD": "FWD", "AM": "MID"}


def load_vaastav_season(season: str, prior_season: str) -> Data:
    """A past season from vaastav/Fantasy-Premier-League (cached), with the season before as prior.
    Deadlines are approximated as 90 minutes before each GW's first kickoff."""
    d = CACHE / f"vaastav_{season}"
    m = pd.read_csv(d / "gws__merged_gw.csv")
    fx = pd.read_csv(d / "fixtures.csv")
    teams = pd.read_csv(d / "teams.csv")
    team_names = teams.set_index("id")["name"].to_dict()
    name_to_id = {v: k for k, v in team_names.items()}
    fx["kickoff"] = pd.to_datetime(fx["kickoff_time"], utc=True)
    fx = fx.dropna(subset=["event"]).copy()
    fx["event"] = fx["event"].astype(int)
    deadlines = (fx.groupby("event")["kickoff"].min() - pd.Timedelta(minutes=90)).to_dict()
    m = m.rename(columns={"element": "player_id"})
    m["pos"] = m["position"].map(VAASTAV_POS)
    m["team"] = m["team"].map(name_to_id)
    for c in ["expected_goals", "expected_assists", "expected_goals_conceded", "threat", "creativity", "influence"]:
        m[c] = pd.to_numeric(m[c], errors="coerce").fillna(0.0)
    if "defensive_contribution" not in m.columns:
        m["defensive_contribution"] = 0
    m["kickoff"] = pd.to_datetime(m["kickoff_time"], utc=True)
    pm = m.dropna(subset=["team", "pos"]).copy()
    pm["team"] = pm["team"].astype(int)
    xg = pm.groupby(["fixture", "team"])["expected_goals"].sum()
    tm = []
    for _, f in fx[fx["finished"] == True].iterrows():
        for home in (True, False):
            t, o = (f.team_h, f.team_a) if home else (f.team_a, f.team_h)
            tm.append({"fixture": f.id, "event": f.event, "kickoff": f.kickoff, "team": t, "opp": o,
                       "home": home, "goals": f.team_h_score if home else f.team_a_score,
                       "conceded": f.team_a_score if home else f.team_h_score,
                       "xg": float(xg.get((f.id, t), 0.0))})
    tm = pd.DataFrame(tm)
    tm["xg_opp"] = tm.set_index(["fixture", "opp"]).index.map(tm.set_index(["fixture", "team"])["xg"]).values
    tm = _add_sot(tm, pm)
    players = (pm.sort_values("kickoff").groupby("player_id").agg(pos=("pos", "last"), name=("name", "last")))
    ls_tm, ls_player = _load_last_season(players, CACHE / f"vaastav_{prior_season}")
    return Data(None, fx, pm, tm, ls_tm, ls_player, team_names, deadlines, players, season=season)


def _load_last_season(players, ls_dir):
    m = pd.read_csv(ls_dir / "gws__merged_gw.csv")
    fxl = pd.read_csv(ls_dir / "fixtures.csv")
    tl = pd.read_csv(ls_dir / "teams.csv")
    has_dc = "defensive_contribution" in m.columns
    if not has_dc:
        m["defensive_contribution"] = 0
    has_comp = {"clearances_blocks_interceptions", "tackles", "recoveries"}.issubset(m.columns)
    for c in ("clearances_blocks_interceptions", "tackles", "recoveries"):
        m[c] = pd.to_numeric(m[c], errors="coerce").fillna(0) if c in m.columns else 0
    m["cbit"] = m["clearances_blocks_interceptions"] + m["tackles"]
    m["rec"] = m["recoveries"]
    m["dc_min"] = m["minutes"] if has_comp else 0
    ls_names = tl.set_index("id")["name"].to_dict()
    m["expected_goals"] = m["expected_goals"].astype(float)
    m["expected_assists"] = m["expected_assists"].astype(float)
    m["kickoff"] = pd.to_datetime(m["kickoff_time"], utc=True)
    xg = m.groupby(["fixture", "team"])["expected_goals"].sum()
    rows = []
    for _, f in fxl[fxl["finished"] == True].iterrows():
        for home in (True, False):
            t, o = (f.team_h, f.team_a) if home else (f.team_a, f.team_h)
            tname, oname = ls_names[t], ls_names[o]
            rows.append({"fixture": f.id, "team_name": tname, "opp_name": oname, "home": home,
                         "conceded": f.team_a_score if home else f.team_h_score,
                         "kickoff": pd.Timestamp(f.kickoff_time),
                         "goals": f.team_h_score if home else f.team_a_score,
                         "xg": float(xg.get((f.id, tname), np.nan))})
    ls_tm = pd.DataFrame(rows).dropna(subset=["xg"])
    ls_saves = m.groupby(["fixture", "team"])["saves"].sum()
    ls_tm["sot_faced"] = ls_tm.set_index(["fixture", "team_name"]).index.map(ls_saves).fillna(0).values + ls_tm["conceded"]
    ls_tm["sot_for"] = ls_tm.set_index(["fixture", "opp_name"]).index.map(
        ls_tm.set_index(["fixture", "team_name"])["sot_faced"]).values

    # Team xG per fixture, to express each player's xG as a share of team xG on the pitch.
    m["team_xg"] = m.set_index(["fixture", "team"]).index.map(xg).values
    m["exposure"] = m["team_xg"] * m["minutes"] / 90.0
    m["team_xa"] = m.set_index(["fixture", "team"]).index.map(
        m.groupby(["fixture", "team"])["expected_assists"].sum()).values
    m["exposure_a"] = m["team_xa"] * m["minutes"] / 90.0
    pos_map = {"GK": "GKP", "GKP": "GKP", "DEF": "DEF", "MID": "MID", "FWD": "FWD", "AM": "MID"}
    m["pos"] = m["position"].map(pos_map)
    m["dc_hit"] = [(dc >= DC_THRESHOLD.get(p, 99)) and mins >= 60
                   for dc, p, mins in zip(m["defensive_contribution"], m["pos"], m["minutes"])]
    m["app60"] = m["minutes"] >= 60
    m["dc_app60"] = m["app60"] if has_dc else False   # no DC rule before 2025/26: no DC prior
    m["app"] = m["minutes"] > 0
    agg = m.groupby("name").agg(
        ls_xg=("expected_goals", "sum"), ls_xa=("expected_assists", "sum"),
        ls_expo=("exposure", "sum"), ls_expo_a=("exposure_a", "sum"),
        ls_min=("minutes", "sum"), ls_starts=("starts", "sum"), ls_apps=("app", "sum"),
        ls_app60=("app60", "sum"), ls_dc_app60=("dc_app60", "sum"), ls_dc_hits=("dc_hit", "sum"), ls_bonus=("bonus", "sum"),
        ls_cbit=("cbit", "sum"), ls_rec=("rec", "sum"), ls_dc_min=("dc_min", "sum"),
        ls_saves=("saves", "sum"), ls_yc=("yellow_cards", "sum"), ls_rc=("red_cards", "sum"),
        ls_matches=("fixture", "nunique"),
    ).reset_index()
    # Match last season to this season's players by full name.
    full = players[["name"]].reset_index()
    ls_player = full.merge(agg, on="name", how="inner").drop(columns="name").set_index("player_id")
    return ls_tm, ls_player


def _add_sot(tm: pd.DataFrame, pm: pd.DataFrame) -> pd.DataFrame:
    """Shots on target per team-match: faced = the team's saves + goals conceded; for = the
    opponent's faced. Built from player rows (saves) and the fixture score."""
    saves = pm.groupby(["fixture", "team"])["saves"].sum()
    tm = tm.copy()
    tm["saves"] = tm.set_index(["fixture", "team"]).index.map(saves).fillna(0).values
    tm["sot_faced"] = tm["saves"] + tm["conceded"]
    tm["sot_for"] = tm.set_index(["fixture", "opp"]).index.map(tm.set_index(["fixture", "team"])["sot_faced"]).values
    return tm


# ── 1. Team model ─────────────────────────────────────────────────────────────

def _fit_poisson_ratings(att, dfn, home, y, w, teams, prior_a, prior_d, lam, def_shrink=0.0):
    """Weighted Poisson log-linear ratings with ridge towards priors."""
    n = len(teams)
    idx = {t: i for i, t in enumerate(teams)}
    ai = np.array([idx[t] for t in att])
    di = np.array([idx[t] for t in dfn])
    pa = np.array([prior_a.get(t, 0.0) for t in teams])
    pd_ = np.array([prior_d.get(t, 0.0) for t in teams])

    def f(theta):
        mu, h = theta[0], theta[1]
        a, d = theta[2:2 + n], theta[2 + n:]
        eta = mu + h * home + a[ai] + d[di]
        lam_ = np.exp(eta)
        loss = (np.sum(w * (lam_ - y * eta)) + lam * (np.sum((a - pa) ** 2) + np.sum((d - pd_) ** 2))
                + def_shrink * np.sum(d ** 2))
        r = w * (lam_ - y)
        g = np.zeros_like(theta)
        g[0] = r.sum()
        g[1] = (r * home).sum()
        g[2:2 + n] = np.bincount(ai, r, n) + 2 * lam * (a - pa)
        g[2 + n:] = np.bincount(di, r, n) + 2 * lam * (d - pd_) + 2 * def_shrink * d
        return loss, g

    theta0 = np.concatenate([[np.log(max(y.mean(), 0.1)), 0.1], pa, pd_])
    res = minimize(f, theta0, jac=True, method="L-BFGS-B")
    th = res.x
    return {"mu": th[0], "home": th[1],
            "att": dict(zip(teams, th[2:2 + n])), "def": dict(zip(teams, th[2 + n:]))}


def last_season_prior(data: Data) -> tuple[dict, dict]:
    ls = data.ls_tm
    y = XG_WEIGHT * ls["xg"].values + (1 - XG_WEIGHT) * ls["goals"].values
    teams = sorted(set(ls.team_name))
    r = _fit_poisson_ratings(ls.team_name.values, ls.opp_name.values, ls.home.values.astype(float),
                             y, np.ones(len(ls)), teams, {}, {}, LS_PRIOR_STRENGTH)
    this_names = set(data.team_names.values())
    relegated = [t for t in teams if t not in this_names]
    rel_a = np.mean([r["att"][t] for t in relegated])
    rel_d = np.mean([r["def"][t] for t in relegated])
    prior_a, prior_d = {}, {}
    for tid, name in data.team_names.items():
        prior_a[tid] = r["att"].get(name, rel_a)    # promoted -> relegated average
        prior_d[tid] = r["def"].get(name, rel_d)
    return prior_a, prior_d


def fit_team_model(data: Data, before: pd.Timestamp, prior) -> dict:
    tm = data.tm[data.tm["kickoff"] < before]
    teams = sorted(data.team_names)
    prior_a, prior_d = prior
    if tm.empty:
        mu = np.log(1.35)
        return {"mu": mu, "home": 0.15, "att": dict(prior_a), "def": dict(prior_d)}
    age = (before - tm["kickoff"]).dt.total_seconds() / 86400
    w = np.power(0.5, age / HALF_LIFE_DAYS).values
    y = XG_WEIGHT * tm["xg"].values + (1 - XG_WEIGHT) * tm["goals"].values
    return _fit_poisson_ratings(tm.team.values, tm.opp.values, tm.home.values.astype(float), y, w,
                                teams, prior_a, prior_d, PRIOR_STRENGTH, def_shrink=DEF_SHRINK)


def last_season_sot_prior(data: Data) -> tuple[dict, dict]:
    """Attack/defence ratings for shots on target from last season (promoted = relegated average)."""
    ls = data.ls_tm.dropna(subset=["sot_for"])
    teams = sorted(set(ls.team_name))
    r = _fit_poisson_ratings(ls.team_name.values, ls.opp_name.values, ls.home.values.astype(float),
                             ls["sot_for"].values.astype(float), np.ones(len(ls)), teams, {}, {}, LS_PRIOR_STRENGTH)
    relegated = [t for t in teams if t not in set(data.team_names.values())]
    ra = np.mean([r["att"][t] for t in relegated]) if relegated else 0.0
    rd = np.mean([r["def"][t] for t in relegated]) if relegated else 0.0
    return ({tid: r["att"].get(n, ra) for tid, n in data.team_names.items()},
            {tid: r["def"].get(n, rd) for tid, n in data.team_names.items()})


def fit_sot_model(data: Data, before: pd.Timestamp, prior) -> dict:
    """Shots-on-target ratings, fitted like the goals model (time decay, ridge to last season)."""
    tm = data.tm[(data.tm["kickoff"] < before)].dropna(subset=["sot_for"])
    teams = sorted(data.team_names)
    pa, pdf = prior
    if tm.empty:
        return {"mu": np.log(4.3), "home": 0.1, "att": dict(pa), "def": dict(pdf)}
    age = (before - tm["kickoff"]).dt.total_seconds() / 86400
    w = np.power(0.5, age / HALF_LIFE_DAYS).values
    return _fit_poisson_ratings(tm.team.values, tm.opp.values, tm.home.values.astype(float),
                                tm["sot_for"].values.astype(float), w, teams, pa, pdf, PRIOR_STRENGTH)


def fixture_lambdas(model: dict, fixtures: pd.DataFrame) -> pd.DataFrame:
    """Expected goals per side for each fixture row (team_h, team_a)."""
    out = fixtures[["id", "event", "team_h", "team_a", "kickoff"]].copy()
    out["lam_h"] = np.exp(model["mu"] + model["home"] + out.team_h.map(model["att"]) + out.team_a.map(model["def"]))
    out["lam_a"] = np.exp(model["mu"] + out.team_a.map(model["att"]) + out.team_h.map(model["def"]))
    out["cs_h"], out["cs_a"] = cs_prob(out["lam_a"]), cs_prob(out["lam_h"])
    out["score_h"], out["score_a"] = 1 - cs_prob(out["lam_h"]), 1 - cs_prob(out["lam_a"])
    return out


# ── 2. Minutes model ──────────────────────────────────────────────────────────

MIN_FEATURES = ["start_last1", "start_frac3", "start_frac6", "start_frac_season", "app_frac6",
                "min_per_start6", "ls_start_rate", "rest_days", "n_prev", "is_gk"]
# Phase 2 item 2 candidates: congestion, European weeks, injury returns, in-match rotation, team churn.
MIN_FEATURES_EXTRA = ["team_matches_10d", "next_gap", "in_europe", "zero_streak", "returning",
                      "mins_last1", "sub_frac6", "team_churn"]
# Phase 2 item 2 (kept): in-match minutes and injury returns. Congestion, European weeks and team
# churn were tested and added nothing (docs/MODEL_CHECK.md, "Phase 2, item 2").
MIN_FEATURES_LEAN = MIN_FEATURES + ["zero_streak", "returning", "mins_last1", "sub_frac6"]
MINUTES_FEATURES = MIN_FEATURES_LEAN  # features used by the minutes models
MINUTES_KIND = "logit"                # "logit" or "hgb" (gradient-boosted trees)

# Clubs in European competition (more midweek games, more rotation), by season.
EUROPE = {
    "2025-26": {"Arsenal", "Liverpool", "Man City", "Chelsea", "Newcastle", "Spurs",   # UCL
                "Aston Villa", "Nott'm Forest", "Crystal Palace"},                     # UEL, UECL
    "2026-27": {"Arsenal", "Man City", "Man Utd", "Aston Villa", "Liverpool",           # UCL
                "Bournemouth", "Sunderland", "Crystal Palace", "Brighton"},             # UEL, UECL
}


def minutes_features(data: Data) -> pd.DataFrame:
    """One row per player-fixture (incl. 0-minute rows) with pre-match features."""
    pm = data.pm.sort_values(["player_id", "kickoff"]).copy()
    g = pm.groupby("player_id")
    started = pm["starts"].astype(float)
    app = (pm["minutes"] > 0).astype(float)
    sh = lambda s: s.groupby(pm["player_id"]).shift(1)
    pm["start_last1"] = sh(started).fillna(0)
    pm["start_frac3"] = sh(started).groupby(pm["player_id"]).rolling(3, min_periods=1).mean().reset_index(level=0, drop=True).fillna(0)
    pm["start_frac6"] = sh(started).groupby(pm["player_id"]).rolling(6, min_periods=1).mean().reset_index(level=0, drop=True).fillna(0)
    pm["start_frac_season"] = sh(started).groupby(pm["player_id"]).expanding().mean().reset_index(level=0, drop=True).fillna(0)
    pm["app_frac6"] = sh(app).groupby(pm["player_id"]).rolling(6, min_periods=1).mean().reset_index(level=0, drop=True).fillna(0)
    mins_when_start = (pm["minutes"] * started)
    s6 = sh(started).groupby(pm["player_id"]).rolling(6, min_periods=1).sum().reset_index(level=0, drop=True)
    m6 = sh(mins_when_start).groupby(pm["player_id"]).rolling(6, min_periods=1).sum().reset_index(level=0, drop=True)
    pm["min_per_start6"] = (m6 / s6.replace(0, np.nan)).fillna(0) / 90.0
    pm["n_prev"] = np.minimum(g.cumcount(), 6) / 6.0
    ls = data.ls_player
    pm["ls_start_rate"] = pm["player_id"].map(ls["ls_starts"] / 38.0).fillna(0)
    pm["is_gk"] = (pm["pos"] == "GKP").astype(float)
    # Days since the team's previous PL match (congestion proxy; European games not in the data).
    tk = data.fixtures[["id", "team_h", "team_a", "kickoff"]]
    team_ko = pd.concat([tk.rename(columns={"team_h": "team"})[["team", "kickoff"]],
                         tk.rename(columns={"team_a": "team"})[["team", "kickoff"]]]).dropna()
    team_ko = team_ko.sort_values(["team", "kickoff"])
    team_ko["prev"] = team_ko.groupby("team")["kickoff"].shift(1)
    rest = team_ko.set_index(["team", "kickoff"])["prev"]
    prev = pd.Series(pm.set_index(["team", "kickoff"]).index.map(rest), index=pm.index)
    pm["rest_days"] = ((pm["kickoff"] - pd.to_datetime(prev, utc=True)).dt.total_seconds() / 86400).clip(2, 14).fillna(7) / 7.0
    _add_extra_minutes_features(pm, data, team_ko, sh, started, app)
    pm["y_start"] = started
    pm["y_app"] = app
    pm["y_60"] = (pm["minutes"] >= 60).astype(float)
    return pm


def _add_extra_minutes_features(pm, data, team_ko, sh, started, app):
    """Congestion, European weeks, injury returns, in-match rotation and team churn (all pre-match)."""
    # Team PL matches in the previous 10 days, and days to the team's next PL match.
    tk = team_ko.copy()
    tk["next"] = tk.groupby("team")["kickoff"].shift(-1)
    cnt = []
    for _, g in tk.groupby("team"):
        ko = g["kickoff"].values
        cnt.append(pd.Series([int(((ko < k) & (ko >= k - np.timedelta64(10, "D"))).sum()) for k in ko], index=g.index))
    tk["m10"] = pd.concat(cnt)
    idx = pm.set_index(["team", "kickoff"]).index
    tki = tk.set_index(["team", "kickoff"])
    pm["team_matches_10d"] = pd.Series(idx.map(tki["m10"]), index=pm.index).fillna(0).values / 3.0
    nxt = pd.to_datetime(pd.Series(idx.map(tki["next"]), index=pm.index), utc=True)
    pm["next_gap"] = ((nxt - pm["kickoff"]).dt.total_seconds() / 86400).clip(2, 14).fillna(7) / 7.0
    eu = EUROPE.get(getattr(data, "season", ""), set())
    pm["in_europe"] = pm["team"].map(data.team_names).isin(eu).astype(float)
    # Consecutive games without minutes before this one (injury / dropped), and returning regulars.
    zero = (pm["minutes"] <= 0).astype(int)
    def streak(s):
        out, run = [], 0
        for v in s.shift(1).fillna(0).astype(int):
            run = run + 1 if v else 0
            out.append(run)
        return pd.Series(out, index=s.index)
    pm["zero_streak"] = zero.groupby(pm["player_id"]).transform(streak).clip(upper=5) / 5.0
    pm["returning"] = (pm["zero_streak"] > 0).astype(float) * pm["start_frac_season"]
    pm["mins_last1"] = sh(pm["minutes"].astype(float)).fillna(0) / 90.0
    sub = ((app > 0) & (started <= 0)).astype(float)
    pm["sub_frac6"] = sh(sub).groupby(pm["player_id"]).rolling(6, min_periods=1).mean().reset_index(level=0, drop=True).fillna(0)
    # Team churn: share of the team's starters who changed between its previous two matches
    # (rotation, or a new manager reshaping the side). Lagged so it is known before kick-off.
    st = pm[pm["starts"] > 0].groupby(["team", "kickoff"])["player_id"].apply(frozenset).reset_index()
    st = st.sort_values(["team", "kickoff"])
    st["prev_set"] = st.groupby("team")["player_id"].shift(1)
    st["churn"] = [1 - len(a & b) / 11.0 if isinstance(b, frozenset) else np.nan
                   for a, b in zip(st["player_id"], st["prev_set"])]
    st["churn_prev"] = st.groupby("team")["churn"].shift(1)
    churn = st.set_index(["team", "kickoff"])["churn_prev"]
    pm["team_churn"] = pd.Series(idx.map(churn), index=pm.index).fillna(0.2).values


def fit_minutes_models(feat: pd.DataFrame, before_round: int, features=None, kind=None) -> dict:
    features = features or MINUTES_FEATURES
    kind = kind or MINUTES_KIND
    tr = feat[(feat["round"] < before_round) & (feat["round"] >= 2)]
    models = {"features": features}
    for y in ["y_start", "y_app", "y_60"]:
        if kind == "hgb":
            from sklearn.ensemble import HistGradientBoostingClassifier
            m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                               min_samples_leaf=40, l2_regularization=1.0, random_state=0)
        else:
            m = LogisticRegression(C=1.0, max_iter=1000)
        m.fit(tr[features].values, tr[y].values)
        models[y] = m
    return models


# ── 3. Shares and per-player rates ────────────────────────────────────────────

def player_rates(data: Data, before: pd.Timestamp, before_round: int) -> pd.DataFrame:
    """Shrunk per-player shares (xG, xA) and rates (DC hit, bonus, saves, cards) as of a deadline."""
    pm = data.pm[data.pm["kickoff"] < before].copy()
    tm = data.tm.set_index(["fixture", "team"])
    pm["team_xg"] = pm.set_index(["fixture", "team"]).index.map(tm["xg"]).values
    pm["team_xgc"] = pm.set_index(["fixture", "team"]).index.map(tm["xg_opp"]).values
    team_xa = pm.groupby(["fixture", "team"])["expected_assists"].sum()
    pm["team_xa"] = pm.set_index(["fixture", "team"]).index.map(team_xa).values
    f = pm["minutes"] / 90.0
    pm["expo"], pm["expo_a"], pm["expo_c"] = pm["team_xg"] * f, pm["team_xa"] * f, pm["team_xgc"] * f
    pm["w"] = np.where(pm["round"] > before_round - 1 - RECENT_GWS, W_RECENT, W_SEASON)
    pm["dc_hit"] = [(dc >= DC_THRESHOLD.get(p, 99)) and mins >= 60
                    for dc, p, mins in zip(pm["defensive_contribution"], pm["pos"], pm["minutes"])]
    pm["app"] = pm["minutes"] > 0
    pm["app60"] = pm["minutes"] >= 60
    pm["cbit"], pm["rec"] = _dc_components(pm)
    wsum = lambda col: (pm[col] * pm["w"]).groupby(pm["player_id"]).sum()
    cur = pd.DataFrame({
        "xg": wsum("expected_goals"), "xa": wsum("expected_assists"),
        "expo": wsum("expo"), "expo_a": wsum("expo_a"), "expo_c": wsum("expo_c"),
        "saves": wsum("saves"), "dc_hits": wsum("dc_hit"), "app60": wsum("app60"),
        "apps": wsum("app"), "bonus": wsum("bonus"), "yc": wsum("yellow_cards"), "rc": wsum("red_cards"),
        "mins": wsum("minutes"), "cbit": wsum("cbit"), "rec": wsum("rec"),
    })
    ls = data.ls_player.reindex(cur.index.union(data.ls_player.index))
    cur = cur.reindex(ls.index).fillna(0.0)
    lw = W_LAST
    tot = lambda c, lc: cur[c] + lw * ls[lc].fillna(0)
    pos = data.players["pos"]
    out = pd.DataFrame(index=cur.index)
    out["pos"] = pos.reindex(out.index)
    num_xg, den_xg = tot("xg", "ls_xg"), tot("expo", "ls_expo")
    num_xa, den_xa = tot("xa", "ls_xa"), tot("expo_a", "ls_expo_a")
    # Position priors: pooled share over everyone in that position (this season, weighted).
    out["share_xg"], out["share_xa"] = np.nan, np.nan
    for p in ["GKP", "DEF", "MID", "FWD"]:
        mask = out["pos"] == p
        prior_xg = num_xg[mask].sum() / max(den_xg[mask].sum(), 1e-9)
        prior_xa = num_xa[mask].sum() / max(den_xa[mask].sum(), 1e-9)
        k = SHARE_PSEUDO_EXPOSURE
        out.loc[mask, "share_xg"] = (num_xg[mask] + k * prior_xg) / (den_xg[mask] + k)
        out.loc[mask, "share_xa"] = (num_xa[mask] + k * prior_xa) / (den_xa[mask] + k)
        # rates per 60+ appearance / per appearance, shrunk to position rate
        a60 = tot("app60", "ls_dc_app60")[mask]
        apps = tot("apps", "ls_apps")[mask]
        hits = tot("dc_hits", "ls_dc_hits")[mask]
        bon = tot("bonus", "ls_bonus")[mask]
        k2 = RATE_PSEUDO_APPS
        out.loc[mask, "dc_rate"] = (hits + k2 * hits.sum() / max(a60.sum(), 1)) / (a60 + k2)
        out.loc[mask, "bonus_rate"] = (bon + k2 * bon.sum() / max(apps.sum(), 1)) / (apps + k2)
        mins90 = tot("mins", "ls_min")[mask] / 90.0
        yc, rc = tot("yc", "ls_yc")[mask], tot("rc", "ls_rc")[mask]
        out.loc[mask, "yc90"] = (yc + k2 * yc.sum() / max(mins90.sum(), 1)) / (mins90 + k2)
        out.loc[mask, "rc90"] = (rc + k2 * rc.sum() / max(mins90.sum(), 1)) / (mins90 + k2)
        # CBIT (DEF) / CBIRT (MID, FWD) per 90 in his current position, shrunk to the position
        cnt = tot("cbit", "ls_cbit")[mask] + (0.0 if p == "DEF" else tot("rec", "ls_rec")[mask])
        n90 = (cur["mins"][mask] + lw * ls["ls_dc_min"].fillna(0)[mask]) / 90.0
        k3 = DC_PSEUDO_90S
        out.loc[mask, "dc90"] = (cnt + k3 * cnt.sum() / max(n90.sum(), 1e-9)) / (n90 + k3)
        # GK saves per unit of opponent xG faced
        sv, ec = cur["saves"][mask], cur["expo_c"][mask]
        out.loc[mask, "save_ratio"] = (sv + 3.0 * sv.sum() / max(ec.sum(), 1)) / (ec + 3.0)
    if "DEF" in out["pos"].values:
        pass
    out.loc[out["pos"] == "GKP", ["dc_rate", "dc90"]] = 0.0
    return out


def _dc_components(pm: pd.DataFrame):
    """(CBIT, recoveries) per row; without the component columns, the position's count itself."""
    if {"clearances_blocks_interceptions", "tackles", "recoveries"}.issubset(pm.columns):
        num = lambda c: pd.to_numeric(pm[c], errors="coerce").fillna(0.0)
        return num("clearances_blocks_interceptions") + num("tackles"), num("recoveries")
    return pd.to_numeric(pm["defensive_contribution"], errors="coerce").fillna(0.0), 0.0


def dc_opp_factors(data: Data, before: pd.Timestamp) -> dict:
    """How many CBIT / CBIRT a team makes against each opponent and at home or away, relative to
    its own average (this season, before the deadline), shrunk towards 1.
    {"cbit": {opp: f}, "cbirt": {opp: f}, "home": {True: h, False: a} per kind}"""
    pm = data.pm[data.pm["kickoff"] < before].copy()
    out = {"cbit": {}, "cbirt": {}, "home_cbit": {True: 1.0, False: 1.0}, "home_cbirt": {True: 1.0, False: 1.0}}
    if pm.empty:
        return out
    pm["cbit"], pm["rec"] = _dc_components(pm)
    g = pm.groupby(["fixture", "team"])[["cbit", "rec"]].sum().reset_index()
    g = g.merge(data.tm[["fixture", "team", "opp", "home"]], on=["fixture", "team"], how="inner")
    g["cbirt"] = g["cbit"] + g["rec"]
    k = DC_OPP_PSEUDO
    for kind in ("cbit", "cbirt"):
        ratio = g[kind] / g.groupby("team")[kind].transform("mean").replace(0, np.nan)
        g["ratio"] = ratio.fillna(1.0)
        venue = g.groupby("home")["ratio"].mean()
        out[f"home_{kind}"] = {bool(h): float(v) for h, v in venue.items()}
        # opponent effect after the venue effect
        g["adj"] = g["ratio"] / g["home"].map(out[f"home_{kind}"])
        agg = g.groupby("opp")["adj"].agg(["sum", "count"])
        out[kind] = ((agg["sum"] + k) / (agg["count"] + k)).to_dict()
    return out


def _nb_tail(threshold, mu, r):
    """P(N >= threshold) for a count with mean mu: negative binomial with size r, Poisson if r is None."""
    mu = np.clip(np.asarray(mu, dtype=float), 1e-9, None)
    t = np.asarray(threshold, dtype=float)
    r = np.asarray(r, dtype=object)
    out = np.empty_like(mu)
    pois = np.array([x is None or (isinstance(x, float) and np.isnan(x)) for x in r])
    out[pois] = poisson.sf(t[pois] - 1, mu[pois])
    if (~pois).any():
        from scipy.stats import nbinom
        rr = r[~pois].astype(float)
        out[~pois] = nbinom.sf(t[~pois] - 1, rr, rr / (rr + mu[~pois]))
    return out


def dc_chances(rows: pd.DataFrame, data: Data, before: pd.Timestamp) -> pd.DataFrame:
    """Per player-fixture: the chance of reaching the DC threshold if he plays 60+ minutes
    (dc_rate) and as a sub (dc_rate_sub), from his rate per 90 adjusted for the opponent and venue."""
    fx = data.fixtures.set_index("id")
    home = rows["was_home"].astype(bool).values
    opp = np.where(home, rows["fixture"].map(fx["team_a"]), rows["fixture"].map(fx["team_h"]))
    mult = np.ones(len(rows))
    if DC_OPP == "team":
        f = dc_opp_factors(data, before)
        kind = np.where(rows["pos"].values == "DEF", "cbit", "cbirt")
        mult = np.array([f[kd].get(o, 1.0) * f[f"home_{kd}"].get(bool(h), 1.0)
                         for kd, o, h in zip(kind, opp, home)])
    mu90 = rows["dc90"].fillna(0.0).values * mult * rows["pos"].map(DC_MU_SCALE).fillna(1.0).values
    thr = rows["pos"].map(DC_THRESHOLD).fillna(99).values
    size = rows["pos"].map(lambda p: DC_DISPERSION.get(p)).values
    rows = rows.copy()
    rows["dc_mu90"] = mu90
    rows["dc_rate"] = _nb_tail(thr, mu90 * 87.0 / 90.0, size)
    rows["dc_rate_sub"] = _nb_tail(thr, mu90 * 25.0 / 90.0, size)
    gk = rows["pos"].values == "GKP"
    rows.loc[gk, ["dc_rate", "dc_rate_sub"]] = 0.0
    return rows


# ── 4. Points ─────────────────────────────────────────────────────────────────

def cs_prob(lam):
    """P(no goals conceded) for expected goals against lam: Poisson, or negative binomial when
    CS_DISPERSION is set (overdispersed scoring gives more 0s, most for high lam)."""
    lam = np.asarray(lam, dtype=float)
    if CS_DISPERSION is None:
        return np.exp(-lam)
    r = float(CS_DISPERSION)
    return (1.0 + lam / r) ** (-r)


def _goals_pmf(lam, x):
    lam = np.asarray(lam, dtype=float)[:, None]
    if CS_DISPERSION is None:
        return poisson.pmf(x[None, :], lam)
    from scipy.stats import nbinom
    r = float(CS_DISPERSION)
    return nbinom.pmf(x[None, :], r, r / (r + lam))


def _e_floor_div_goals(lam, k, nmax=15):
    """E[floor(G/k)] for goals against G (Poisson or negative binomial)."""
    x = np.arange(nmax + 1)
    return (_goals_pmf(lam, x) * (x // k)[None, :]).sum(axis=1)


def _e_floor_div(lam, k, nmax=15):
    """E[floor(X/k)] for X ~ Poisson(lam), vectorised."""
    x = np.arange(nmax + 1)
    pmf = poisson.pmf(x[None, :], np.asarray(lam)[:, None])
    return (pmf * (x // k)[None, :]).sum(axis=1)


def _expected_saves(r: pd.DataFrame) -> pd.Series:
    """Saves a keeper should make in a full match: shots on target faced minus goals conceded
    (SAVES_MODEL "sot"), or his saves per unit of opponent xG times the expected goals against."""
    if SAVES_MODEL == "sot" and "sot_against" in r.columns:
        return (r["sot_against"] - r["lam_against"]).clip(lower=0.2)
    return r["save_ratio"] * r["lam_against"]


def expected_points(rows: pd.DataFrame, live: bool = False) -> pd.DataFrame:
    """rows: one per player-fixture with p_start/p_app/p_60, lam_for/lam_against, shares, rates."""
    r = rows.copy()
    p_sub = (r["p_app"] - r["p_60"]).clip(lower=0)
    min_60, min_sub = 87.0, 25.0
    e_min = r["p_60"] * min_60 + p_sub * min_sub
    r["xg"] = r["share_xg"] * r["lam_for"] * e_min / 90.0
    r["xa"] = r["share_xa"] * r["lam_for"] * e_min / 90.0
    if live:
        r["xg"] += r.get("pen_bump", 0.0) * e_min / 90.0
    cs = cs_prob(r["lam_against"])
    gpts = r["pos"].map(GOAL_PTS)
    cpts = r["pos"].map(CS_PTS)
    defn = r["pos"].isin(["GKP", "DEF"]).astype(float)
    r["pts_app"] = p_sub * 1 + r["p_60"] * 2
    r["pts_goals"] = gpts * r["xg"]
    r["pts_assists"] = ASSIST_PTS * r["xa"]
    r["pts_cs"] = cpts * r["p_60"] * cs
    r["pts_gc"] = -defn * r["p_60"] * _e_floor_div_goals(r["lam_against"].values, 2)
    gk = (r["pos"] == "GKP").astype(float)
    r["exp_saves"] = _expected_saves(r)
    r["pts_saves"] = gk * r["p_60"] * _e_floor_div(r["exp_saves"].values, 3)
    dc_sub = r["dc_rate_sub"].fillna(0) if "dc_rate_sub" in r.columns else 0.0
    r["pts_dc"] = DC_PTS * (r["p_60"] * r["dc_rate"].fillna(0) + p_sub * dc_sub)
    r["p_dc"] = r["pts_dc"] / DC_PTS
    attack = r["pts_goals"] + r["pts_assists"] + r["pts_cs"] + r["pts_dc"]
    # Bonus: the player's bonus rate, scaled by how strong this fixture is for him
    # relative to an average fixture (sqrt keeps it moderate).
    ref = r["share_xg"] * 1.35 * gpts + r["share_xa"] * 1.35 * ASSIST_PTS + cpts * np.exp(-1.35) + DC_PTS * r["dc_rate"].fillna(0)
    ratio = ((attack / r["p_60"].clip(lower=0.05)) + 0.5) / (ref + 0.5)
    r["pts_bonus"] = r["p_app"] * r["bonus_rate"] * np.sqrt(ratio.clip(0.25, 4.0))
    r["pts_cards"] = -(r["yc90"] * 1 + r["rc90"] * 3) * e_min / 90.0
    comp = ["pts_app", "pts_goals", "pts_assists", "pts_cs", "pts_gc", "pts_saves", "pts_dc", "pts_bonus", "pts_cards"]
    r["xpts"] = r[comp].sum(axis=1)
    # Probabilities for calibration
    xg60 = r["share_xg"] * r["lam_for"] * min_60 / 90.0
    xgsub = r["share_xg"] * r["lam_for"] * min_sub / 90.0
    r["p_goal"] = r["p_60"] * (1 - np.exp(-xg60)) + p_sub * (1 - np.exp(-xgsub))
    r["p_cs_team"] = cs
    return r


def simulate_quantiles(r: pd.DataFrame, seed: int = 0, q=(0.10, 0.90)) -> pd.DataFrame:
    """Monte Carlo q10/q90 of FPL points per player-fixture."""
    rng = np.random.default_rng(seed)
    n, S = len(r), N_SIMS
    u = rng.random((n, S))
    p60, papp = r["p_60"].values[:, None], r["p_app"].values[:, None]
    state60 = u < p60
    statesub = (u >= p60) & (u < papp)
    mins = np.where(state60, 87.0, np.where(statesub, 25.0, 0.0))
    lam_for, lam_ag = r["lam_for"].values[:, None], r["lam_against"].values[:, None]
    g = rng.poisson(r["share_xg"].values[:, None] * lam_for * mins / 90.0)
    a = rng.poisson(r["share_xa"].values[:, None] * lam_for * mins / 90.0)
    if CS_DISPERSION is None:
        conceded = rng.poisson(np.broadcast_to(lam_ag, (n, S)))
    else:
        rr = float(CS_DISPERSION)
        conceded = rng.negative_binomial(rr, rr / (rr + np.broadcast_to(lam_ag, (n, S))))
    gpts = r["pos"].map(GOAL_PTS).values[:, None]
    cpts = r["pos"].map(CS_PTS).values[:, None]
    defn = r["pos"].isin(["GKP", "DEF"]).values[:, None]
    gk = (r["pos"] == "GKP").values[:, None]
    saves = rng.poisson(np.broadcast_to(r["exp_saves"].values[:, None], (n, S)))
    u_dc = rng.random((n, S))
    dc_sub = r["dc_rate_sub"].fillna(0).values[:, None] if "dc_rate_sub" in r.columns else 0.0
    dc = np.where(state60, u_dc < r["dc_rate"].fillna(0).values[:, None], statesub & (u_dc < dc_sub))
    bonus = np.minimum(rng.poisson(np.broadcast_to(r["pts_bonus"].values[:, None] / np.maximum(papp, 0.05), (n, S))), 3)
    pts = (np.where(state60, 2, np.where(statesub, 1, 0)) + gpts * g + ASSIST_PTS * a
           + state60 * (cpts * (conceded == 0) - defn * (conceded // 2) + gk * (saves // 3)) + DC_PTS * dc
           + (state60 | statesub) * bonus)
    return pd.DataFrame({"lo": np.quantile(pts, q[0], axis=1), "hi": np.quantile(pts, q[1], axis=1)}, index=r.index)


# ── Assemble a gameweek ───────────────────────────────────────────────────────

class ModelV2:
    def __init__(self, data: Data | None = None):
        self.data = data or load_data()
        self.live_overrides = {}   # player_id -> news-based return info (live only)
        self.prior = last_season_prior(self.data)
        self.sot_prior = last_season_sot_prior(self.data)
        self.feat = minutes_features(self.data)

    def predict_gw(self, k: int, live: bool = False, minutes_models=None,
                   odds_weight: float = 0.0, cs_cal=None, xg_cal=None, as_of_gw: int | None = None) -> pd.DataFrame:
        """Expected points for every player-fixture in GW k, using data before GW k's deadline.

        odds_weight: share of the market's expected goals in a log-linear blend with the team model
                     (needs data.odds; fixtures without odds keep the model value).
        cs_cal:      (a, b) logistic recalibration of the clean-sheet chance, applied by
                     adjusting each side's expected goals conceded so exp(-lam) matches it.
        xg_cal:      (c, d) per-90 player xG recalibration x' = c * x**d.
        """
        d = self.data
        # Live projections for later weeks are made "as of" the next deadline: the team model,
        # rates and minutes models only see played matches, weighted relative to that date.
        as_of = as_of_gw or k
        before = d.deadlines[as_of]
        team_model = fit_team_model(d, before, self.prior)
        fx = d.fixtures[d.fixtures["event"] == k]
        lam = fixture_lambdas(team_model, fx)
        lam["lam_h_model"], lam["lam_a_model"] = lam["lam_h"], lam["lam_a"]
        if odds_weight > 0 and d.odds is not None:
            mk = d.odds.reindex(lam["id"]).values
            for j, col in enumerate(["lam_h", "lam_a"]):
                mkt = mk[:, j]
                ok = ~np.isnan(mkt)
                v = lam[col].values.copy()
                v[ok] = np.exp((1 - odds_weight) * np.log(v[ok]) + odds_weight * np.log(mkt[ok]))
                lam[col] = v
        if cs_cal is not None:
            a, b = cs_cal
            for col in ["lam_h", "lam_a"]:
                cs = np.clip(np.exp(-lam[col]), 1e-4, 1 - 1e-4)
                cs2 = 1 / (1 + np.exp(-(a + b * np.log(cs / (1 - cs)))))
                lam[col] = -np.log(cs2)
        lam["cs_h"], lam["cs_a"] = cs_prob(lam["lam_a"]), cs_prob(lam["lam_h"])
        lam["score_h"], lam["score_a"] = 1 - cs_prob(lam["lam_h"]), 1 - cs_prob(lam["lam_a"])
        mm = minutes_models or fit_minutes_models(self.feat, as_of)
        rates = player_rates(d, before, as_of)

        # Player-fixture rows for GW k with pre-match minutes features.
        if live:
            rows = self._live_rows(k, lam)
        else:
            rows = self.feat[self.feat["round"] == k].copy()
        Xm = rows[mm.get("features", MIN_FEATURES)].values
        rows["p_start"] = mm["y_start"].predict_proba(Xm)[:, 1]
        rows["p_app"] = np.maximum(mm["y_app"].predict_proba(Xm)[:, 1], rows["p_start"])
        rows["p_60"] = np.minimum(mm["y_60"].predict_proba(Xm)[:, 1], rows["p_app"])
        if live:
            # Next GW: FPL's chance of playing as is. Later weeks: recover 25 points per week
            # (a flagged player is not assumed out for 8 weeks); players who left score 0.
            ahead = max(0, k - as_of)
            ch = (rows["chance"].fillna(100) / 100.0 + 0.25 * ahead).clip(upper=1.0)
            ch = ch.where(rows.get("status", "a") != "u", 0.0)
            if self.live_overrides:   # FPL news gives a return date: use its ramp instead
                ov = rows["player_id"].map(lambda pid: return_ramp(self.live_overrides[pid], k)
                                           if pid in self.live_overrides else np.nan)
                ch = ov.where(ov.notna(), ch)
            rows["chance_used"] = ch.values
            for c in ["p_start", "p_app", "p_60"]:
                rows[c] *= ch
        lam_i = lam.set_index("id")
        home = rows["was_home"].astype(bool).values
        rows["lam_for"] = np.where(home, rows["fixture"].map(lam_i["lam_h"]), rows["fixture"].map(lam_i["lam_a"]))
        rows["lam_against"] = np.where(home, rows["fixture"].map(lam_i["lam_a"]), rows["fixture"].map(lam_i["lam_h"]))
        if SAVES_MODEL == "sot":
            sm = fixture_lambdas(fit_sot_model(d, before, self.sot_prior), fx).set_index("id")
            rows["sot_against"] = np.where(home, rows["fixture"].map(sm["lam_a"]), rows["fixture"].map(sm["lam_h"]))
        rows = rows.join(rates.drop(columns="pos"), on="player_id")
        for c, v in [("share_xg", 0.0), ("share_xa", 0.0), ("dc_rate", 0.0), ("bonus_rate", 0.0),
                     ("yc90", 0.0), ("rc90", 0.0), ("save_ratio", 0.0), ("dc90", 0.0)]:
            rows[c] = rows[c].fillna(v)
        if DC_MODEL == "count":
            rows = dc_chances(rows, d, before)
        if xg_cal is not None:
            c_, d_ = xg_cal
            x = (rows["share_xg"] * rows["lam_for"]).clip(lower=1e-6)
            rows["share_xg"] = rows["share_xg"] * (c_ * x ** d_) / x
        r = expected_points(rows, live=live)
        q = simulate_quantiles(r, seed=k)
        r["lo"], r["hi"] = q["lo"], q["hi"]
        return r, lam

    def _live_rows(self, k, lam):  # noqa: C901
        """Synthetic pre-match rows for a future GW (features from all played matches)."""
        d = self.data
        f = self.feat.sort_values(["player_id", "kickoff"])
        last = f.groupby("player_id").tail(1)
        rows = []
        el = {e["id"]: e for e in d.boot["elements"]}
        fx = d.fixtures[d.fixtures["event"] == k]
        played = f.copy()
        for pid, e in el.items():
            hist = played[played.player_id == pid]
            if pid in self.live_overrides and len(hist):
                # role before the absence: drop the trailing run of zero-minute games
                nz = np.flatnonzero(hist["minutes"].values > 0)
                hist = hist.iloc[: nz[-1] + 1] if len(nz) else hist
            games = fx[(fx.team_h == e["team"]) | (fx.team_a == e["team"])]
            for _, g in games.iterrows():
                st = hist["y_start"].values
                ap = hist["y_app"].values
                mins = hist["minutes"].values
                tail = lambda a, n: a[-n:] if len(a) else np.array([0.0])
                s6 = tail(st, 6)
                rows.append({
                    "player_id": pid, "pos": POS_SHORT[e["element_type"]], "round": k, "fixture": g.id,
                    "was_home": g.team_h == e["team"], "team": e["team"],
                    "start_last1": float(tail(st, 1)[-1]) if len(st) else 0.0,
                    "start_frac3": float(tail(st, 3).mean()), "start_frac6": float(s6.mean()),
                    "start_frac_season": float(st.mean()) if len(st) else 0.0,
                    "app_frac6": float(tail(ap, 6).mean()),
                    "min_per_start6": float((tail(mins, 6) * s6).sum() / max(s6.sum(), 1)) / 90.0 if s6.sum() else 0.0,
                    "ls_start_rate": float(d.ls_player["ls_starts"].get(pid, 0) / 38.0) if pid in d.ls_player.index else 0.0,
                    "rest_days": 1.0, "n_prev": min(len(st), 6) / 6.0, "is_gk": float(e["element_type"] == 1),
                    **_live_minutes_extras(st, ap, mins),
                    "chance": e["chance_of_playing_next_round"], "status": e.get("status", "a"),
                    "pen_bump": 0.05 if e.get("penalties_order") == 1 else 0.0,
                })
        return pd.DataFrame(rows)


def _live_minutes_extras(started, appeared, minutes) -> dict:
    """The lean minutes features for a future GW, from all played matches (same formulas as
    minutes_features, evaluated after the last match)."""
    zs = 0
    for v in minutes[::-1]:
        if v > 0:
            break
        zs += 1
    sf = float(np.mean(started)) if len(started) else 0.0
    sub = ((np.asarray(appeared) > 0) & (np.asarray(started) <= 0)).astype(float)
    return {"zero_streak": min(zs, 5) / 5.0, "returning": float(zs > 0) * sf,
            "mins_last1": float(minutes[-1]) / 90.0 if len(minutes) else 0.0,
            "sub_frac6": float(sub[-6:].mean()) if len(sub) else 0.0}


# ── Production (used by precompute.py) ────────────────────────────────────────

VAASTAV_URL = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{season}/{file}"

# Next-GW predictor per position, chosen on 2025/26 and checked on 2026/27
# (docs/MODEL_CHECK.md, "Two-season test", "Midfield mix" and "Phase 2, item 2b"):
#   GKP 0.9 v2 + 0.1 per-90 | DEF 0.9 v2 + 0.1 per-90 | MID 0.4 old model + 0.6 v2 | FWD 0.8 v2 + 0.2 per-90
# (MID was 0.7 old + 0.3 v2 until the Phase 2 minutes change made v2 better for midfielders;
#  GK was 1.0 v2 until Phase 2 item 3.)
NEXT_GW_MIX = {"GKP": {"v2": 0.9, "ppg90": 0.1}, "DEF": {"v2": 0.9, "ppg90": 0.1},
               "MID": {"old": 0.4, "v2": 0.6}, "FWD": {"v2": 0.8, "ppg90": 0.2}}
ODDS_WEIGHT = 0.75
N_WEEKS = 8

# Each source is put on the actual-points scale before mixing, per position:
# points = a + b * prediction for players with minutes in their last 3 GWs (zero stays zero),
# fitted on 2025/26 and checked on 2026/27 (analysis/rescale.py, docs/MODEL_CHECK.md "Scale").
# Without it the old model runs ~15% low for midfielders, so GW+1 sat below weeks 2-8.
# v2's row was refitted after the Phase 2 minutes change (analysis/out/cand_minutes_lean_v2_affine.json).
TO_ACTUAL = {
    "GKP": {"old": (1.214, 0.678), "v2": (-0.380, 1.161), "ppg90": (1.076, 0.563)},
    "DEF": {"old": (0.751, 0.830), "v2": (0.125, 0.928), "ppg90": (0.946, 0.552)},
    "MID": {"old": (0.805, 0.839), "v2": (0.112, 0.917), "ppg90": (0.908, 0.585)},
    "FWD": {"old": (1.005, 0.809), "v2": (0.137, 0.943), "ppg90": (1.049, 0.551)}
}


def prior_season_for(bootstrap: dict) -> str:
    """'2025-26' for a 2026/27 bootstrap (season year from the first GW deadline)."""
    y = pd.Timestamp(bootstrap["events"][0]["deadline_time"]).year
    return f"{y - 1}-{str(y)[2:]}"


def fetch_prior(season: str, dest: Path) -> Path:
    """Download last season's vaastav files (fixtures, teams, per-match player rows) if missing."""
    import requests
    dest.mkdir(parents=True, exist_ok=True)
    for f in ["fixtures.csv", "teams.csv", "gws/merged_gw.csv"]:
        out = dest / f.replace("/", "__")
        if out.exists() and out.stat().st_size > 0:
            continue
        r = requests.get(VAASTAV_URL.format(season=season, file=f), timeout=60)
        r.raise_for_status()
        out.write_bytes(r.content)
    return dest


def load_live_data(bootstrap: dict, fixtures_df: pd.DataFrame, history_df: pd.DataFrame, prior_dir: Path) -> Data:
    """Data for live projections from what precompute.py already has (bootstrap, fixtures, history)."""
    fx = fixtures_df.copy()
    fx["kickoff"] = pd.to_datetime(fx["kickoff_time"], utc=True)
    fx = fx.dropna(subset=["event"]).copy()
    fx["event"] = fx["event"].astype(int)
    team_names = {t["id"]: t["name"] for t in bootstrap["teams"]}
    deadlines = {e["id"]: pd.Timestamp(e["deadline_time"]) for e in bootstrap["events"]}
    players = pd.DataFrame([{"player_id": e["id"], "pos": POS_SHORT[e["element_type"]],
                             "name": f"{e['first_name']} {e['second_name']}"} for e in bootstrap["elements"]]).set_index("player_id")
    pm = history_df.copy()
    pm["pos"] = pm["player_id"].map(players["pos"])
    pm = pm.dropna(subset=["pos", "fixture"])
    for c in ["expected_goals", "expected_assists", "expected_goals_conceded"]:
        pm[c] = pd.to_numeric(pm[c], errors="coerce").fillna(0.0)
    for c in ["starts", "defensive_contribution", "saves", "bonus", "yellow_cards", "red_cards"]:
        pm[c] = pd.to_numeric(pm.get(c, 0), errors="coerce").fillna(0)
    pm["kickoff"] = pd.to_datetime(pm["kickoff_time"], utc=True)
    fx_by_id = fx.set_index("id")
    pm["team"] = np.where(pm["was_home"].astype(bool), pm["fixture"].map(fx_by_id["team_h"]),
                          pm["fixture"].map(fx_by_id["team_a"]))
    pm = pm.dropna(subset=["team"]).copy()
    pm["team"] = pm["team"].astype(int)
    xg = pm.groupby(["fixture", "team"])["expected_goals"].sum()
    tm = []
    for _, f in fx[fx["finished"] == True].iterrows():
        for home in (True, False):
            t, o = (f.team_h, f.team_a) if home else (f.team_a, f.team_h)
            tm.append({"fixture": f.id, "event": f.event, "kickoff": f.kickoff, "team": t, "opp": o, "home": home,
                       "goals": f.team_h_score if home else f.team_a_score,
                       "conceded": f.team_a_score if home else f.team_h_score,
                       "xg": float(xg.get((f.id, t), 0.0))})
    tm = pd.DataFrame(tm)
    tm["xg_opp"] = tm.set_index(["fixture", "opp"]).index.map(tm.set_index(["fixture", "team"])["xg"]).values
    tm = _add_sot(tm, pm)
    ls_tm, ls_player = _load_last_season(players, prior_dir)
    season = f"{int(prior_season_for(bootstrap)[:4]) + 1}-{str(int(prior_season_for(bootstrap)[:4]) + 2)[2:]}"
    return Data(bootstrap, fx, pm, tm, ls_tm, ls_player, team_names, deadlines, players, season=season)


def upcoming_market_lambdas(fixtures_df: pd.DataFrame, team_names: dict, odds_api_key: str | None = None):
    """Expected goals implied by upcoming EPL odds, per fixture id (or None if no source has any).
    Sources, in order: football-data.co.uk fixtures.csv (E0 rows), then The Odds API if a key is set."""
    import io
    import requests
    from scipy.optimize import minimize as _min

    name_to_id = {v: k for k, v in team_names.items()}
    alias = {"Man United": "Man Utd", "Manchester United": "Man Utd", "Tottenham": "Spurs",
             "Tottenham Hotspur": "Spurs", "Coventry": "Coventry City", "Hull": "Hull City",
             "Ipswich": "Ipswich Town", "Manchester City": "Man City", "Nottingham Forest": "Nott'm Forest",
             "Newcastle United": "Newcastle", "Brighton and Hove Albion": "Brighton", "Leeds United": "Leeds",
             "Wolverhampton Wanderers": "Wolves", "West Ham United": "West Ham", "AFC Bournemouth": "Bournemouth",
             "Sunderland AFC": "Sunderland"}
    tid = lambda n: name_to_id.get(alias.get(n, n))
    g = np.arange(11)

    def lambdas(ph, pa, po):
        def loss(x):
            grid = np.outer(poisson.pmf(g, np.exp(x[0])), poisson.pmf(g, np.exp(x[1])))
            over = grid[(g[:, None] + g[None, :]) >= 3].sum()
            return (np.tril(grid, -1).sum() - ph) ** 2 + (np.triu(grid, 1).sum() - pa) ** 2 + (over - po) ** 2
        r = _min(loss, np.log([1.4, 1.1]), method="Nelder-Mead")
        return float(np.exp(r.x[0])), float(np.exp(r.x[1]))

    rows = []
    try:  # football-data.co.uk
        r = requests.get("https://www.football-data.co.uk/fixtures.csv", timeout=30)
        r.raise_for_status()
        d = pd.read_csv(io.StringIO(r.content.decode("utf-8-sig", errors="replace")))
        for _, x in d[d["Div"] == "E0"].iterrows():
            h, a = tid(x.HomeTeam), tid(x.AwayTeam)
            if h and a and pd.notna(x.get("AvgH")) and pd.notna(x.get("Avg>2.5")):
                inv = np.array([1 / x.AvgH, 1 / x.AvgD, 1 / x.AvgA]); inv /= inv.sum()
                ou = np.array([1 / x["Avg>2.5"], 1 / x["Avg<2.5"]]); ou /= ou.sum()
                rows.append((h, a, *lambdas(inv[0], inv[2], ou[0]), "football-data"))
    except Exception:
        pass
    if not rows and odds_api_key:
        try:  # The Odds API: one call, h2h + totals (2 credits)
            r = requests.get("https://api.the-odds-api.com/v4/sports/soccer_epl/odds",
                             params={"apiKey": odds_api_key, "regions": "uk", "markets": "h2h,totals",
                                     "oddsFormat": "decimal"}, timeout=30)
            r.raise_for_status()
            for ev in r.json():
                h, a = tid(ev["home_team"]), tid(ev["away_team"])
                hp, dp, ap, ov, un = [], [], [], [], []
                for bk in ev.get("bookmakers", []):
                    for mk in bk.get("markets", []):
                        o = {oc["name"]: oc for oc in mk["outcomes"]}
                        if mk["key"] == "h2h" and {ev["home_team"], ev["away_team"], "Draw"} <= set(o):
                            hp.append(o[ev["home_team"]]["price"]); ap.append(o[ev["away_team"]]["price"]); dp.append(o["Draw"]["price"])
                        if mk["key"] == "totals" and "Over" in o and o["Over"].get("point") == 2.5:
                            ov.append(o["Over"]["price"]); un.append(o["Under"]["price"])
                if h and a and hp and ov:
                    inv = 1 / np.array([np.mean(hp), np.mean(dp), np.mean(ap)]); inv /= inv.sum()
                    ou = 1 / np.array([np.mean(ov), np.mean(un)]); ou /= ou.sum()
                    rows.append((h, a, *lambdas(inv[0], inv[2], ou[0]), "the-odds-api"))
        except Exception:
            pass
    if not rows:
        return None, "none"
    mk = pd.DataFrame(rows, columns=["team_h", "team_a", "lam_h_mkt", "lam_a_mkt", "source"])
    out = fixtures_df[["id", "team_h", "team_a"]].merge(mk, on=["team_h", "team_a"], how="left")
    # Only fixtures that have not kicked off yet, so last week's odds never leak in.
    return out.set_index("id")[["lam_h_mkt", "lam_a_mkt"]], mk["source"].iloc[0]


def ppg90_live(history_df: pd.DataFrame, bootstrap: dict) -> pd.Series:
    """Season points per 90 x recent minutes share x chance of playing, per player id."""
    h = history_df.sort_values(["player_id", "round"])
    g = h.groupby("player_id")
    pts, mins = g["total_points"].sum(), g["minutes"].sum()
    recent = g["minutes"].apply(lambda s: s.tail(3).mean())
    base = (pts / mins.replace(0, np.nan) * 90).fillna(0) * (recent.clip(0, 90) / 90)
    chance = pd.Series({e["id"]: (e["chance_of_playing_next_round"] if e["chance_of_playing_next_round"] is not None else 100)
                        for e in bootstrap["elements"]})
    return (base * chance.reindex(base.index).fillna(100) / 100).rename("ppg90")


NEWS_RETURN_RE = re.compile(r"(?:Expected back|until)\s+(\d{1,2})\s+([A-Z][a-z]{2})")


def parse_return_date(news: str, now: pd.Timestamp):
    """'Thigh injury - Expected back 27 Dec' / 'Suspended until 27 Dec' -> UTC date (or None)."""
    m = NEWS_RETURN_RE.search(news or "")
    if not m:
        return None
    try:
        d = pd.Timestamp(f"{m.group(1)} {m.group(2)} {now.year}", tz="UTC")
    except ValueError:
        return None
    if d < now - pd.Timedelta(days=60):      # e.g. 'Expected back 3 Jan' read in December
        d = d.replace(year=d.year + 1)
    return d


def return_gw_for_team(team_id: int, back: pd.Timestamp, fixtures_df: pd.DataFrame | None, events: list) -> int | None:
    """The first GW in which the player's own team plays on or after the return date (QA B9).
    Without fixtures, falls back to the first GW whose deadline is on or after the day before."""
    if fixtures_df is not None and not fixtures_df.empty and "kickoff_time" in fixtures_df.columns:
        f = fixtures_df[(fixtures_df["team_h"] == team_id) | (fixtures_df["team_a"] == team_id)]
        f = f[f["event"].notna()]
        ko = pd.to_datetime(f["kickoff_time"], utc=True, errors="coerce")
        later = f[ko >= back.normalize()]
        return int(later["event"].min()) if not later.empty else None
    return next((ev["id"] for ev in events if pd.Timestamp(ev["deadline_time"]) >= back - pd.Timedelta(days=1)), None)


def news_returns(bootstrap: dict, next_gw: int, now=None, fixtures_df: pd.DataFrame | None = None) -> dict:
    """Flagged players whose FPL news gives a return date after the next deadline.
    {player_id: {"return_gw", "suspended", "news", "name"}}"""
    now = pd.Timestamp(now or pd.Timestamp.now(tz="UTC"))
    events = sorted(bootstrap["events"], key=lambda e: e["id"])
    out = {}
    for e in bootstrap["elements"]:
        if e.get("status") not in ("i", "s", "d", "n"):
            continue
        d = parse_return_date(e.get("news", ""), now)
        if d is None:
            continue
        if "ineligible" in (e.get("news") or "").lower():
            # 'Ineligible to face parent club - Expected back 21 Dec': the date is the game he misses
            d = d + pd.Timedelta(days=1)
        gw = return_gw_for_team(e.get("team"), d, fixtures_df, events)
        if gw is None or gw <= next_gw:
            continue
        out[e["id"]] = {"return_gw": int(gw), "suspended": e.get("status") == "s", "news": e.get("news", ""),
                        "name": e.get("web_name", str(e["id"]))}
    return out


def return_ramp(info: dict, k: int) -> float:
    """Chance of playing in GW k for a player expected back in info['return_gw']:
    0 before; suspended -> 1.0 from the return GW; injured -> 0.5, 0.75, then 1.0."""
    r = info["return_gw"]
    if k < r:
        return 0.0
    if info.get("suspended"):
        return 1.0
    return {0: 0.5, 1: 0.75}.get(k - r, 1.0)


def project_live(bootstrap: dict, fixtures_df: pd.DataFrame, history_df: pd.DataFrame, next_gw: int,
                 prior_dir: Path, odds_api_key: str | None = None, n_weeks: int = N_WEEKS) -> tuple[pd.DataFrame, dict]:
    """v2 projections per player for next_gw .. next_gw + n_weeks - 1 (as of the next deadline).

    Returns (per-player frame with v2_gw{g}, v2_lo, v2_hi for the next GW; info dict)."""
    data = load_live_data(bootstrap, fixtures_df, history_df, prior_dir)
    odds, source = upcoming_market_lambdas(fixtures_df[fixtures_df["finished"] != True], data.team_names, odds_api_key)
    data.odds = odds
    m = ModelV2(data)
    # Live-only: FPL news return dates ("Expected back 27 Dec") replace the generic recovery ramp.
    m.live_overrides = news_returns(bootstrap, next_gw, fixtures_df=fixtures_df)
    last_gw = max(e["id"] for e in bootstrap["events"])
    weeks = [g for g in range(next_gw, next_gw + n_weeks) if g <= last_gw]
    mm = fit_minutes_models(m.feat, next_gw)
    out = pd.DataFrame(index=data.players.index)
    with_odds = 0
    for gw in weeks:
        r, lam = m.predict_gw(gw, live=True, minutes_models=mm, as_of_gw=next_gw,
                              odds_weight=ODDS_WEIGHT if odds is not None else 0.0)
        if odds is not None:
            with_odds += int(odds.reindex(lam["id"])["lam_h_mkt"].notna().sum())
        per = r.groupby("player_id").agg(x=("xpts", "sum"), lo=("lo", "sum"), hi=("hi", "sum"),
                                         ch=("chance_used", "first"))
        out[f"v2_gw{gw}"] = per["x"].reindex(out.index).fillna(0.0)   # blank GW -> 0
        out[f"ch_gw{gw}"] = per["ch"].reindex(out.index)
        if gw == next_gw:
            out["v2_lo"] = per["lo"].reindex(out.index).fillna(0.0)
            out["v2_hi"] = per["hi"].reindex(out.index).fillna(0.0)
    info = {"weeks": weeks, "odds_source": source, "fixtures_with_odds": with_odds,
            "news_returns": [{"player": v["name"], "news": v["news"], "return_gw": v["return_gw"]}
                             for v in m.live_overrides.values()]}
    return out, info


def to_actual(x, pos: str, src: str, active, chance):
    """Rescale one source's predictions to actual points for one position.

    Active players: chance * max(0, a + b * x / chance) - the chance of playing is taken out
    before the rescale and put back after, so a 0% player stays at 0. Zero predictions (blank GW,
    player left) stay 0; players with no recent minutes keep their raw value."""
    x = np.asarray(x, dtype=float)
    a, b = TO_ACTUAL[pos][src]
    c = np.asarray(chance, dtype=float)
    x0 = np.divide(x, c, out=np.zeros_like(x), where=c > 0)
    y = np.where(np.asarray(active, dtype=bool), c * np.maximum(0.0, a + b * x0), x)
    return np.where(x <= 0, 0.0, y)


def apply_next_gw_mix(pred_df: pd.DataFrame, proj: pd.DataFrame, ppg90: pd.Series, next_gw: int) -> pd.DataFrame:
    """Final next-GW expected_pts per position (NEXT_GW_MIX) plus proj_gw{g} columns for every week.

    Keeps every existing column. expected_pts / pts_low / pts_high are replaced for players that
    have a v2 projection; the old values are kept in xpts_old / pts_low_old / pts_high_old."""
    df = pred_df.copy()
    pid = df["player_id"]
    pos_short = df["position"].map({"Goalkeeper": "GKP", "Defender": "DEF", "Midfielder": "MID", "Forward": "FWD"})
    v2_next = pid.map(proj[f"v2_gw{next_gw}"]) if f"v2_gw{next_gw}" in proj else pd.Series(np.nan, index=df.index)
    have = v2_next.notna()
    df["xpts_old"] = df["expected_pts"]
    df["xpts_v2"] = v2_next
    df["ppg90"] = pid.map(ppg90).fillna(0.0)
    col = lambda name, default: pd.to_numeric(df[name], errors="coerce").fillna(default) if name in df.columns \
        else pd.Series(default, index=df.index, dtype=float)
    active = (col("roll3_mins", 0.0) > 0).values
    chance = (col("chance_of_playing", 100.0) / 100).clip(0, 1).values
    parts = {"old": df["xpts_old"].fillna(0.0), "v2": v2_next.fillna(0.0), "ppg90": df["ppg90"]}
    final = pd.Series(0.0, index=df.index)
    for pos, mix in NEXT_GW_MIX.items():
        mask = (pos_short == pos).values
        for src, w in mix.items():
            final[mask] += w * to_actual(parts[src].values[mask], pos, src, active[mask], chance[mask])
    df["pts_low_old"], df["pts_high_old"] = df["pts_low"], df["pts_high"]
    df.loc[have, "expected_pts"] = final[have].round(2)
    df.loc[have, "pts_low"] = pid[have].map(proj["v2_lo"]).round(2)
    df.loc[have, "pts_high"] = np.maximum(pid[have].map(proj["v2_hi"]), df.loc[have, "expected_pts"]).round(2)
    df["xpts_source"] = np.where(have, pos_short.map(lambda p: "+".join(f"{w:g}*{s}" for s, w in NEXT_GW_MIX.get(p, {}).items())), "old")
    weeks = sorted(int(c[5:]) for c in proj.columns if c.startswith("v2_gw"))
    for gw in weeks:
        if gw == next_gw:
            df[f"proj_gw{gw}"] = df["expected_pts"].round(2)
            continue
        col = pid.map(proj[f"v2_gw{gw}"]).fillna(0.0)
        # same scale as GW+1: v2's rescale with the chance of playing v2 used that week
        # (generic 25-pts-a-week recovery, or the FPL-news return ramp)
        ch_k = np.minimum(1.0, chance + 0.25 * (gw - next_gw))
        if f"ch_gw{gw}" in proj:
            used = pid.map(proj[f"ch_gw{gw}"]).values
            ch_k = np.where(np.isnan(used), ch_k, used)
        scaled = col.values.copy()
        for pos in NEXT_GW_MIX:
            mask = (pos_short == pos).values
            scaled[mask] = to_actual(col.values[mask], pos, "v2", active[mask], ch_k[mask])
        df[f"proj_gw{gw}"] = np.round(scaled, 2)
    df["proj_total"] = df[[f"proj_gw{gw}" for gw in weeks]].sum(axis=1).round(2)
    return df
