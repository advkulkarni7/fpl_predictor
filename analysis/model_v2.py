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
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
LS_DIR = CACHE / "vaastav_2025-26"

# ── 2026/27 scoring (unchanged from 2025/26 for these items) ─────────────────
GOAL_PTS = {"GKP": 10, "DEF": 6, "MID": 5, "FWD": 4}
CS_PTS = {"GKP": 4, "DEF": 4, "MID": 1, "FWD": 0}
ASSIST_PTS = 3
DC_THRESHOLD = {"DEF": 10, "MID": 12, "FWD": 12}   # 2 pts, capped; GKs not eligible
DC_PTS = 2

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

    players = pd.DataFrame([{"player_id": e["id"], "pos": POS_SHORT[e["element_type"]],
                             "name": f"{e['first_name']} {e['second_name']}"} for e in boot["elements"]]).set_index("player_id")
    ls_tm, ls_player = _load_last_season(players, LS_DIR)
    return Data(boot, fx, pm, tm, ls_tm, ls_player, team_names, deadlines, players)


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
    players = (pm.sort_values("kickoff").groupby("player_id").agg(pos=("pos", "last"), name=("name", "last")))
    ls_tm, ls_player = _load_last_season(players, CACHE / f"vaastav_{prior_season}")
    return Data(None, fx, pm, tm, ls_tm, ls_player, team_names, deadlines, players)


def _load_last_season(players, ls_dir):
    m = pd.read_csv(ls_dir / "gws__merged_gw.csv")
    fxl = pd.read_csv(ls_dir / "fixtures.csv")
    tl = pd.read_csv(ls_dir / "teams.csv")
    has_dc = "defensive_contribution" in m.columns
    if not has_dc:
        m["defensive_contribution"] = 0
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
            rows.append({"team_name": tname, "opp_name": oname, "home": home,
                         "kickoff": pd.Timestamp(f.kickoff_time),
                         "goals": f.team_h_score if home else f.team_a_score,
                         "xg": float(xg.get((f.id, tname), np.nan))})
    ls_tm = pd.DataFrame(rows).dropna(subset=["xg"])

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
        ls_saves=("saves", "sum"), ls_yc=("yellow_cards", "sum"), ls_rc=("red_cards", "sum"),
        ls_matches=("fixture", "nunique"),
    ).reset_index()
    # Match last season to this season's players by full name.
    full = players[["name"]].reset_index()
    ls_player = full.merge(agg, on="name", how="inner").drop(columns="name").set_index("player_id")
    return ls_tm, ls_player


# ── 1. Team model ─────────────────────────────────────────────────────────────

def _fit_poisson_ratings(att, dfn, home, y, w, teams, prior_a, prior_d, lam):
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
        loss = np.sum(w * (lam_ - y * eta)) + lam * (np.sum((a - pa) ** 2) + np.sum((d - pd_) ** 2))
        r = w * (lam_ - y)
        g = np.zeros_like(theta)
        g[0] = r.sum()
        g[1] = (r * home).sum()
        g[2:2 + n] = np.bincount(ai, r, n) + 2 * lam * (a - pa)
        g[2 + n:] = np.bincount(di, r, n) + 2 * lam * (d - pd_)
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
                                teams, prior_a, prior_d, PRIOR_STRENGTH)


def fixture_lambdas(model: dict, fixtures: pd.DataFrame) -> pd.DataFrame:
    """Expected goals per side for each fixture row (team_h, team_a)."""
    out = fixtures[["id", "event", "team_h", "team_a", "kickoff"]].copy()
    out["lam_h"] = np.exp(model["mu"] + model["home"] + out.team_h.map(model["att"]) + out.team_a.map(model["def"]))
    out["lam_a"] = np.exp(model["mu"] + out.team_a.map(model["att"]) + out.team_h.map(model["def"]))
    out["cs_h"], out["cs_a"] = np.exp(-out["lam_a"]), np.exp(-out["lam_h"])
    out["score_h"], out["score_a"] = 1 - np.exp(-out["lam_h"]), 1 - np.exp(-out["lam_a"])
    return out


# ── 2. Minutes model ──────────────────────────────────────────────────────────

MIN_FEATURES = ["start_last1", "start_frac3", "start_frac6", "start_frac_season", "app_frac6",
                "min_per_start6", "ls_start_rate", "rest_days", "n_prev", "is_gk"]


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
    pm["y_start"] = started
    pm["y_app"] = app
    pm["y_60"] = (pm["minutes"] >= 60).astype(float)
    return pm


def fit_minutes_models(feat: pd.DataFrame, before_round: int) -> dict:
    tr = feat[(feat["round"] < before_round) & (feat["round"] >= 2)]
    models = {}
    for y in ["y_start", "y_app", "y_60"]:
        m = LogisticRegression(C=1.0, max_iter=500)
        m.fit(tr[MIN_FEATURES].values, tr[y].values)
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
    wsum = lambda col: (pm[col] * pm["w"]).groupby(pm["player_id"]).sum()
    cur = pd.DataFrame({
        "xg": wsum("expected_goals"), "xa": wsum("expected_assists"),
        "expo": wsum("expo"), "expo_a": wsum("expo_a"), "expo_c": wsum("expo_c"),
        "saves": wsum("saves"), "dc_hits": wsum("dc_hit"), "app60": wsum("app60"),
        "apps": wsum("app"), "bonus": wsum("bonus"), "yc": wsum("yellow_cards"), "rc": wsum("red_cards"),
        "mins": wsum("minutes"),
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
        # GK saves per unit of opponent xG faced
        sv, ec = cur["saves"][mask], cur["expo_c"][mask]
        out.loc[mask, "save_ratio"] = (sv + 3.0 * sv.sum() / max(ec.sum(), 1)) / (ec + 3.0)
    if "DEF" in out["pos"].values:
        pass
    out.loc[out["pos"] == "GKP", "dc_rate"] = 0.0
    return out


# ── 4. Points ─────────────────────────────────────────────────────────────────

def _e_floor_div(lam, k, nmax=15):
    """E[floor(X/k)] for X ~ Poisson(lam), vectorised."""
    x = np.arange(nmax + 1)
    pmf = poisson.pmf(x[None, :], np.asarray(lam)[:, None])
    return (pmf * (x // k)[None, :]).sum(axis=1)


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
    cs = np.exp(-r["lam_against"])
    gpts = r["pos"].map(GOAL_PTS)
    cpts = r["pos"].map(CS_PTS)
    defn = r["pos"].isin(["GKP", "DEF"]).astype(float)
    r["pts_app"] = p_sub * 1 + r["p_60"] * 2
    r["pts_goals"] = gpts * r["xg"]
    r["pts_assists"] = ASSIST_PTS * r["xa"]
    r["pts_cs"] = cpts * r["p_60"] * cs
    r["pts_gc"] = -defn * r["p_60"] * _e_floor_div(r["lam_against"].values, 2)
    gk = (r["pos"] == "GKP").astype(float)
    r["pts_saves"] = gk * r["p_60"] * _e_floor_div((r["save_ratio"] * r["lam_against"]).values, 3)
    r["pts_dc"] = DC_PTS * r["p_60"] * r["dc_rate"].fillna(0)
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
    conceded = rng.poisson(np.broadcast_to(lam_ag, (n, S)))
    gpts = r["pos"].map(GOAL_PTS).values[:, None]
    cpts = r["pos"].map(CS_PTS).values[:, None]
    defn = r["pos"].isin(["GKP", "DEF"]).values[:, None]
    gk = (r["pos"] == "GKP").values[:, None]
    saves = rng.poisson(r["save_ratio"].values[:, None] * lam_ag * np.ones((1, S)))
    dc = rng.random((n, S)) < r["dc_rate"].fillna(0).values[:, None]
    bonus = np.minimum(rng.poisson(np.broadcast_to(r["pts_bonus"].values[:, None] / np.maximum(papp, 0.05), (n, S))), 3)
    pts = (np.where(state60, 2, np.where(statesub, 1, 0)) + gpts * g + ASSIST_PTS * a
           + state60 * (cpts * (conceded == 0) - defn * (conceded // 2) + gk * (saves // 3) + DC_PTS * dc)
           + (state60 | statesub) * bonus)
    return pd.DataFrame({"lo": np.quantile(pts, q[0], axis=1), "hi": np.quantile(pts, q[1], axis=1)}, index=r.index)


# ── Assemble a gameweek ───────────────────────────────────────────────────────

class ModelV2:
    def __init__(self, data: Data | None = None):
        self.data = data or load_data()
        self.prior = last_season_prior(self.data)
        self.feat = minutes_features(self.data)

    def predict_gw(self, k: int, live: bool = False, minutes_models=None,
                   odds_weight: float = 0.0, cs_cal=None, xg_cal=None) -> pd.DataFrame:
        """Expected points for every player-fixture in GW k, using data before GW k's deadline.

        odds_weight: share of the market's expected goals in a log-linear blend with the team model
                     (needs data.odds; fixtures without odds keep the model value).
        cs_cal:      (a, b) logistic recalibration of the clean-sheet chance, applied by
                     adjusting each side's expected goals conceded so exp(-lam) matches it.
        xg_cal:      (c, d) per-90 player xG recalibration x' = c * x**d.
        """
        d = self.data
        before = d.deadlines[k]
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
        lam["cs_h"], lam["cs_a"] = np.exp(-lam["lam_a"]), np.exp(-lam["lam_h"])
        lam["score_h"], lam["score_a"] = 1 - np.exp(-lam["lam_h"]), 1 - np.exp(-lam["lam_a"])
        mm = minutes_models or fit_minutes_models(self.feat, k)
        rates = player_rates(d, before, k)

        # Player-fixture rows for GW k with pre-match minutes features.
        if live:
            rows = self._live_rows(k, lam)
        else:
            rows = self.feat[self.feat["round"] == k].copy()
        Xm = rows[MIN_FEATURES].values
        rows["p_start"] = mm["y_start"].predict_proba(Xm)[:, 1]
        rows["p_app"] = np.maximum(mm["y_app"].predict_proba(Xm)[:, 1], rows["p_start"])
        rows["p_60"] = np.minimum(mm["y_60"].predict_proba(Xm)[:, 1], rows["p_app"])
        if live:
            ch = rows["chance"].fillna(100) / 100.0
            for c in ["p_start", "p_app", "p_60"]:
                rows[c] *= ch
        lam_i = lam.set_index("id")
        home = rows["was_home"].astype(bool).values
        rows["lam_for"] = np.where(home, rows["fixture"].map(lam_i["lam_h"]), rows["fixture"].map(lam_i["lam_a"]))
        rows["lam_against"] = np.where(home, rows["fixture"].map(lam_i["lam_a"]), rows["fixture"].map(lam_i["lam_h"]))
        rows = rows.join(rates.drop(columns="pos"), on="player_id")
        for c, v in [("share_xg", 0.0), ("share_xa", 0.0), ("dc_rate", 0.0), ("bonus_rate", 0.0),
                     ("yc90", 0.0), ("rc90", 0.0), ("save_ratio", 0.0)]:
            rows[c] = rows[c].fillna(v)
        if xg_cal is not None:
            c_, d_ = xg_cal
            x = (rows["share_xg"] * rows["lam_for"]).clip(lower=1e-6)
            rows["share_xg"] = rows["share_xg"] * (c_ * x ** d_) / x
        r = expected_points(rows, live=live)
        q = simulate_quantiles(r, seed=k)
        r["lo"], r["hi"] = q["lo"], q["hi"]
        return r, lam

    def _live_rows(self, k, lam):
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
                    "chance": e["chance_of_playing_next_round"],
                    "pen_bump": 0.05 if e.get("penalties_order") == 1 else 0.0,
                })
        return pd.DataFrame(rows)
