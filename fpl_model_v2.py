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

from fpl_season import counted_fixture_ids, match_clubs, news_date
import transfer_maths as tm
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "analysis" / "cache"          # analysis/backtest data (not used in production)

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
# Finish phase 3 (24 Dec 2026, docs/MODEL_CHECK.md): each more accurate in both seasons, kept; was 3.0 / False / None
SAVE_PSEUDO_XG = 6.0       # a keeper's saves per xG faced: pseudo-exposure of the keepers' average (audit A5-03)
SAVE_LAST_SEASON = True    # ... with last season's saves and xG faced at W_LAST (audit A5-03)
CLUB_OUTFIELD_STARTERS = 10.0   # a club-match's outfield start chances scaled to this many (audit A5-01); None: as modelled
CLUB_KEEPERS = 1.0              # and its keepers' to this many (audit A5-02); None: as modelled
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
    tm: pd.DataFrame              # this season team-match rows (played: the same fixtures as pm, _played)
    ls_tm: pd.DataFrame           # last season team-match rows
    ls_player: pd.DataFrame       # last season per-player aggregates (by this season's id)
    team_names: dict
    deadlines: dict
    players: pd.DataFrame = None  # index player_id: pos, name
    odds: pd.DataFrame = None     # per fixture id: lam_h_mkt, lam_a_mkt (optional)
    season: str = ""              # e.g. "2026-27"
    other_fx: pd.DataFrame = None # non-PL fixtures of PL clubs: team (id), kickoff, comp, europe (item 8)


def _played(fx: pd.DataFrame, pm: pd.DataFrame) -> set[int]:
    """The fixtures the team table and the player rows are both built from: FPL counts them (fpl_season.
    counted_fixture_ids: finished_provisional or finished, with score and stats) and the player rows hold
    them. A fixture on one side only would count a player's saves, goals or chances without his team's totals
    (or a team's goals without its players' xG)."""
    return counted_fixture_ids(fx) & set(pd.to_numeric(pm["fixture"], errors="coerce").dropna().astype(int))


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

    # Team-match rows from the played fixtures (_played: the same set as the player rows), team xG = sum of
    # players' xG.
    played = _played(fx, pm)
    pm = pm[pm["fixture"].isin(played)].copy()
    xg = pm.groupby(["fixture", "team"])["expected_goals"].sum()
    done = fx[fx["id"].isin(played)]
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
    prior = prior_season_for(boot)
    season = f"{int(prior[:4]) + 1}-{str(int(prior[:4]) + 2)[2:]}"
    ls_tm, ls_player = _load_last_season(players, CACHE / f"vaastav_{prior}")
    return Data(boot, fx, pm, tm, ls_tm, ls_player, team_names, deadlines, players, season=season)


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
    played = _played(fx, pm)
    pm = pm[pm["fixture"].isin(played)].copy()
    xg = pm.groupby(["fixture", "team"])["expected_goals"].sum()
    tm = []
    for _, f in fx[fx["id"].isin(played)].iterrows():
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
    ls_names = tl.set_index("id")["name"].to_dict()
    m["expected_goals"] = m["expected_goals"].astype(float)
    m["expected_assists"] = m["expected_assists"].astype(float)
    m["kickoff"] = pd.to_datetime(m["kickoff_time"], utc=True)
    played = _played(fxl, m)
    m = m[m["fixture"].isin(played)].copy()
    xg = m.groupby(["fixture", "team"])["expected_goals"].sum()
    rows = []
    for _, f in fxl[fxl["id"].isin(played)].iterrows():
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
    opp = ls_tm.set_index(["fixture", "team_name"])["opp_name"]
    m["opp_xg"] = [xg.get((f, opp.get((f, t))), np.nan) for f, t in zip(m["fixture"], m["team"])]
    m["exposure_c"] = m["opp_xg"].fillna(0) * m["minutes"] / 90.0      # opponent xG faced while on the pitch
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
        ls_saves=("saves", "sum"), ls_expo_c=("exposure_c", "sum"), ls_yc=("yellow_cards", "sum"), ls_rc=("red_cards", "sum"),
        ls_matches=("fixture", "nunique"),
    ).reset_index()
    agg["ls_clubs"] = agg["name"].map(m.sort_values("kickoff").groupby("name")["team"].agg(lambda s: tuple(dict.fromkeys(s))))
    # Match last season to this season's players by full name.
    full = players[["name"]].reset_index()
    ls_player = full.merge(agg, on="name", how="inner").drop(columns="name").set_index("player_id")
    return ls_tm, ls_player


def _team_xg(pm: pd.DataFrame) -> pd.Series:
    """Each team-match's expected goals, by (fixture, team): its players' added up. Where FPL left a player's empty, what
    the other side was expected to concede (its full-match players' figure: the same total, within 0.05 in 94% of
    2026/27's first 360 team-matches), so an empty value never counts as 0; missing when that isn't given either."""
    xg = pm.groupby(["fixture", "team"])["expected_goals"].sum()
    full_match = pm[pm["minutes"] >= 90]
    for f, t in pm.loc[pm["expected_goals"].isna(), ["fixture", "team"]].drop_duplicates().itertuples(index=False):
        xg[(f, t)] = full_match.loc[(full_match["fixture"] == f) & (full_match["team"] != t), "expected_goals_conceded"].max()
    return xg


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
    y = np.where(np.isnan(y), tm["goals"].values, y)      # goals alone for a match without expected goals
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

# Phase 2 item 8: congestion from every competition (all_comps.py: Champions League, Europa League,
# Conference League, FA Cup, League Cup). Tested against MIN_FEATURES_LEAN and NOT kept (no better at
# predicting starts, ranking worse for GK 2025/26 and FWD 2026/27, replay -0.46; MODEL_CHECK item 8).
# Computed only when attach_all_comps has been called (analysis).
MIN_FEATURES_CONG = MIN_FEATURES_LEAN + ["rest_before_all", "rest_after_all", "m7_all", "m10_all",
                                         "cup_near", "rot_risk", "rot_risk_x_start"]
ROT_PRIOR, ROT_PSEUDO = 0.3, 3.0   # club rotation after a midweek game: prior share of starters changed


def attach_all_comps(data: Data, cache_dir: Path) -> Data:
    """Non-PL fixtures of this season's clubs (all_comps.club_fixtures), as team ids."""
    try:
        import all_comps
        names = list(data.team_names.values())
        f = all_comps.club_fixtures([data.season], names, cache_dir)
        ids = {v: k for k, v in data.team_names.items()}
        f["team"] = f["team"].map(ids)
        data.other_fx = f.dropna(subset=["team"]).astype({"team": int})
    except Exception as exc:                        # the model runs without them; the run's log says so
        print(f"Other competitions' fixtures unavailable: {type(exc).__name__}: {exc}")
        data.other_fx = None
    return data


def _club_schedule(data: Data) -> pd.DataFrame:
    """Every club match with a date: Premier League fixtures plus other competitions."""
    fx = data.fixtures.dropna(subset=["kickoff"])
    pl = pd.concat([fx[["team_h", "kickoff"]].rename(columns={"team_h": "team"}),
                    fx[["team_a", "kickoff"]].rename(columns={"team_a": "team"})]).assign(pl=True)
    o = data.other_fx
    if o is not None and len(o):
        pl = pd.concat([pl, o[["team", "kickoff"]].assign(pl=False)], ignore_index=True)
    pl["kickoff"] = pd.to_datetime(pl["kickoff"], utc=True)
    return pl.dropna(subset=["team"]).astype({"team": int}).sort_values(["team", "kickoff"]).reset_index(drop=True)


def _club_rotation(pm: pd.DataFrame, sched: pd.DataFrame) -> pd.DataFrame:
    """Per PL team-match: share of starters changed from the club's previous PL match, whether a
    non-PL game came within 4 days before, and the club's rotation rate after such games from its
    earlier matches only (shrunk to ROT_PRIOR)."""
    st = pm[pm["starts"] > 0].groupby(["team", "kickoff"])["player_id"].apply(frozenset).reset_index()
    st = st.sort_values(["team", "kickoff"])
    st["prev"] = st.groupby("team")["player_id"].shift(1)
    st["churn"] = [1 - len(a & b) / 11.0 if isinstance(b, frozenset) else np.nan for a, b in zip(st["player_id"], st["prev"])]
    other = sched[~sched["pl"]]
    st["cup_before4"] = [bool(((other["team"] == t) & (other["kickoff"] < k) & (other["kickoff"] >= k - pd.Timedelta(days=4))).any())
                         for t, k in zip(st["team"], st["kickoff"])]
    hit = st["churn"].where(st["cup_before4"])
    g = st.groupby("team")
    cum_sum = hit.fillna(0).groupby(st["team"]).cumsum() - hit.fillna(0)
    cum_n = hit.notna().astype(int).groupby(st["team"]).cumsum() - hit.notna().astype(int)
    st["rot_club"] = (cum_sum + ROT_PSEUDO * ROT_PRIOR) / (cum_n + ROT_PSEUDO)
    return st[["team", "kickoff", "churn", "cup_before4", "rot_club"]]


def congestion_features(rows: pd.DataFrame, data: Data, rot: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add the all-competition congestion features to rows with team and kickoff (past or future).
    Unknown future dates (cup draws not made) just aren't in the schedule; a missing next match counts
    as a normal week's rest."""
    rows = rows.copy()
    sched = _club_schedule(data)
    n = len(rows)
    out = {c: np.zeros(n) for c in ["rest_before_all", "rest_after_all", "m7_all", "m10_all", "cup_near", "cup_before4"]}
    ko = pd.to_datetime(rows["kickoff"], utc=True).values
    team = rows["team"].values
    by_team = {t: (g["kickoff"].values, g["pl"].values) for t, g in sched.groupby("team")}
    h1, d1 = np.timedelta64(1, "h"), np.timedelta64(1, "D")
    for i in range(n):
        ks, pls = by_team.get(team[i], (np.array([], dtype="datetime64[ns]"), np.array([], dtype=bool)))
        k = ko[i]
        before, after = ks[ks < k - h1], ks[ks > k + h1]
        out["rest_before_all"][i] = np.clip((k - before[-1]) / d1, 2, 14) / 7 if len(before) else 1.0
        out["rest_after_all"][i] = np.clip((after[0] - k) / d1, 2, 14) / 7 if len(after) else 1.0
        out["m7_all"][i] = ((ks < k - h1) & (ks >= k - 7 * d1)).sum() / 3
        out["m10_all"][i] = ((ks < k - h1) & (ks >= k - 10 * d1)).sum() / 3
        cup = ks[~pls]
        out["cup_near"][i] = float((np.abs((cup - k) / d1) <= 3).any()) if len(cup) else 0.0
        out["cup_before4"][i] = float(((cup < k) & (cup >= k - 4 * d1)).any()) if len(cup) else 0.0
    for c, v in out.items():
        rows[c] = v
    rows["rot_club"] = ROT_PRIOR
    if rot is not None and len(rot):
        q = pd.DataFrame({"_i": np.arange(n), "team": team.astype(int), "kickoff": pd.to_datetime(ko, utc=True)})
        r = rot[["team", "kickoff", "rot_club"]].astype({"team": int}).sort_values("kickoff")
        m = pd.merge_asof(q.sort_values("kickoff"), r, on="kickoff", by="team", direction="backward")
        rows["rot_club"] = m.sort_values("_i")["rot_club"].fillna(ROT_PRIOR).values
    rows["rot_risk"] = rows["rot_club"] * rows["cup_before4"]
    rows["rot_risk_x_start"] = rows["rot_risk"] * rows.get("start_frac6", 0.0)
    return rows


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
    if data.other_fx is not None:   # item 8 analysis only: not kept, so production never attaches it
        pm = congestion_features(pm, data, _club_rotation(pm, _club_schedule(data)))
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
    # in a European competition this season (from all_comps; 0 without that data)
    o = getattr(data, "other_fx", None)
    eu = set(o.loc[o["europe"].astype(bool), "team"]) if o is not None and len(o) else set()
    pm["in_europe"] = pm["team"].isin(eu).astype(float)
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


MIN_TRAIN_ROWS = 200   # fewer this-season rows than this (GW1-2 deadlines): last season's start rate


class _LastSeasonRate:
    """Minutes "model" for the first GWs of a season, before rounds 2+ exist to train on: the chance of
    starting is the player's start rate last season (ls_start_rate); appearing a little more likely,
    60 minutes a little less. Not backtested (the walk-forward starts at GW4)."""
    def __init__(self, features: list, target: str):
        self.i = features.index("ls_start_rate")
        self.target = target

    def predict_proba(self, X):
        start = np.clip(np.asarray(X, dtype=float)[:, self.i], 0.02, 0.98)
        p = {"y_start": start, "y_app": np.minimum(0.98, start + 0.10), "y_60": 0.85 * start}[self.target]
        return np.column_stack([1 - p, p])


def fit_minutes_models(feat: pd.DataFrame, before_round: int, features=None, kind=None) -> dict:
    features = features or MINUTES_FEATURES
    kind = kind or MINUTES_KIND
    tr = feat[(feat["round"] < before_round) & (feat["round"] >= 2)]
    models = {"features": features}
    if len(tr) < MIN_TRAIN_ROWS or any(tr[y].nunique() < 2 for y in ["y_start", "y_app", "y_60"]):
        return {**models, **{y: _LastSeasonRate(features, y) for y in ["y_start", "y_app", "y_60"]}}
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
    """Shrunk per-player shares (xG, xA) and rates (DC hit, bonus, saves, cards) as of a deadline. A match counts in a
    share or the save rate only when FPL gave both the player's figure and the total it's measured against: a missing
    one leaves that match out, never as 0 (audit F19)."""
    pm = data.pm[data.pm["kickoff"] < before].copy()
    tm = data.tm.set_index(["fixture", "team"])
    pm["team_xg"] = pm.set_index(["fixture", "team"]).index.map(tm["xg"]).values
    pm["team_xgc"] = pm.set_index(["fixture", "team"]).index.map(tm["xg_opp"]).values
    team_xa = pm.groupby(["fixture", "team"])["expected_assists"].sum()
    gaps = pm.loc[pm["expected_assists"].isna(), ["fixture", "team"]].drop_duplicates()
    team_xa = team_xa.astype(float).drop(pd.MultiIndex.from_frame(gaps))      # his team's total isn't known either
    pm["team_xa"] = pm.set_index(["fixture", "team"]).index.map(team_xa).values
    f = pm["minutes"] / 90.0
    pm["expo"], pm["expo_a"], pm["expo_c"] = pm["team_xg"] * f, pm["team_xa"] * f, pm["team_xgc"] * f
    for figure, total in (("expected_goals", "expo"), ("expected_assists", "expo_a"), ("saves", "expo_c")):
        known = pm[figure].notna() & pm[total].notna()
        pm[figure], pm[total] = pm[figure].where(known), pm[total].where(known)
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
    # last season's columns as numbers first: fillna on a column of mixed objects downcasts, which pandas will stop doing
    # (audit A1-04: a future pandas could change these figures silently)
    tot = lambda c, lc: cur[c] + lw * ls[lc].astype(float).fillna(0)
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
        out.loc[mask, "prior_xg"], out.loc[mask, "prior_xa"] = prior_xg, prior_xa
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
        # GK saves per unit of opponent xG faced, shrunk to the keepers' average
        if SAVE_LAST_SEASON:
            sv, ec = tot("saves", "ls_saves")[mask], tot("expo_c", "ls_expo_c")[mask]
        else:
            sv, ec = cur["saves"][mask], cur["expo_c"][mask]
        k3 = SAVE_PSEUDO_XG
        out.loc[mask, "save_ratio"] = (sv + k3 * sv.sum() / max(ec.sum(), 1)) / (ec + k3)
    if "DEF" in out["pos"].values:
        pass
    out.loc[out["pos"] == "GKP", "dc_rate"] = 0.0
    return out


def _fill_to(p: np.ndarray, target: float) -> np.ndarray:
    """p scaled so it sums to target, no value over 1 (what a capped player can't take goes to the others)."""
    p = p.astype(float).copy()
    if p.sum() >= target:                     # scaling down: one factor, nothing goes over 1
        return p * (target / p.sum())
    for _ in range(20):
        free = p < 1.0 - 1e-9
        room = target - p[~free].sum()
        s = p[free].sum()
        if s <= 0 or room <= 0:
            break
        p[free] *= room / s
        if (p <= 1.0 + 1e-9).all():
            break
        p = np.minimum(p, 1.0)
    return np.minimum(p, 1.0)


def scale_club_starts(rows: pd.DataFrame, outfield: float | None = None, keepers: float | None = None) -> pd.DataFrame:
    """Each club-match's start chances scaled to `outfield` outfield starters and `keepers` keepers (audit A5-01,
    A5-02): the model gives each player's chance alone, so a club's can add to 7.6 or 11.6 starters. Each player's
    chance to play and to play 60 minutes move by his start chance's factor (they decide his points)."""
    r = rows.copy()
    for is_gk, target in ((False, outfield), (True, keepers)):
        if target is None:
            continue
        idx = r.index[(r["pos"] == "GKP") == is_gk]
        for _, g in r.loc[idx].groupby(["team", "fixture"]):
            p0 = g["p_start"].values
            if p0.sum() <= 0:
                continue
            p1 = _fill_to(p0, target)
            f = np.where(p0 > 0, p1 / np.where(p0 > 0, p0, 1.0), 1.0)
            app = np.minimum(g["p_app"].values * f, 1.0)
            r.loc[g.index, "p_start"] = p1
            r.loc[g.index, "p_app"] = np.maximum(app, p1)
            r.loc[g.index, "p_60"] = np.minimum(g["p_60"].values * f, r.loc[g.index, "p_app"].values)
    return r


RATE_COLS = ["share_xg", "share_xa", "dc_rate", "bonus_rate", "yc90", "rc90", "save_ratio"]
FILL_NEW_PLAYERS = True   # position priors for players with no history (False: 0, the old behaviour)


def fill_new_players(rows: pd.DataFrame, rates: pd.DataFrame) -> pd.DataFrame:
    """Players with no Premier League history (new arrivals, promoted squads' unknowns) have no row in
    `rates`: give them their position's prior xG/xA share and the position median of the other rates
    (they used to get 0, i.e. no goals, assists or bonus until they had played)."""
    rows = rows.copy()
    prior = {"share_xg": rates.groupby("pos")["prior_xg"].first() if "prior_xg" in rates else None,
             "share_xa": rates.groupby("pos")["prior_xa"].first() if "prior_xa" in rates else None}
    for c in RATE_COLS:
        if c not in rows.columns:
            rows[c] = np.nan
        fill = prior.get(c) if FILL_NEW_PLAYERS else None
        if fill is None and FILL_NEW_PLAYERS and c in rates.columns:
            fill = rates.groupby("pos")[c].median()
        if fill is not None:
            rows[c] = rows[c].fillna(rows["pos"].map(fill))
        rows[c] = rows[c].fillna(0.0)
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
    xa60 = r["share_xa"] * r["lam_for"] * min_60 / 90.0
    xasub = r["share_xa"] * r["lam_for"] * min_sub / 90.0
    r["p_assist"] = r["p_60"] * (1 - np.exp(-xa60)) + p_sub * (1 - np.exp(-xasub))
    r["p_cs_team"] = cs
    return r


POINT_PARTS = ("pts_app", "pts_goals", "pts_assists", "pts_cs", "pts_gc", "pts_saves", "pts_dc", "pts_bonus",
               "pts_cards")      # expected_points' components, which add up to xpts
RECENT_GAMES = 6                 # an opponent's goals and expected goals conceded over its last 6 games
LAST_SCORES = 5                  # a player's last 5 FPL scores
DETAIL_MIN_APP = 0.05            # fixture details only for players with at least a 5% chance to play


def team_recent_defence(tm: pd.DataFrame, n: int = RECENT_GAMES) -> pd.DataFrame:
    """Per team (index), its goals conceded (gc), expected goals conceded (xgc) and games over its last n finished
    games, from the model's team-match rows."""
    if tm is None or tm.empty:
        return pd.DataFrame(columns=["gc", "xgc", "games"])
    last = tm.sort_values("kickoff").groupby("team").tail(n)
    return last.groupby("team").agg(gc=("conceded", "sum"), xgc=("xg_opp", lambda s: s.sum(skipna=False)),
                                    games=("conceded", "size"))


def last_scores(pm: pd.DataFrame, n: int = LAST_SCORES) -> pd.Series:
    """Per player (index), his last n matches' FPL points, oldest first, as '2 8 1 6 13' (games he was in the
    squad for, minutes or not)."""
    if pm is None or pm.empty or "total_points" not in pm.columns:
        return pd.Series(dtype=str)
    pts = pd.to_numeric(pm["total_points"], errors="coerce")
    last = pm.assign(_p=pts).dropna(subset=["_p"]).sort_values("kickoff").groupby("player_id").tail(n)
    return last.groupby("player_id")["_p"].apply(lambda s: " ".join(str(int(v)) for v in s))


def fixture_details(r: pd.DataFrame, lam: pd.DataFrame, gw: int, defence: pd.DataFrame, scores: pd.Series) -> pd.DataFrame:
    """The model's numbers behind each player-fixture of GW gw: his team's expected goals for and against and its
    clean-sheet chance, his opponent's goals and expected goals conceded over its last RECENT_GAMES, his chance to
    start, play, score and assist, expected saves, points by component (POINT_PARTS, adding up to xpts) and his last
    LAST_SCORES scores. Players with under DETAIL_MIN_APP chance to play are left out."""
    if r is None or r.empty:
        return pd.DataFrame()
    fx = lam.set_index("id")
    home = r["was_home"].astype(bool).to_numpy()
    opp = np.where(home, r["fixture"].map(fx["team_a"]), r["fixture"].map(fx["team_h"]))
    out = pd.DataFrame({
        "gw": int(gw), "fixture": r["fixture"].astype(int), "player_id": r["player_id"].astype(int),
        "team": r["team"].astype(int), "opp": pd.Series(opp, index=r.index).astype("Int64"), "home": home.astype(int),
        "team_xg": r["lam_for"], "team_xga": r["lam_against"], "team_cs": cs_prob(r["lam_against"]),
        "p_start": r["p_start"], "p_app": r["p_app"], "p_score": r["p_goal"], "p_assist": r["p_assist"],
        "xg": r["xg"], "xa": r["xa"], "exp_saves": np.where(r["pos"] == "GKP", r["exp_saves"], 0.0),
        **{c: r[c] for c in POINT_PARTS}, "xpts": r["xpts"],
    })
    d = defence.reindex(out["opp"].astype(float)).reset_index(drop=True) if len(defence) else None
    out["opp_gc6"] = d["gc"].to_numpy() if d is not None else np.nan
    out["opp_xgc6"] = d["xgc"].to_numpy() if d is not None else np.nan
    out["opp_games6"] = d["games"].to_numpy() if d is not None else np.nan
    out["last5"] = out["player_id"].map(scores).fillna("")
    return out[out["p_app"] >= DETAIL_MIN_APP].round(3).reset_index(drop=True)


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
            if self.live_overrides:   # FPL's news gives the day he's back: his own steps instead
                ov = pd.Series([return_chance(self.live_overrides.get(p), k, as_of, f)
                                for p, f in zip(rows["player_id"], rows["fixture"])], index=rows.index, dtype=float)
                ch = ov.where(ov.notna(), ch)
            rows["chance_used"] = ch.values
            for c in ["p_start", "p_app", "p_60"]:
                rows[c] *= ch
        if CLUB_OUTFIELD_STARTERS is not None or CLUB_KEEPERS is not None:   # after FPL's flags: a player out is replaced
            rows = scale_club_starts(rows, CLUB_OUTFIELD_STARTERS, CLUB_KEEPERS)
        lam_i = lam.set_index("id")
        home = rows["was_home"].astype(bool).values
        rows["lam_for"] = np.where(home, rows["fixture"].map(lam_i["lam_h"]), rows["fixture"].map(lam_i["lam_a"]))
        rows["lam_against"] = np.where(home, rows["fixture"].map(lam_i["lam_a"]), rows["fixture"].map(lam_i["lam_h"]))
        if SAVES_MODEL == "sot":
            sm = fixture_lambdas(fit_sot_model(d, before, self.sot_prior), fx).set_index("id")
            rows["sot_against"] = np.where(home, rows["fixture"].map(sm["lam_a"]), rows["fixture"].map(sm["lam_h"]))
        rows = fill_new_players(rows.join(rates.drop(columns="pos"), on="player_id"), rates)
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
                    "was_home": g.team_h == e["team"], "team": e["team"], "kickoff": g.kickoff,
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
        out = pd.DataFrame(rows)
        if out.empty or d.other_fx is None:
            return out
        return congestion_features(out, d, _club_rotation(d.pm, _club_schedule(d)))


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
               "MID": {"old": 0.4, "v2": 0.6}, "FWD": {"v2": 0.9, "ppg90": 0.1}}   # FWD: item 6
ODDS_WEIGHT = 0.75
# Weeks ahead run high (injuries and rotation that can't be foreseen): one scale per week ahead for
# weeks 2-8, chosen on 2025/26 so predicted / actual is 1.00 for active players, checked on 2026/27
# (analysis/exp_horizon_scale.py, docs/MODEL_CHECK.md "Wrap-up"). Week 1 is GW+1 itself.
HORIZON_SCALE = {2: 0.972, 3: 0.967, 4: 0.931, 5: 0.938, 6: 0.936, 7: 0.912, 8: 0.903}
N_WEEKS = 8
DETAIL_WEEKS = tm.HORIZON_GWS   # the fixture details cover the plan's 6 GWs (= planner.HORIZON: a test keeps them equal)

# Each source is put on the actual-points scale before mixing, per position:
# points = a + b * prediction for players with minutes in their last 3 GWs (zero stays zero),
# fitted on 2025/26 and checked on 2026/27 (analysis/rescale.py, docs/MODEL_CHECK.md "Scale").
# Without it the old model runs ~15% low for midfielders, so GW+1 sat below weeks 2-8.
# v2's row was refitted after the Phase 2 minutes change (analysis/out/cand_minutes_lean_v2_affine.json).
# v2's a + b x refitted on 2025/26 for finish phase 3's model (club start chances, keepers, save rate; was GKP (-0.380,
# 1.161), DEF (0.125, 0.928), MID (0.112, 0.917), FWD (0.137, 0.943)): analysis/exp_finish3_model.py, apply(rescale=True)
TO_ACTUAL = {
    "GKP": {"old": (1.214, 0.678), "v2": (-0.224, 1.079), "ppg90": (1.076, 0.563)},
    "DEF": {"old": (0.751, 0.830), "v2": (0.108, 0.929), "ppg90": (0.946, 0.552)},
    "MID": {"old": (0.805, 0.839), "v2": (0.079, 0.927), "ppg90": (0.908, 0.585)},
    # FWD v2: extra slope 0.10 above a prediction of 3.514 (the top fifth of active forwards), so the
    # forwards in each GW's top 50 score what they're predicted (Phase 2 item 6, chosen on 2025/26)
    "FWD": {"old": (1.005, 0.809), "v2": (0.110, 0.947, 3.514, 0.10), "ppg90": (1.049, 0.551)}
}


def prior_season_for(bootstrap: dict) -> str:
    """'2025-26' for a 2026/27 bootstrap (fpl_season: the workflow's cache key uses the same rule)."""
    import fpl_season
    return fpl_season.prior_season_of(bootstrap["events"])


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
    if pm.empty:   # season start: no matches yet; v2 runs on last season's priors
        pm = pd.DataFrame(columns=["player_id", "fixture", "round", "was_home", "kickoff_time", "minutes",
                                   "expected_goals", "expected_assists", "expected_goals_conceded",
                                   "total_points", "goals_scored", "assists"])
    pm["pos"] = pm["player_id"].map(players["pos"])
    pm = pm.dropna(subset=["pos", "fixture"])
    for c in ["expected_goals", "expected_assists", "expected_goals_conceded"]:
        v = pd.to_numeric(pm[c], errors="coerce").astype(float)
        pm[c] = v.mask(v.isna() & (pm["minutes"] == 0), 0.0)     # a missing one stays missing, unless he didn't play
    for c in ["starts", "defensive_contribution", "saves", "bonus", "yellow_cards", "red_cards"]:
        pm[c] = pd.to_numeric(pm[c], errors="coerce").fillna(0) if c in pm.columns else 0
    pm["kickoff"] = pd.to_datetime(pm["kickoff_time"], utc=True)
    pm["team"] = match_clubs(pm, fx)
    pm = pm.dropna(subset=["team"]).copy()
    pm["team"] = pm["team"].astype(int)
    # the same fixtures on both sides (_played): a match FPL marks finished_provisional is in the player rows
    # before it is "finished", and a match still in play is in neither
    played = _played(fx, pm)
    pm = pm[pm["fixture"].astype(int).isin(played)].copy()
    xg = _team_xg(pm)
    tm = []
    for _, f in fx[fx["id"].isin(played)].iterrows():
        for home in (True, False):
            t, o = (f.team_h, f.team_a) if home else (f.team_a, f.team_h)
            tm.append({"fixture": f.id, "event": f.event, "kickoff": f.kickoff, "team": t, "opp": o, "home": home,
                       "goals": f.team_h_score if home else f.team_a_score,
                       "conceded": f.team_a_score if home else f.team_h_score,
                       "xg": float(xg.get((f.id, t), np.nan))})
    tm = pd.DataFrame(tm, columns=["fixture", "event", "kickoff", "team", "opp", "home", "goals", "conceded", "xg"])
    tm["xg_opp"] = tm.set_index(["fixture", "opp"]).index.map(tm.set_index(["fixture", "team"])["xg"]).values
    tm = _add_sot(tm, pm)
    ls_tm, ls_player = _load_last_season(players, prior_dir)
    season = f"{int(prior_season_for(bootstrap)[:4]) + 1}-{str(int(prior_season_for(bootstrap)[:4]) + 2)[2:]}"
    return Data(bootstrap, fx, pm, tm, ls_tm, ls_player, team_names, deadlines, players, season=season)


FOOTBALL_DATA_URL = "https://www.football-data.co.uk/fixtures.csv"
ODDS_API_URL = "https://api.the-odds-api.com/v4/sports/soccer_epl/odds"
# The Odds API's free plan: 500 credits a month, reset on the 1st; a call costs markets x regions credits.
# One market (match result) and one region: 1 credit a call; at most one call every 6 hours and only when
# football-data has no odds for the next GW, so at most 4 a day (124 in a 31-day month).
ODDS_API_MARKETS = "h2h"
ODDS_API_REGIONS = "uk"
ODDS_API_MIN_HOURS = 6.0
_GOALS = np.arange(11)            # 0-10 goals each side: the score grid for the market's expected goals
# Safety checks on every priced fixture before it's used (check_odds_rows); one that fails gets no odds and is
# listed in pipeline_meta.json (model_v2.odds_checks).
OVERROUND_RANGE = (0.98, 1.25)  # a bookmaker's implied chances add up to about 100-125% (its margin): else bad prices
GOALS_RANGE = (0.2, 4.0)        # one side's implied goals in a Premier League match: outside it, the row is wrong
KICKOFF_TOLERANCE_H = 48        # the odds' kickoff vs FPL's: a time zone or a small move, never the other leg


def _club_ids(team_names: dict) -> dict:
    """{a name the odds sources use: FPL team id}: FPL's names and news.CLUB_ALIASES."""
    import news
    out = {v: k for k, v in team_names.items()}
    for fpl_name, aliases in news.CLUB_ALIASES.items():
        if fpl_name in out:
            out.update({a: out[fpl_name] for a in aliases})
    return out


def market_lambdas(p_home: float, p_away: float, p_over: float | None = None) -> tuple[float, float]:
    """Expected goals (home, away) whose Poisson scores give the market's home and away win chances (and its
    over-2.5 chance when known). From the match result alone the draw chance sets the total: on 2025/26's
    380 matches that scored the actual results as well as the fit with over/under (log-likelihood per match
    -2.877 vs -2.878; analysis in docs/PLAN.md, item 5)."""
    g = _GOALS

    def loss(x):
        grid = np.outer(poisson.pmf(g, np.exp(x[0])), poisson.pmf(g, np.exp(x[1])))
        out = (np.tril(grid, -1).sum() - p_home) ** 2 + (np.triu(grid, 1).sum() - p_away) ** 2
        if p_over is not None:
            out += (grid[(g[:, None] + g[None, :]) >= 3].sum() - p_over) ** 2
        return out
    r = minimize(loss, np.log([1.4, 1.1]), method="Nelder-Mead")
    return float(np.exp(r.x[0])), float(np.exp(r.x[1]))


def no_margin(prices) -> np.ndarray | None:
    """Chances from decimal prices (home, draw, away; or over, under) with the bookmaker's margin taken out;
    None when a price is missing or 1.0 or less (not a real price), or the margin is outside OVERROUND_RANGE."""
    try:
        p = np.array([float(x) for x in prices])
    except (TypeError, ValueError):
        return None
    if p.size == 0 or not np.all(np.isfinite(p)) or np.any(p <= 1.0):
        return None
    inv = 1 / p
    return inv / inv.sum() if OVERROUND_RANGE[0] <= inv.sum() <= OVERROUND_RANGE[1] else None


def _row(home, away, ids: dict, kickoff, res, over, source: str, **extra) -> dict:
    """One priced fixture: the names as the source writes them, FPL's team ids (None if unknown), the kickoff,
    the match-result chances (None when the prices failed no_margin) and the over-2.5 chance (or None)."""
    h, a = ids.get(home), ids.get(away)
    return {"home": home, "away": away, "team_h": int(h) if h else None, "team_a": int(a) if a else None,
            "kickoff": kickoff, "p_home": float(res[0]) if res is not None else None,
            "p_draw": float(res[1]) if res is not None else None, "p_away": float(res[2]) if res is not None else None,
            "p_over": float(over[0]) if over is not None else None, "source": source, **extra}


def _uk_kickoff(date, time) -> str | None:
    """football-data's date and UK time ('26/12/2026', '12:30') as a UTC ISO time, or None."""
    t = pd.to_datetime(f"{date} {time if isinstance(time, str) else '15:00'}", dayfirst=True, errors="coerce")
    if pd.isna(t):
        return None
    t = t.tz_localize("Europe/London", ambiguous="NaT", nonexistent="NaT")
    return None if pd.isna(t) else t.tz_convert("UTC").isoformat()


def football_data_rows(csv_text: str, ids: dict) -> list[dict]:
    """Premier League rows (E0) of football-data's fixtures.csv: its averages over all its bookmakers (AvgH/D/A,
    Avg>2.5/<2.5) with the margin taken out (no_margin), as _row's."""
    d = pd.read_csv(io.StringIO(csv_text))
    return [_row(x.HomeTeam, x.AwayTeam, ids, _uk_kickoff(x.get("Date"), x.get("Time")),
                 no_margin([x.get("AvgH"), x.get("AvgD"), x.get("AvgA")]),
                 no_margin([x.get("Avg>2.5"), x.get("Avg<2.5")]), "football-data")
            for _, x in d[d["Div"] == "E0"].iterrows()]


def odds_api_rows(events: list, ids: dict) -> list[dict]:
    """The Odds API's match-result (h2h) prices: each bookmaker's chances with its margin taken out (no_margin;
    a bookmaker whose prices fail is skipped), then averaged over the bookmakers, as _row's (bookmakers: how
    many were averaged)."""
    rows = []
    for ev in events or []:
        home, away = ev.get("home_team"), ev.get("away_team")
        each = []
        for bk in ev.get("bookmakers", []) or []:
            for mk in bk.get("markets", []) or []:
                o = {oc["name"]: oc["price"] for oc in mk.get("outcomes", []) or []}
                if mk.get("key") == "h2h" and {home, away, "Draw"} <= set(o):
                    c = no_margin([o[home], o["Draw"], o[away]])
                    if c is not None:
                        each.append(c)
        res = np.mean(each, axis=0) if each else None
        rows.append(_row(home, away, ids, ev.get("commence_time"), res, None, "the-odds-api", bookmakers=len(each)))
    return rows


def check_odds_rows(rows: list[dict], fixtures_df: pd.DataFrame, team_names: dict) -> tuple[list[dict], list[dict]]:
    """The safety checks before a priced fixture is used: both clubs known and not the same; an upcoming FPL
    fixture with home and away the same way round, kicking off within KICKOFF_TOLERANCE_H of FPL's time (a
    swapped row would match the other leg, months away); prices that passed no_margin; implied goals
    (market_lambdas) inside GOALS_RANGE. Returns (the rows that pass, with lam_h_mkt and lam_a_mkt;
    [{fixture, source, why}] for the ones that fail). A row for a fixture that isn't upcoming (played) is
    left out without a note."""
    kick = {(int(f.team_h), int(f.team_a)): getattr(f, "kickoff_time", None) for f in fixtures_df.itertuples()}
    kept, failed = [], []
    for r in rows:
        h, a = r.get("team_h"), r.get("team_a")
        label = f"{r.get('home') or team_names.get(h, h)} v {r.get('away') or team_names.get(a, a)}"
        why = None
        if h is None or a is None:
            why = "club name not known: " + ", ".join(n for n, t in ((r.get("home"), h), (r.get("away"), a)) if t is None)
        elif h == a:
            why = "the same club both sides"
        elif (h, a) not in kick:
            continue
        else:
            theirs = pd.to_datetime(r.get("kickoff"), utc=True, errors="coerce")
            fpl = pd.to_datetime(kick[(h, a)], utc=True, errors="coerce")
            if pd.notna(theirs) and pd.notna(fpl) and abs(theirs - fpl) > pd.Timedelta(hours=KICKOFF_TOLERANCE_H):
                why = f"kicks off {theirs:%d %b %H:%M}, FPL has {fpl:%d %b %H:%M} UTC"
            elif r.get("p_home") is None:
                why = "no prices with a sensible bookmaker's margin"
            else:
                lh, la = market_lambdas(r["p_home"], r["p_away"], r.get("p_over"))
                if not all(GOALS_RANGE[0] <= x <= GOALS_RANGE[1] for x in (lh, la)):
                    why = f"implied goals {lh:.2f} v {la:.2f}, outside {GOALS_RANGE[0]}-{GOALS_RANGE[1]}"
                else:
                    kept.append({**r, "lam_h_mkt": lh, "lam_a_mkt": la})
        if why:
            failed.append({"fixture": label, "source": r.get("source"), "why": why})
    return kept, failed


def covers_gw(rows: list[dict], fixtures_df: pd.DataFrame, gw: int) -> bool:
    """Some row prices a fixture of the given GW."""
    fx = fixtures_df[fixtures_df["event"] == gw]
    pairs = {(int(h), int(a)) for h, a in zip(fx["team_h"], fx["team_a"])}
    return any((r["team_h"], r["team_a"]) in pairs for r in rows)


def odds_api_due(last_call: str | None, now: pd.Timestamp) -> bool:
    """The Odds API may be called: never called, or the last call was ODDS_API_MIN_HOURS or more ago."""
    try:
        last = pd.Timestamp(last_call)
    except (TypeError, ValueError):
        return True
    if pd.isna(last):
        return True
    last = last.tz_localize("UTC") if last.tzinfo is None else last
    return (now - last) >= pd.Timedelta(hours=ODDS_API_MIN_HOURS)


def _football_data_text() -> str:
    """football-data.co.uk's upcoming fixtures with odds, as text."""
    import requests
    r = requests.get(FOOTBALL_DATA_URL, timeout=30)
    r.raise_for_status()
    return r.content.decode("utf-8-sig", errors="replace")


def _odds_api_call(key: str, ids: dict) -> tuple[list[dict], dict]:
    """One call (1 credit): the rows and the credits from the response headers."""
    import requests
    r = requests.get(ODDS_API_URL, params={"apiKey": key, "regions": ODDS_API_REGIONS, "markets": ODDS_API_MARKETS,
                                           "oddsFormat": "decimal"}, timeout=30)
    r.raise_for_status()
    credits = {k: int(r.headers[h]) for k, h in (("credits_left", "x-requests-remaining"),
                                                   ("credits_used", "x-requests-used"),
                                                   ("credits_last", "x-requests-last"))
               if str(r.headers.get(h, "")).strip().isdigit()}
    return odds_api_rows(r.json(), ids), credits


def upcoming_market_lambdas(fixtures_df: pd.DataFrame, team_names: dict, next_gw: int,
                            odds_api_key: str | None = None, saved: dict | None = None, now=None,
                            fetch_football_data=None, call_odds_api=None):
    """(the market's expected goals per fixture id or None, its source, the odds record for data/odds.json).

    football-data.co.uk first (match result + over/under). Only when it has no odds for the next GW: The Odds
    API (match result, one region), at most once every ODDS_API_MIN_HOURS; between calls the last call's
    prices (saved: the previous data/odds.json) are used again for the fixtures not yet played."""
    import requests
    now = pd.Timestamp(now or pd.Timestamp.now(tz="UTC"))
    ids = _club_ids(team_names)
    saved_api = (saved or {}).get("odds_api") or {}
    api = {k: saved_api[k] for k in ("last_call", "credits_left", "credits_used", "credits_last", "rows")
           if k in saved_api}
    api.update({"called": False})
    rows: list[dict] = []
    try:
        rows = football_data_rows((fetch_football_data or _football_data_text)(), ids)
    except (requests.RequestException, ValueError, KeyError, AttributeError) as exc:
        print(f"Match odds from football-data.co.uk unavailable: {exc}")
    if covers_gw(rows, fixtures_df, next_gw):
        api["why"] = "football-data has the next GW's odds"
    elif not odds_api_key:
        api["why"] = "no ODDS_API_KEY"
    elif odds_api_due(api.get("last_call"), now):
        try:
            got, credits = (call_odds_api or _odds_api_call)(odds_api_key, ids)
            api.update({"called": True, "last_call": now.isoformat(), "rows": got, **credits,
                        "why": "football-data has no odds for the next GW"})
            print(f"The Odds API: {len(got)} fixtures, credits left {credits.get('credits_left')}")
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            api["why"] = f"call failed ({type(exc).__name__})"       # no URL in the log: it has the key
            print(f"Match odds from The Odds API unavailable: {type(exc).__name__}")
    else:
        api["why"] = f"last call under {ODDS_API_MIN_HOURS:.0f} h ago: its prices are used again"
    if not covers_gw(rows, fixtures_df, next_gw):
        have = {(r["team_h"], r["team_a"]) for r in rows}
        rows += [r for r in api.get("rows") or [] if (r["team_h"], r["team_a"]) not in have]
    rows, failed = check_odds_rows(rows, fixtures_df, team_names)
    record = {"fetched_at": now.isoformat(), "next_gw": int(next_gw), "odds_api": api, "fixtures": [],
              "checks": {"used": len(rows), "failed": failed}}
    if failed:
        print(f"Match odds left out after the checks: {failed}")
    if not rows:
        return None, "none", record
    mk = pd.DataFrame(rows)
    # Only fixtures that have not been played (fixtures_df: those fpl_season.counted_fixture_ids doesn't count),
    # so last week's odds never leak in.
    out = fixtures_df[["id", "event", "team_h", "team_a"]].merge(mk, on=["team_h", "team_a"], how="left")
    used = out.dropna(subset=["lam_h_mkt"])
    record["fixtures"] = [{"gw": int(f.event), "team_h": int(f.team_h), "team_a": int(f.team_a),
                           "p_home": round(f.p_home, 3), "p_draw": round(f.p_draw, 3), "p_away": round(f.p_away, 3),
                           "source": f.source} for f in used.itertuples()
                          if pd.notna(f.event) and int(f.event) == int(next_gw)]
    sources = sorted(set(used["source"])) or sorted(set(mk["source"]))
    return out.set_index("id")[["lam_h_mkt", "lam_a_mkt"]], " + ".join(sources), record


def ppg90_live(history_df: pd.DataFrame, bootstrap: dict) -> pd.Series:
    """Season points per 90 x recent minutes share x chance of playing, per player id (empty before
    anyone has played: the mix then has no per-90 part)."""
    if history_df is None or history_df.empty or "player_id" not in history_df.columns:
        return pd.Series(dtype=float, name="ppg90")
    h = history_df.sort_values(["player_id", "round"])
    g = h.groupby("player_id")
    pts, mins = g["total_points"].sum(), g["minutes"].sum()
    recent = g["minutes"].apply(lambda s: s.tail(3).mean())
    base = (pts / mins.replace(0, np.nan) * 90).fillna(0) * (recent.clip(0, 90) / 90)
    chance = pd.Series({e["id"]: (e["chance_of_playing_next_round"] if e["chance_of_playing_next_round"] is not None else 100)
                        for e in bootstrap["elements"]})
    return (base * chance.reindex(base.index).fillna(100) / 100).rename("ppg90")


def parse_return_date(news: str, now: pd.Timestamp):
    """'Thigh injury - Expected back 27 Dec' / 'Suspended until 27 Dec' -> UTC date (or None)."""
    day = news_date(news)
    if day is None:
        return None
    try:
        d = pd.Timestamp(f"{day} {now.year}", tz="UTC")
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


def past_clubs(data: Data) -> dict[int, list[int]]:
    """The clubs each player was at before today's, latest first: this season's matches, then last season's. A loan
    player's parent club is one of them. {player_id: [team ids]}"""
    ids = {name: t for t, name in data.team_names.items()}
    this = data.pm.sort_values("kickoff").groupby("player_id")["team"].agg(lambda s: tuple(dict.fromkeys(s)))
    last = data.ls_player["ls_clubs"]
    out = {}
    for e in data.boot["elements"]:
        clubs = [ids.get(n) for n in last.get(e["id"], ())] + list(this.get(e["id"], ()))
        out[e["id"]] = [c for c in dict.fromkeys(reversed(clubs)) if c is not None and c != e["team"]]
    return out


def parent_matches(team: int, clubs: list[int], date: pd.Timestamp, fixtures_df: pd.DataFrame) -> list[int]:
    """The fixtures a loan player can't play: his team's against his parent club. FPL's news doesn't name that club,
    and its date is sometimes the day of that match, sometimes of the next one: so the parent is the club he was at
    before (clubs, latest first) that his team meets in one of those two. [] when none is."""
    f = fixtures_df[(fixtures_df["team_h"] == team) | (fixtures_df["team_a"] == team)].dropna(subset=["event"])
    f = f.assign(_ko=pd.to_datetime(f["kickoff_time"], utc=True, errors="coerce")).sort_values("_ko")
    opp = f["team_a"].where(f["team_h"] == team, f["team_h"])
    on_or_after = int((f["_ko"] < date.normalize()).sum())
    near = set(opp.iloc[max(0, on_or_after - 1): on_or_after + 1])
    parent = next((c for c in clubs if c in near), None)
    return [] if parent is None else f.loc[opp == parent, "id"].astype(int).tolist()


def news_returns(bootstrap: dict, next_gw: int, now=None, fixtures_df: pd.DataFrame | None = None,
                 clubs: dict[int, list[int]] | None = None) -> dict:
    """Flagged players whose FPL news gives the day they're back, the next GW's included (its deadline passing changes
    nothing about the date: audit F05). {player_id: {"return_gw", "suspended", "news", "name"}}. A loan player barred
    from facing his parent club misses only that match: "misses" has its fixtures when his past clubs (past_clubs)
    give the club away; else the date is the day he's back, as after a ban (audit F14)."""
    now = pd.Timestamp(now or pd.Timestamp.now(tz="UTC"))
    events = sorted(bootstrap["events"], key=lambda e: e["id"])
    out = {}
    for e in bootstrap["elements"]:
        if e.get("status") not in ("i", "s", "d", "n"):
            continue
        news = e.get("news") or ""
        d = parse_return_date(news, now)
        if d is None:
            continue
        loan = "ineligible" in news.lower()
        misses = (parent_matches(e.get("team"), clubs.get(e["id"], []), d, fixtures_df)
                  if loan and clubs and fixtures_df is not None else [])
        if misses:       # back the first GW his team plays another match
            others = fixtures_df[~fixtures_df["id"].isin(misses)]
            gw = max(int(next_gw), return_gw_for_team(e.get("team"), now, others, events) or 0)
        else:
            gw = return_gw_for_team(e.get("team"), d, fixtures_df, events)
        if gw is None or gw < next_gw:
            continue
        out[e["id"]] = {"return_gw": int(gw), "suspended": e.get("status") == "s" or loan, "news": news,
                        "name": e.get("web_name", str(e["id"])), **({"misses": misses} if misses else {})}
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


def return_chance(info: dict | None, k: int, next_gw: int, fixture: int) -> float:
    """A player's chance of playing a fixture of GW k from FPL's news (news_returns), or NaN where FPL's own chance
    stands: no date, or due back in time for the next GW (FPL's chance is about that GW; the steps go on after it)."""
    if info is None:
        return np.nan
    if "misses" in info:
        return 0.0 if fixture in info["misses"] else 1.0
    return np.nan if k == next_gw == info["return_gw"] else return_ramp(info, k)


def project_live(bootstrap: dict, fixtures_df: pd.DataFrame, history_df: pd.DataFrame, next_gw: int,
                 prior_dir: Path, odds_api_key: str | None = None, n_weeks: int = N_WEEKS,
                 odds_saved: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """v2 projections per player for next_gw .. next_gw + n_weeks - 1 (as of the next deadline).

    Returns (per-player frame with v2_gw{g}, v2_lo, v2_hi for the next GW; info dict, whose "odds_record" is
    data/odds.json's contents). odds_saved: the previous data/odds.json (The Odds API's 6-hour rule)."""
    data = load_live_data(bootstrap, fixtures_df, history_df, prior_dir)
    upcoming = fixtures_df[~fixtures_df["id"].isin(counted_fixture_ids(fixtures_df))]   # not played yet (or in play)
    odds, source, odds_record = upcoming_market_lambdas(upcoming, data.team_names,
                                                        next_gw, odds_api_key, odds_saved)
    data.odds = odds
    m = ModelV2(data)
    # Live-only: FPL news return dates ("Expected back 27 Dec") replace the generic recovery ramp.
    m.live_overrides = news_returns(bootstrap, next_gw, fixtures_df=fixtures_df, clubs=past_clubs(data))
    last_gw = max(e["id"] for e in bootstrap["events"])
    weeks = [g for g in range(next_gw, next_gw + n_weeks) if g <= last_gw]
    mm = fit_minutes_models(m.feat, next_gw)
    out = pd.DataFrame(index=data.players.index)
    with_odds = 0
    defence, scores, details = team_recent_defence(data.tm), last_scores(data.pm), []
    for gw in weeks:
        r, lam = m.predict_gw(gw, live=True, minutes_models=mm, as_of_gw=next_gw,
                              odds_weight=ODDS_WEIGHT if odds is not None else 0.0)
        if gw < next_gw + DETAIL_WEEKS:
            details.append(fixture_details(r, lam, gw, defence, scores))
        if odds is not None:
            with_odds += int(odds.reindex(lam["id"])["lam_h_mkt"].notna().sum())
        per = r.groupby("player_id").agg(x=("xpts", "sum"), lo=("lo", "sum"), hi=("hi", "sum"),
                                         ch=("chance_used", "max"), st=("p_start", "max"))
        out[f"v2_gw{gw}"] = per["x"].reindex(out.index).fillna(0.0)   # blank GW -> 0
        out[f"ch_gw{gw}"] = per["ch"].reindex(out.index)
        out[f"start_gw{gw}"] = per["st"].reindex(out.index)            # chance of starting (max over a double)
        if gw == next_gw:
            out["v2_lo"] = per["lo"].reindex(out.index).fillna(0.0)
            out["v2_hi"] = per["hi"].reindex(out.index).fillna(0.0)
    api = odds_record["odds_api"]
    info = {"weeks": weeks, "odds_source": source, "fixtures_with_odds": with_odds,
            "odds_api": {k: api[k] for k in ("called", "why", "credits_left", "credits_last", "last_call") if k in api},
            "odds_checks": odds_record.get("checks", {}),       # the fixtures left out by the safety checks, and why
            "odds_record": odds_record,
            "fixture_details": pd.concat(details, ignore_index=True) if details else pd.DataFrame(),   # not for the meta
            "news_returns": [{"player": v["name"], "news": v["news"], "return_gw": v["return_gw"]}
                             for v in m.live_overrides.values()]}
    return out, info


def to_actual(x, pos: str, src: str, active, chance):
    """Rescale one source's predictions to actual points for one position.

    Active players: chance * max(0, a + b * x / chance) - the chance of playing is taken out
    before the rescale and put back after, so a 0% player stays at 0. Zero predictions (blank GW,
    player left) stay 0; players with no recent minutes keep their raw value."""
    x = np.asarray(x, dtype=float)
    a, b, *kink = TO_ACTUAL[pos][src]           # optional (k, d): extra slope d above prediction k
    c = np.asarray(chance, dtype=float)
    x0 = np.divide(x, c, out=np.zeros_like(x), where=c > 0)
    lin = a + b * x0 + (kink[1] * np.maximum(0.0, x0 - kink[0]) if kink else 0.0)
    y = np.where(np.asarray(active, dtype=bool), c * np.maximum(0.0, lin), x)
    return np.where(x <= 0, 0.0, y)


def apply_next_gw_mix(pred_df: pd.DataFrame, proj: pd.DataFrame, ppg90: pd.Series, next_gw: int) -> pd.DataFrame:
    """Final next-GW expected_pts per position (NEXT_GW_MIX) plus proj_gw{g} columns for every week.

    Keeps every existing column. expected_pts is replaced for players that have a v2 projection (the
    old model's value is kept in xpts_old); pts_low / pts_high are v2's q10 / q90."""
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
    # The chance v2 used next GW: FPL's, except a loan player's FPL still flags for the match he couldn't play
    # (return_chance). FPL's 0% zeroes his older-model and per-90 parts, so his number is then v2's alone.
    used_next = pid.map(proj[f"ch_gw{next_gw}"]).values if f"ch_gw{next_gw}" in proj else np.full(len(df), np.nan)
    freed = np.nan_to_num(used_next) > chance + 1e-9
    # Per-90 is a per-match rate: times the player's fixtures next GW (0 in a blank, 2 in a double).
    n_fix = (pd.to_numeric(df["n_fixtures"], errors="coerce").fillna(1.0) if "n_fixtures" in df.columns
             else pd.Series(1.0, index=df.index))
    parts = {"old": df["xpts_old"].fillna(0.0), "v2": v2_next.fillna(0.0), "ppg90": df["ppg90"] * n_fix}
    final = pd.Series(0.0, index=df.index)
    v2_only = pd.Series(0.0, index=df.index)
    for pos, mix in NEXT_GW_MIX.items():
        mask = (pos_short == pos).values
        for src, w in mix.items():
            final[mask] += w * to_actual(parts[src].values[mask], pos, src, active[mask], chance[mask])
        v2_only[mask] = to_actual(parts["v2"].values[mask], pos, "v2", active[mask],
                                  np.where(freed, used_next, chance)[mask])
    # No match history yet (pre-season, a January signing): the old model and per-90 know nothing
    # about him, so his number is v2's alone (its position priors).
    no_hist = ~df["has_history"].astype(bool) if "has_history" in df.columns else pd.Series(False, index=df.index)
    final[no_hist | freed] = v2_only[no_hist | freed]
    df.loc[have, "expected_pts"] = final[have].round(2)
    df.loc[have, "pts_low"] = pid[have].map(proj["v2_lo"]).round(2)
    df.loc[have, "pts_high"] = np.maximum(pid[have].map(proj["v2_hi"]), df.loc[have, "expected_pts"]).round(2)
    df["xpts_source"] = np.where(have, pos_short.map(lambda p: "+".join(f"{w:g}*{s}" for s, w in NEXT_GW_MIX.get(p, {}).items())), "old")
    df.loc[have & no_hist, "xpts_source"] = "1*v2 (no history)"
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
        df[f"proj_gw{gw}"] = np.round(scaled * HORIZON_SCALE.get(gw - next_gw + 1, 1.0), 2)
    df["proj_total"] = df[[f"proj_gw{gw}" for gw in weeks]].sum(axis=1).round(2)
    # chance of starting each week from the minutes model (empty for a blank), shown in the app
    for gw in weeks:
        if f"start_gw{gw}" in proj:
            df[f"start_gw{gw}"] = pid.map(proj[f"start_gw{gw}"]).round(3)
    return df
