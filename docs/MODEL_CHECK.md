# Model check: how good are the predictions this season? (Step 3)

Written 2026-12-17. Script: `analysis/walk_forward.py`. Outputs: `analysis/out/wf_*.csv`.
Data: all 683 players' GW1–15 match histories from the FPL API (9,950 player-match rows).

## Verdict in plain language

1. **The production app has an off-by-one bug that costs it a lot.**
   - When it predicts the next gameweek, it reads each player's *previous* row of features. Those features stop one gameweek short, so GW16's projection ignores GW15 entirely.
   - With the latest gameweek included (the "fixed" column below), the same model gets better on every measure:

     | Measure | Production | Fixed |
     |---|---|---|
     | Rank correlation within position (active players) | 0.31 | 0.38 |
     | Captain base points | 3.5 | 5.2 |
     | Recommended transfer gain, next GW | +1.6 | +3.0 |
     | Recommended transfer gain, next 3 GWs | +8.3 | +9.3 |
     | Transfers that gained in the next GW | 55% | 82% |

2. **Even fixed, the XGBoost model doesn't beat the simplest baseline at ranking players overall.**
   - The baseline is season points per 90, scaled by recent minutes.
   - Overall rank correlation: 0.38 (model) vs 0.40 (baseline).
   - The model is better for midfielders (0.50 vs 0.44) and forwards (0.50 vs 0.47), level for defenders (0.37 vs 0.37), and much worse for goalkeepers (0.16 vs 0.33).
3. **Single-gameweek FPL points are mostly noise.**
   - No method found more than about 15% of a gameweek's actual top 20, and last-5 average did best at 15%.
   - Over 12 gameweeks, the differences between predictors are small next to week-to-week variance. Treat the rankings above as indications, not proof.
4. **Captaincy from the model was poor.**
   - Over GW4–15, the model's captain from your squad scored 3.5 base points on average (fixed: 5.2).
   - Your own captains scored 6.7, and the best possible pick averaged 10.9.
   - Caveat: the app ranks captains by `captain_ev`, which is 2 × xPts plus a variance bonus, not raw xPts. On 12 weeks this is a small sample.
5. **Is XGBoost worth its complexity right now?** Not as deployed. These are the changes that help most, in order:
   1. Fix the off-by-one (one line in `build_current_features`).
   2. Use the points-per-90 baseline for goalkeepers.
   3. Re-check whether xG/xA and defensive-contribution features lift MID/DEF ranking. Tier 2 tried this tonight; results are below.

## Method (no look-ahead)

For each target gameweek k from GW4 to GW15:

- **Training:** models are trained only on rows from GWs before k. This uses production's own code: `prepare_features_for_position` (10-GW window, temporal holdout, 3-fold time-series CV), the same XGBoost settings for the median, q10 and q90 models, and the same 60/40 blend with recent form when a position's CV R² < 0.
- **Features for GW k:** built only from data available before GW k's deadline.
  - Form features are already shifted, so a row never includes its own match.
  - **Opponent strength** is recomputed from GWs before k. Production computes it over the whole season, including future weeks, which is a look-ahead leak in its own metrics.
  - **Price** is the player's price at that GW. Production stamps today's price on every past row: another leak.
  - **Fixture difficulty:** production's training data has no difficulty column, so it is all zero in training and the model never uses it. Fixture context reaches the model only through home/away, opponent strength and a hashed opponent ID.
  - **Chance of playing** is unknown for past weeks, so it is set to 100 for every predictor. Production uses the live flag, which helps it a little in real use.
- **Predictors compared:**

  | Name | Definition |
  |---|---|
  | `prod_xpts` | Production as-is: form features from the player's latest row before k, fixture context of GW k, `expected_pts` = prediction × play probability from recent minutes |
  | `fixed_xpts` | Same models; features from GW k's own pre-match row (form up to GW k−1) |
  | `last5` | Mean points over the player's last 5 GWs |
  | `ppg90` | Season points per 90 × (average minutes over the last 3 GWs / 90) |
  | `fplform` | FPL's "form": points per match over the 30 days before the deadline |

- **Populations:**
  - "All" is every player with a fixture in GW k.
  - "Active" is players who played in at least one of their previous three GWs. This is the decision-relevant pool, so read the active numbers.

## Results

**Rank correlation (Spearman) within position, averaged over GW4–15. Active players. Higher is better.**

| Position | prod | fixed | last5 | ppg90 | fplform |
|---|---|---|---|---|---|
| GK | 0.155 | 0.158 | 0.316 | **0.329** | 0.235 |
| DEF | 0.284 | 0.369 | 0.367 | **0.371** | 0.350 |
| MID | 0.410 | **0.503** | 0.417 | 0.441 | 0.433 |
| FWD | 0.396 | **0.498** | 0.443 | 0.472 | 0.431 |
| All positions | 0.311 | 0.382 | 0.386 | **0.403** | 0.362 |

**MAE (points), active players. Lower is better.**

| Position | prod | fixed | last5 | ppg90 | fplform |
|---|---|---|---|---|---|
| GK | 2.33 | **2.30** | 2.37 | 2.35 | 2.44 |
| DEF | 2.10 | **2.02** | 2.16 | 2.18 | 2.22 |
| MID | 1.68 | **1.60** | 1.87 | 1.89 | 1.92 |
| FWD | 2.04 | **1.96** | 2.15 | 2.16 | 2.20 |
| All positions | 2.04 | **1.97** | 2.14 | 2.14 | 2.20 |

Be careful with MAE. FPL points are skewed: most weeks are 1–2 points with occasional hauls. A predictor that shrinks towards low values, as `expected_pts` does by multiplying in a play probability, wins on MAE without ranking players any better. The model's MAE lead is real but says little about decisions. Rank correlation is the fairer measure for "who should I pick".

**Top-20 hit rate.** This is the share of each GW's actual top 20 scorers that were in the predicted top 20.

| prod | fixed | last5 | ppg90 | fplform |
|---|---|---|---|---|
| 12.1% | 10.8% | **15.4%** | 11.7% | 12.9% |

The average actual points of the predicted top 20 were 3.8–4.2 for every predictor. All of them are poor at picking the week's haulers.

**q10–q90 interval coverage** (target 80%):

| Position | prod, active | fixed, active | prod, all |
|---|---|---|---|
| GK | 63.7% | 64.8% | 88.7% |
| DEF | 78.6% | 80.4% | 85.9% |
| MID | 71.9% | 75.7% | 78.9% |
| FWD | 71.7% | 72.7% | 82.8% |

For active players the intervals are a little too narrow, and much too narrow for goalkeepers: actual points fall outside the range 36% of the time. The `pts_low`/`pts_high` range shown in the app understates the risk for regular starters.

**Captain from team 5558831's squad, GW4–15** (average base points of the captain, before doubling):

| Best possible | Your actual captain | prod | fixed | last5 | ppg90 | fplform |
|---|---|---|---|---|---|---|
| 10.9 | **6.7** | 3.5 | 5.2 | 3.3 | 3.8 | 4.6 |

**Recommended single transfer for team 5558831, GW4–15.** The method mirrors the app's ranking:
- **Move chosen:** the best next-GW gain on each predictor, same position, within the bank at the time, max 3 per club.
- **Skipped:** the Wildcard week.
- **Squad:** before each GW's transfers.
- **Gain:** actual points of the player in minus the player out.

| Predictor | GWs | Predicted gain | Actual gain, next GW | Actual gain, next 3 GWs | Share with positive next-GW gain |
|---|---|---|---|---|---|
| prod | 11 | 4.2 | 1.6 | 8.3 | 55% |
| fixed | 11 | 4.8 | **3.0** | **9.3** | **82%** |
| last5 | 11 | 6.3 | 2.9 | 6.3 | 73% |
| ppg90 | 11 | 5.6 | 2.6 | 8.2 | 73% |
| fplform | 11 | 7.7 | 1.6 | 2.1 | 55% |

Every predictor over-promises: predicted gains run 1.5–5 times the realised one-week gain. The app's "USE NOW at ≥ 2.0 xPts" threshold is therefore crossed easily.

Limits of the transfer test:
- Selling prices are taken as current prices, which flatters the budget slightly.
- It is one team over 11 decisions.

## What this means for the app

- **Fix first:** the off-by-one in `build_current_features`. Take the latest row's features *including* that row's own match: either recompute the rolling windows over all rows, or build a "next GW" row the way the training rows are built. This is the cheapest and biggest improvement found.
- **Goalkeepers:** the model is worse than every baseline at ranking them. Use `ppg90` (or a clean-sheet model) instead.
- **Leaks to remove from the training data:** the season-wide opponent strength and today's price on past rows. They make the model's own reported CV metrics optimistic.
- **Fixture difficulty** never reaches the model because the training data has no difficulty column. Add a pre-deadline difficulty feature to both training and inference.
- **Intervals:** widen them for active players (or calibrate on recent weeks), especially for goalkeepers.

## Tier 2 model experiments

Overnight, only the off-by-one fix was done (`82393bc`, merged). Its results are the "fixed" column above.

---

# Model v2: points per fixture, the way FPL scores them (branch `model-v2`)

Written 2026-12-17. Code: `analysis/model_v2.py`; walk-forward: `analysis/walk_forward_v2.py`; outputs: `analysis/out/wf_v2_*.csv`. **Not wired into the app.** Items 1–4 and the first walk-forward only; the boosts (odds, XGBoost correction, live extras) are not started.

## Verdict in plain language

- **v2 is the best model overall, but only narrowly, and the margins are within noise.**
  - Ranking within position (active players): 0.410, against the fixed model's 0.382 and points-per-90's 0.404.
  - Captain from your squad: 5.8 base points per GW, against 5.2 (fixed) and 6.7 (your own picks).
  - Recommended transfer, actual gain the next GW: +4.6 (gained 91% of the time), against +3.0 (82%).
  - Points of its predicted top 20: 4.3 per player, the best of any predictor.
- **None of these wins is statistically clear on 12 gameweeks.** For example, the ranking gain over the fixed model is +0.028 with a 95% interval of −0.014 to +0.076, and v2 is better in only 25 of 48 GW-position cells.
- **Where it helps:** goalkeepers, compared with the old model (0.27 vs 0.16), though still below points per 90 (0.33). Defenders improve slightly. The q10–q90 ranges are much better for regular starters: 85–88% coverage against fixed's 65–80%, now slightly too wide rather than too narrow.
- **Where it doesn't:** midfield ranking is a touch below the fixed model (0.49 vs 0.50), and MAE is slightly worse (1.99 vs 1.97). **Clean-sheet chances have no skill:** the Brier score is 0.201 against 0.201 for simply using the league rate. "To score" chances do have skill (0.201 vs 0.219).
- **Recommendation:** v2 is a reasonable base for item 5 (any-GW and 8-week projections, captaincy, goalkeepers), because it projects any fixture directly and is at least as good as the alternatives. On its own, though, it doesn't justify replacing the app's model yet. Fix the clean-sheet weakness first (see "Next"), then decide.

## Design

**1. Team model.**
- **Ratings:** each team has an attack and a defence rating, plus one home-advantage term. They are fitted by weighted Poisson regression on a target of 0.6 × xG + 0.4 × goals per team-match.
- **Weighting:** this season's matches carry an exponential time decay with a 90-day half-life.
- **Priors:** a ridge penalty (strength 6) pulls each rating towards last season's. Last season's ratings come from a light-ridge fit to all 380 matches of 2025/26 (vaastav/Fantasy-Premier-League: fixtures plus per-match player xG summed by team).
- **Promoted teams:** Coventry, Ipswich and Hull start at the average of the three relegated teams (Burnley, West Ham, Wolves).
- **Per fixture:** expected goals λ for each side; clean-sheet chance exp(−λ_opp); to-score chance 1 − exp(−λ).

**2. Minutes model.**
- Three logistic regressions, P(start), P(appear) and P(60+), refitted each GW on earlier GWs.
- Features: started last match; start rate over the last 3 and 6 matches and the season; appearance rate over the last 6; minutes per start over the last 6; last season's starts / 38; days since the team's previous PL match; history length; goalkeeper flag.
- Not used in the backtest: injury flags and chance of playing (no history of them exists), and European fixtures (not in the data).
- Live mode multiplies the probabilities by the current chance of playing.

**3. Player shares.**
- Each player's xG (and xA) as a share of his team's xG (and xA) while he was on the pitch: Σ player xG / Σ (team xG × minutes / 90).
- Weights: the last 6 GWs count 2×, the rest of this season 1×, last season 0.5×. Last season is matched by full name: 475 of 683 players.
- Shrinkage: towards the position's pooled share, with 2 team-xG units of prior.
- Not in the backtest: a +0.05 xG/90 bump for first-choice penalty takers, used live only, because the set-piece order is current information.
- **Rates for other scoring:** defensive-contribution hit rate per 60+ appearance, bonus per appearance, yellow and red cards per 90, and goalkeeper saves per unit of opponent xG. Each is shrunk towards its position rate (`fpl_model_v2.player_rates`): the defensive-contribution and bonus rates with 4 pseudo-appearances, the card rates with 4 pseudo-90s, and the saves rate with 3.0 xG of opponent xG faced.

**4. Points (2026/27 scoring)** per player-fixture:

| Component | Formula |
|---|---|
| Appearance | 1 × P(1–59 min) + 2 × P(60+) |
| Goals | (GK 10 / DEF 6 / MID 5 / FWD 4) × xG, where xG = share × λ_team × expected minutes / 90 |
| Assists | 3 × xA (FPL assists matched xA closely in the smoke test: 31 vs 30.7) |
| Clean sheet | (4 / 4 / 1 / 0) × P(60+) × exp(−λ_opp) |
| Goals conceded (GK/DEF) | −E[⌊G/2⌋] with G ~ Poisson(λ_opp) |
| Saves (GK) | E[⌊S/3⌋] with S ~ Poisson(save ratio × λ_opp) |
| Defensive contribution | 2 × P(60+) × DC hit rate (DEF ≥10, MID/FWD ≥12) |
| Bonus | P(appear) × bonus rate × √(this fixture's attacking/defensive return ÷ an average fixture's) |
| Cards | −(yellow/90 + 3 × red/90) × expected minutes / 90 |

- Doubles add up and blanks score zero, because every fixture is projected separately.
- A Monte Carlo simulation (1,000 draws) gives the q10–q90 range.

**Hyper-parameters** were chosen in advance, not tuned on the walk-forward: xG weight 0.6, half-life 90 days, prior strength 6, recent window 6 GWs.

## Walk-forward GW4–15 (no look-ahead)

The rows are the same 8,060 player-GWs as before, so the numbers sit side by side with the fixed model and the baselines.

**Rank correlation within position, active players:**

| Position | prod | fixed | **v2** | last5 | ppg90 |
|---|---|---|---|---|---|
| GK | 0.155 | 0.158 | 0.266 | 0.316 | **0.329** |
| DEF | 0.284 | 0.369 | **0.388** | 0.367 | 0.371 |
| MID | 0.410 | **0.503** | 0.488 | 0.417 | 0.442 |
| FWD | 0.396 | **0.498** | 0.497 | 0.443 | 0.472 |
| All | 0.311 | 0.382 | **0.410** | 0.386 | 0.404 |

**MAE, active players:** v2 1.99, fixed 1.97, ppg90 2.14. For goalkeepers, v2 is best (2.16).

**Top-20:** v2 found 14.2% of each GW's top 20 (last5 15.4%, fixed 10.8%). Its picks averaged **4.33** actual points, the best of any predictor.

**Captain from team 5558831's squad** (average base points):

| Best possible | Your captain | prod | fixed | **v2** | ppg90 |
|---|---|---|---|---|---|
| 10.9 | 6.7 | 3.5 | 5.2 | **5.8** | 3.8 |

**Recommended single transfer** (11 decisions):

| Predictor | Predicted gain | Actual gain, next GW | Actual gain, 3 GWs | Share positive |
|---|---|---|---|---|
| v2 | 3.4 | **4.6** | 9.2 | **91%** |
| fixed | 4.8 | 3.0 | 9.3 | 82% |

v2 is the only predictor that doesn't over-promise.

**q10–q90 coverage (target 80%):**

| Players | v2 | fixed |
|---|---|---|
| Active | 85–88% | 65–80% |
| All | 90–96% | |

v2's ranges are slightly too wide where fixed's were too narrow.

**Is it significant?** These are paired differences in rank correlation across 48 GW-position cells, with a bootstrap 95% interval:

| Comparison | Mean difference | 95% interval | v2 better in |
|---|---|---|---|
| v2 − fixed | +0.028 | −0.014 to +0.076 | 25/48 |
| v2 − ppg90 | +0.006 | −0.022 to +0.036 | 30/48 |

Neither is clear. The captain gain over fixed comes from three good weeks (+7, +6, +5) against two bad ones (−5, −3).

## Calibration

| Probability | Brier (model) | Baseline | Verdict |
|---|---|---|---|
| Player scores (n = 8,060) | 0.0311 | 0.0347 (overall rate) | Skill (+10%). Well calibrated below 20%; over-confident at 20–40% (predicted 0.24/0.34, observed 0.21/0.27) |
| Player starts | 0.093 | 0.220 | Good and well calibrated in every bin |
| Team keeps a clean sheet (n = 240) | 0.201 | 0.201 (team rate), 0.201 (league rate) | **No skill.** Under-predicts weak defences (predicted 0.16, observed 0.24) |
| Team scores | 0.201 | 0.219 (team rate) | Skill, but over-confident at the top (0.84 predicted vs 0.77 observed) |
| Team goals | MAE 0.95 | – | Mean λ 1.45 vs actual 1.39: about 4% too high |

## Next (before or alongside the boosts)

- **Clean sheets:** the Poisson exp(−λ) assumption looks too extreme, with too few clean sheets for weak sides and too many for strong ones. Try more shrinkage of defence ratings, or calibrate the clean-sheet chance directly. Market odds (boost 1) are the most likely fix.
- **Goalkeepers:** v2 still trails points per 90. Saves and clean-sheet calibration are the likely gaps.
- **Overall goal level:** λ runs about 4% high. Add a league-level scaling term fitted on recent weeks.
- **Item 5** (8-week projections, captain, goalkeepers in the app) is not started.

---

# Two-season test, market odds, calibration and blend (v2.1–v2.4)

Written 2026-12-17. Code: `analysis/backtest.py` (stages 1–4), `analysis/odds.py`. Parameters: `analysis/out/bt_params.json`. Logs: `analysis/out/bt_log_*.txt`.

**Set-up.**

- **2025/26:** GW4–38, 35 GWs, with 2024/25 as the prior. Data from vaastav/Fantasy-Premier-League. Deadlines are approximated as 90 minutes before each GW's first kickoff.
- **2026/27:** GW4–15, 12 GWs, with 2025/26 as the prior.
- **No look-ahead:** every model is refitted each GW on earlier data only.
- **Parameters** (odds weight, calibration, blend weights) are **chosen on 2025/26 and checked on 2026/27**.
- **Metric:** rank correlation within position for active players, per GW and position cell. Bootstrap 95% intervals are paired over cells: 140 cells in 2025/26, 48 in 2026/27.

## Which model wins, per position

Rank correlation, active players; higher is better. The winner in each row is in bold.

| Position | 2025/26: fixed | ppg90 | v2 | v2 + odds | **blend** | 2026/27: fixed | ppg90 | v2 | v2 + odds | **blend** |
|---|---|---|---|---|---|---|---|---|---|---|
| GK | 0.284 | 0.289 | **0.366** | 0.360 | 0.364 | 0.184 | **0.329** | 0.266 | 0.277 | 0.270 |
| DEF | 0.407 | 0.372 | 0.420 | 0.427 | **0.428** | 0.370 | 0.371 | 0.388 | 0.381 | **0.390** |
| MID | **0.492** | 0.446 | 0.471 | 0.471 | 0.483 | **0.504** | 0.442 | 0.488 | 0.485 | 0.490 |
| FWD | 0.526 | 0.485 | 0.514 | 0.514 | **0.527** | 0.497 | 0.472 | 0.497 | 0.501 | **0.509** |
| All | 0.427 | 0.398 | 0.443 | 0.443 | **0.450** | 0.389 | 0.404 | 0.410 | 0.411 | **0.415** |

**In plain language.**

- **v2 clearly beats points per 90 on the long season.**
  - Overall: +0.045, interval +0.026 to +0.063.
  - It's better in every position. Goalkeepers gain most (+0.077, +0.019 to +0.134).
- **Against the fixed old model, v2 is ahead overall but not clearly:** +0.015, interval −0.003 to +0.035.
  - **Goalkeepers:** v2 is clearly better (+0.082, +0.020 to +0.148).
  - **Midfielders:** the fixed old model is clearly better (−0.022, −0.034 to −0.010; v2 wins only 9 of 35 GWs).
  - **Defenders and forwards:** level.
- **The per-position blend of v2 and points per 90 is the best predictor on both seasons.**
  - Weights chosen on 2025/26: GK 100% v2, DEF 90%, MID 70%, FWD 80%.
  - On 2025/26 it beats fixed clearly: +0.023, +0.004 to +0.042.
  - On this season it is again the best overall (0.415), though the 12-GW margins aren't significant. Against fixed: +0.026, −0.016 to +0.072.
- **Goalkeepers disagree across seasons.** v2 wins on 35 GWs of 2025/26, while points per 90 wins this season (0.329 vs 0.27). The difference this season isn't significant (−0.059, −0.132 to +0.032). With 35 weeks against 12, the 2025/26 evidence carries more weight.
- **MAE:** the fixed old model is best on both seasons (1.81 vs about 1.89). As noted earlier, MAE rewards predicting low values and says little about ranking.
- **Top-20 hit rate:**
  - 2025/26: v2 17.4%, fixed 13.6%, ppg90 14.0%.
  - 2026/27: v2 final 14.6%, last5 15.4%, fixed 10.4%.
- **q10–q90 coverage, active players (target 80%):** v2 85–91% (slightly wide); fixed 68–84% (narrow, especially goalkeepers at 68–70%).

## Boost 1: market odds

- **What it does:** the market-average 1X2 and over/under 2.5 odds (football-data.co.uk, pre-closing) are turned into each side's expected goals via Poisson, then blended log-linearly with the team model.
- **Weight:** chosen on 2025/26 by how well team goals are predicted (Poisson deviance): **75% market**.

| | 2025/26 goal deviance | 2025/26 CS Brier | 2026/27 goal deviance | 2026/27 CS Brier |
|---|---|---|---|---|
| League CS rate (baseline) | – | 0.1853 | – | 0.2012 |
| v2 | 0.9096 | 0.1773 | 0.8987 | 0.2009 |
| v2 + odds (75%) | **0.8976** | **0.1726** | 0.9034 | **0.1995** |

- **Team level:** odds help on 2025/26 (better goal predictions and a lower clean-sheet Brier). This season they're mixed: clean sheets improve a little, goal predictions get slightly worse.
- **Player level:** odds don't improve goalkeeper ranking (2025/26 0.366 → 0.360; 2026/27 0.266 → 0.277), or ranking overall (0.443 → 0.443; 0.410 → 0.411).
- **Clean sheets this season remain at about the league rate (no skill).** Weak defences keep more clean sheets than either the model or the market expects (predicted 0.16, observed 0.23 in the lowest band).
- **Verdict:** a small, real gain for team probabilities. Not a player-ranking win. Worth keeping for the clean-sheet and goal chances the planner will use.

## Calibration

Both calibrations were fitted on 2025/26 and checked on 2026/27.

- **Clean-sheet chance:** logistic recalibration, logit p' = 0.05 + 1.17 × logit p.
  - 2025/26 (in-sample): Brier 0.1726 → 0.1722.
  - **2026/27: 0.1995 → 0.2020, worse than the league rate.** Implemented by adjusting each side's goals conceded, it also made team goal predictions worse (0.9034 → 0.9174).
- **Player goal chance:** per-90 xG recalibrated as x' = 0.70 × x^0.85.
  - 2025/26: it fixes the 20–40% over-confidence (0.30–0.40 band: predicted 0.34 → 0.33, observed 0.25 → 0.27), with Brier 0.0266 → 0.0265.
  - **2026/27: Brier 0.0311 → 0.0312, no gain.** The 30–40% band holds only 36–55 cases.
- **Verdict: drop both.** Neither helps out of sample. Rankings are unaffected either way (v2 + odds 0.443 vs final 0.444; 0.411 vs 0.409).

## Recommendation

1. **Use a per-position predictor:**
   - Midfielders: the **fixed old model**, or a fixed/v2 blend (not tested yet).
   - Defenders and forwards: the **v2/per-90 blend**.
   - Goalkeepers: **v2**, but keep watching it against points per 90 this season.
   - That combination beats every single model on both seasons.
2. **Keep the market-odds blend** in v2's team model (75% market) for team expected goals and clean-sheet chances. Drop the calibration layers.
3. **Clean-sheet chances are the weakest part on both seasons.** They're only slightly better than the league rate. Treat clean-sheet-driven decisions (defender and goalkeeper picks, Bench Boost value) with care.
4. **Not wired into the app.** A–C in `docs/PLAN.md` are not started.

---

# Midfield mix and the production predictor

Written 2026-12-17. Weights: `analysis/out/final_predictor_weights.json`. Calibration is dropped, so "v2" here means v2 with the 75% odds blend.

**Midfield: 70% old model + 30% v2.**
- This weight was chosen on 2025/26 from a 0–100% grid. It beats the old model alone on both seasons:

  | Season | Mix | Old model | Difference (95% interval) |
  |---|---|---|---|
  | 2025/26 | 0.503 | 0.492 | +0.010 (+0.006 to +0.015) |
  | 2026/27 | 0.513 | 0.504 | +0.010 (+0.001 to +0.020) |

- It also clearly beats v2 alone for midfielders.

**Final per-position predictor:**
- **Weights:** GK 100% v2; DEF 90% v2 + 10% per-90; MID 70% old + 30% v2; FWD 80% v2 + 20% per-90. These were re-chosen with uncalibrated v2 and came out the same as before.
- **Overall rank correlation:**
  - 2025/26: **0.454**, against fixed 0.427, v2 0.443 and per-90 0.398. Clearly better than fixed (+0.027, +0.009 to +0.045) and than v2 (+0.011, +0.007 to +0.015).
  - 2026/27: **0.423**, against fixed 0.389, v2 0.411 and per-90 0.404. Better than v2 (+0.012, +0.006 to +0.018). Against fixed, +0.034 (−0.006 to +0.079) is not significant on 12 GWs.
- **Not adopted:** a 70% old + 30% v2 mix also scores higher for forwards (0.536 and 0.516, against 0.524 and 0.507 for the chosen v2/per-90 mix). It was found while testing midfield, not chosen in advance, so it should be confirmed separately before switching.

**Wiring (branch `model-v2`).** The model lives in `fpl_model_v2.py`; `analysis/model_v2.py` is now a shim. Each `precompute.py` run does this:

1. **Prior:** download last season's vaastav files into `.cache/` (gitignored).
2. **Projections:** build v2's inputs from the same bootstrap, fixtures and history, then project GW+1 to GW+8 as of the next deadline.
   - Chance of playing: as given for GW+1; later weeks recover by 25 points a week; players who have left score 0.
3. **Upcoming odds**, used at 75% for team goals and clean sheets where available:
   - first football-data.co.uk `fixtures.csv` (Premier League rows),
   - then The Odds API (`ODDS_API_KEY`), only when football-data has no odds for the next GW: the match result in one region, 1 credit a call, at most one call every 6 hours (`fpl_model_v2.ODDS_API_MIN_HOURS`); between calls the last call's prices are used again,
   - otherwise model only.
   `pipeline_meta.json` records the odds source.
4. **Next GW:** `expected_pts` becomes the per-position mix, and `pts_low`/`pts_high` become v2's q10/q90.
   - The old values are kept as `xpts_old`, `pts_low_old` and `pts_high_old`.
   - `xpts_v2`, `ppg90` and `xpts_source` (the mix used) are added.
5. **8-week projections:** new columns `proj_gw{n}` for the next 8 GWs (week 1 = the final mix, weeks 2–8 = v2 per fixture) and `proj_total`.
6. **Fallback:** if any of this fails, the old values stay, the run is marked degraded, and a warning is logged.

**Local run on 2026-12-17** (no odds available: no key locally, and football-data had no Premier League rows yet):
- **Coverage:** all 683 players got v2 projections for GW16–23. No empty columns; the 52 and 87 existing columns are unchanged, plus 15 new ones.
- **Changes against the live files** (the fixed model):

  | Position | Top-20 overlap | Notes |
  |---|---|---|
  | GK | 20 | |
  | DEF | 11 | De Cuyper first at 6.0 |
  | MID | 15 | Ødegaard first |
  | FWD | 19 | Haaland 4.2 → 6.7 |

- **Team 5558831:** the captain pick goes from Hill (cap EV 10.7) to **Haaland (14.8)**. Squad total 40.0 → 58.7 xPts.
- **Overall level:** the mean `expected_pts` rose 0.99 → 1.19. That's v2's scale, which matched actual points in the backtest; the old model ran low.
- **Tests:** all 7 pages render on the new files.
- **Known issue:** midfielders' week 1 includes 70% of the lower-scaled old model, so GW16 totals (816 across all players) sit below GW17–23 (893–934). For example, Bruno Fernandes shows 3.3 in GW16 and 5.8 in GW17. This matters when 8-week totals are summed.
  - Fix options: rescale the old model to v2's level before mixing, or use v2 for week 1 in `proj_total`.

---

# Scale: every predictor on the actual-points scale before mixing

Written 2026-12-17. Script: `analysis/rescale.py`. Log: `analysis/out/rescale_log.txt`. Scales: `analysis/out/affine_scales.json`, copied into `fpl_model_v2.TO_ACTUAL`.

**Why.** The old model under-predicts by about 15–25% on average. Raw midfield-mix totals were 86% of actual points on 2025/26 and 84% on 2026/27. So GW+1, which uses the mix, sat below weeks 2–8, which are pure v2. Captaincy, the starting XI, transfers and chip squads all compare players across positions, so that offset would bias them all.

**Two rescales were tried per position and per source (old, v2, per-90), fitted on 2025/26 and checked on 2026/27:**

| | Predicted / actual totals (2026/27) | Top-50 actual / predicted (2026/27) | Top-50 share DEF / MID / FWD / GK (2026/27; actual 41 / 37 / 13 / 9%) | Rank change |
|---|---|---|---|---|
| Raw mix | GK 0.92, DEF 1.01, **MID 0.84**, FWD 0.96 | 1.09 / 0.94 / 0.95 / 1.00 | 45 / 31 / 18 / 6% | – |
| Mean-matching (× actual mean ÷ predicted mean) | 0.93, 1.02, 0.98, 0.96 | GK 1.23, **MID 0.86** | 34 / **51** / 13 / 3% | 0.0000 |
| **a + b × prediction on active players** | **0.99, 1.03, 1.01, 0.99** | GK 1.04, DEF 1.00, MID 0.98, FWD 1.12 | **37 / 38 / 13 / 12%** | −0.0016 (n.s.) |

- **Mean-matching** fixes the totals, but inflates the top end: top midfielders are 12–14% over-predicted, and midfielders take half of each GW's top 50. The old model's shortfall is in the low end, not the top.
- **The intercept-plus-slope fit (chosen)** fixes both the totals and the top end. It barely touches ranking within a position: −0.0005 on 2025/26, −0.0016 on 2026/27, neither significant.
- **What it gives up:** active MAE gets slightly worse (1.85 → 1.88 and 1.84 → 1.88), because MAE rewards under-prediction on skewed points.
- **Remaining gaps:** this season's top forwards are still under-predicted (1.12), and 2025/26's top 50 still holds slightly too many midfielders (44% vs 38%).

**Fitted values** (2025/26, players with minutes in their last 3 GWs; points = a + b × prediction):

| Position | old | v2 | per-90 |
|---|---|---|---|
| GK | +1.21 + 0.68x | −0.23 + 1.17x | +1.08 + 0.56x |
| DEF | +0.75 + 0.83x | +0.27 + 0.92x | +0.95 + 0.55x |
| MID | +0.81 + 0.84x | +0.37 + 0.84x | +0.91 + 0.58x |
| FWD | +1.01 + 0.81x | +0.39 + 0.87x | +1.05 + 0.55x |

**In production** (`fpl_model_v2.to_actual`):
- **Active players** (minutes in their last 3 GWs) get chance × max(0, a + b × prediction ÷ chance). The chance of playing is taken out before the rescale and put back after, so a player at 0% stays at 0. Zero projections (blanks, players who left) stay 0, and players with no recent minutes keep their raw value.
- **Weeks 2–8** use v2's rescale with the recovering chance of playing, so every week is on one scale.

**Local precompute run (2026-12-17, no odds), compared with the live files:**
- **GW16 vs GW17 totals by position:** MID 0.97, DEF 0.98, FWD 0.95, GK 1.01. Before the rescale, midfield's week 1 was about 10% low.
- **Remaining differences come from fixtures:**
  - Bruno Fernandes: 3.46 → 5.22, from Arsenal away (FDR 5) to Forest at home.
  - Ødegaard: 5.64 → 4.44, from Man Utd at home to Palace away.
- **Top-20 overlap with the live files:** GK 20, DEF 11, MID 15, FWD 19.
- **Team 5558831:** captain **Haaland** (cap EV 13.24). The live files pick Hill (10.65). Squad total 58.0 xPts (live 40.0).
- **Tests:** all 7 pages render on the new files; the full suite passes (48); `data/` restored.

---

# Phase 2, item 1: season replay (the pass/fail test)

Written 2026-12-17 on branch `phase2`. Script: `analysis/season_replay.py`. Outputs: `analysis/out/replay_summary.csv`, `replay_variants.csv`, `replay_multistart*.csv`; logs `replay_log*.txt`.

**What it does.** A simulated manager follows one predictor every GW, and the decisions are scored with actual FPL points.
- **Predictions:** the walk-forward ones from `analysis/backtest.py` (no look-ahead), so the replay starts at GW4.
- **Rules:** the same for every strategy; only the predictions differ.

| Decision | Rule |
|---|---|
| Squad | An optimiser (ILP) maximises predicted XI points + captain + 0.1 × bench, within FPL selling value + bank, 2/5/5/3, max 3 per club |
| Transfers | An extra free transfer if it adds ≥ 1 predicted point; a −4 hit only if it adds ≥ 5 |
| XI and captain | Best formation by prediction; captain = top prediction, vice = second |
| Scoring | FPL autosubs; vice-captain if the captain didn't play; Bench Boost counts all 15 |
| Money and free transfers | Per-GW prices and FPL selling prices. Free transfers bank to 5 and are kept on Wildcard and Free Hit weeks |
| Chips | One per GW, each once per half. Wildcard if a rebuild beats the best transfers by ≥ 8; Free Hit if a one-week squad beats the current one by ≥ 10; Bench Boost if the bench is predicted ≥ 9; Triple Captain if the captain is predicted ≥ 7. Unused chips are forced in the last four GWs of each half. The thresholds were set in advance, not tuned |

**Strategies:**
- **app:** the production per-position mix.
- **v2:** v2 only.
- **old:** the fixed old model.
- **ppg90:** points per 90.
- **last5:** form, the last-5 average.
- **hold:** the app's initial squad, never transferred, with app captaincy plus Bench Boost and Triple Captain.

All predictors are put on the actual-points scale, so one set of thresholds fits all.

## Results

**One path is noisy.** Starting fresh at GW4 with £100m, 2025/26 GW4–38:

| | app | v2 | old | ppg90 | last5 | hold |
|---|---|---|---|---|---|---|
| With chips | 2011 | **2108** | 1890 | 1945 | 1864 | 1875 |
| No chips | **2066** | 1972 | 1818 | 1883 | 1712 | 1839 |

App and v2 swap places by about 95 points depending only on chip timing. One different transfer changes every later week.

**So the pass/fail metric averages several start weeks:**
- 2025/26 starts at GW4, 8, 12, 16, 20 and 24 (each to GW38); 2026/27 starts at GW4, 6, 8 and 10 (to GW15).
- Every start is a fresh £100m squad, run both with and without chips.
- Table values are points per GW averaged over the starts. The bracket shows how many starts the app won against that strategy.

| Season, variant | **app** | v2 | old | ppg90 | last5 | hold |
|---|---|---|---|---|---|---|
| 2025/26, chips | **60.1** | 61.5 (2/6) | 55.0 (6/6) | 55.6 (6/6) | 50.0 (6/6) | 54.8 (6/6) |
| 2025/26, no chips | **57.7** | 56.4 (4/6) | 52.4 (5/6) | 52.8 (6/6) | 48.4 (6/6) | 53.9 (6/6) |
| 2026/27, chips | **55.2** | 54.6 (2/4) | 50.6 (3/4) | 48.2 (3/4) | 53.2 (3/4) | 51.4 (3/4) |
| 2026/27, no chips | **52.5** | 52.4 (2/4) | 50.8 (2/4) | 46.6 (3/4) | 50.2 (3/4) | 49.8 (3/4) |

**In plain language.**
- **The model-driven app beats the simple strategies by 2–10 points per GW.** Against the old model it gains 1.7–5.3, against points per 90 4.5–7.0, against form chasing 2–10, and against holding the initial squad 2.7–5.3.
- **App and v2-only are tied:** the gaps are −1.4, +1.3, +0.6 and +0.1 per GW, with each winning about half the starts. The replay can't separate them.
- That's consistent with the ranking test, where the per-position mix was only about 0.01 better than v2.

**Your season.** Starting from team 5558831's real GW3 squad and bank, GW4–15:

| | Points GW4–15 | Chips used in the period |
|---|---|---|
| **Your actual** | 645 | Wildcard (GW6) |
| App, Wildcard only (like for like) | **690 (+45, +3.8/GW)** | Wildcard (GW5) |
| App, no chips | 696 | none |
| App, all chips | 724 | Wildcard, Bench Boost, Triple Captain (you still hold BB, TC, FH) |
| v2, Wildcard only | 657 | |
| Old model, Wildcard only | 626 | |
| Per-90, Wildcard only | 575 | |
| Hold your GW3 squad | 593 | |

Your 645 is ahead of points per 90, form chasing and holding. Following the app's transfers and captaincy would have scored about 45 more over 12 GWs with the same chip use.

## How later changes are judged

These are the baseline values for app points per GW, averaged over starts:

| | Chips | No chips |
|---|---|---|
| 2025/26 | 60.13 | 57.70 |
| 2026/27 | 55.18 | 52.46 |

**Accepted as the guardrail (2026-12-17).**
- **Main test:** the two-season ranking test stays the main test for any change.
- **Replay check:** the replay is run on the same starts as this baseline, and the paired difference (new − baseline, points per GW) is reported with a 95% bootstrap interval over the start × variant cells.
- **Pass:** a change passes if that interval doesn't sit clearly below zero. The aim is to make sure decisions don't get worse; 1 point per GW is within the noise seen between app and v2.

## Limits

- **Decisions use next-GW predictions only,** without multi-week planning: the backtest has no honest multi-week projections. That makes all strategies equally myopic.
- **Chip thresholds are fixed rules,** not the app's chip planner.
- **Fresh starts use £100m at the start GW's prices.**
- **No injury or news knowledge beyond the predictions.**
- **The comparison with you** is one path from one starting squad.

---

# Phase 2, item 2: minutes

Written 2026-12-17 on branch `phase2`.
- Scripts: `analysis/exp_minutes.py` (minutes accuracy), `analysis/run_candidate.py` + `analysis/evaluate_change.py` (ranking test and replay guardrail).
- Results: `analysis/out/exp_minutes.csv`, `cand_minutes*_ranking.csv`, `cand_minutes*_replay.csv`, logs `cand_minutes*_log.txt`.

**Tried.** New pre-match features for the start / appear / 60+ models:

| Group | Features |
|---|---|
| Congestion (festive period) | Team PL matches in the previous 10 days; days to the team's next match |
| European weeks | Club in Europe this season |
| Injury returns | Streak of games without minutes; that streak × the player's usual start rate |
| In-match rotation | Minutes in his last match; share of the last 6 appearances off the bench |
| Manager changes / rotation | Team churn: share of starters changed between the team's previous two matches |

Each was tried with logistic regression and with gradient-boosted trees.

**Minutes accuracy** (walk-forward, Brier score, lower is better):

| | Current | Logistic + new | Boosted | Boosted + new |
|---|---|---|---|---|
| 2025/26 start | 0.0842 | **0.0766** | 0.0817 | 0.0768 |
| 2025/26 60+ | 0.0866 | **0.0788** | 0.0833 | 0.0792 |
| 2026/27 start | 0.0926 | **0.0846** | 0.0923 | 0.0871 |
| 2026/27 60+ | 0.0975 | **0.0899** | 0.0970 | 0.0925 |

The boosted model added nothing beyond the new features and was worse this season.

**Ablation** (start Brier with all new features, then with one group removed):

| Season | All new | − Europe | − churn | − returns | − congestion | − in-match |
|---|---|---|---|---|---|---|
| 2025/26 | 0.0766 | 0.0766 | 0.0766 | 0.0778 | 0.0764 | 0.0815 |
| 2026/27 | 0.0846 | 0.0846 | 0.0846 | 0.0858 | 0.0845 | 0.0906 |

- **The gain comes from in-match minutes (most) and injury returns.**
- **Congestion, European weeks and team churn add nothing** with PL-only data. European fixtures and manager-change dates aren't in the data, and the proxies didn't capture them.
- **Kept, the lean set:** the current features + streak, returning, minutes last match, sub share.

**Two-season ranking test** (production mix, active players, paired vs baseline):

| Position | 2025/26: base → new | Difference (95% interval) | 2026/27: base → new | Difference (95% interval) |
|---|---|---|---|---|
| GK | 0.360 → 0.372 | +0.012 (−0.006 to +0.031) | 0.277 → 0.276 | −0.001 (−0.019 to +0.019) |
| DEF | 0.429 → 0.462 | +0.033 (+0.023 to +0.042) | 0.389 → 0.414 | +0.025 (+0.011 to +0.040) |
| MID | 0.503 → 0.522 | +0.020 (+0.015 to +0.024) | 0.513 → 0.530 | +0.017 (+0.012 to +0.022) |
| FWD | 0.522 → 0.563 | +0.041 (+0.023 to +0.059) | 0.505 → 0.574 | +0.068 (+0.038 to +0.100) |
| **All** | **0.454 → 0.480** | **+0.026 (+0.019 to +0.034)** | **0.421 → 0.448** | **+0.027 (+0.016 to +0.040)** |

- Outfield positions improve clearly on both seasons.
- Goalkeepers are unchanged: +0.012 and −0.001, both well inside the noise, because GK minutes barely vary.

**Replay guardrail** (app, baseline starts, paired, points per GW):

| Scope | Cells | Base | New | Difference (95% interval) | New better |
|---|---|---|---|---|---|
| Both seasons | 20 | 56.87 | 58.50 | **+1.63 (+0.40 to +2.99)** | 15/20 |
| 2025/26 | 12 | 58.91 | 59.46 | +0.55 (−0.45 to +1.60) | 8/12 |
| 2026/27 | 8 | 53.82 | 57.06 | +3.24 (+0.90 to +5.76) | 7/8 |

**Verdict: kept.** The ranking test improves for every outfield position on both seasons, no position is worse, and the replay rises.

**Wired into production:**
- `fpl_model_v2.MINUTES_FEATURES = MIN_FEATURES_LEAN`.
- The same four features are computed for live future-GW rows (`_live_minutes_extras`).
- v2's row of `TO_ACTUAL` was refitted on 2025/26 for the new predictions.
- Local precompute: v2 `ok` for all players; captain Haaland (cap EV 13.9); GW16/GW17 levels by position still match; all 7 pages render; full suite passes (59).

**Follow-ups found:**
- **The midfield mix may now be too old-heavy.** v2 alone now ranks midfielders better than the old model (0.526 vs 0.492 on 2025/26), so the 70% old / 30% v2 weight should be re-chosen.
- **Long-injured players returning soon are under-projected.** Saka, back 27 Dec, projects 0.1–0.2 in GW17–19. The streak feature can't see return dates, which come from FPL news; this belongs to item C (live team news).

---

# Phase 2, item 2b: midfield mix and FPL-news return dates

Written 2026-12-17 on branch `phase2`. Baseline = item 2 (lean minutes model, MID 70% old + 30% v2).

## Midfield mix (`analysis/exp_mid_mix.py`)

After the minutes change, v2 alone ranks midfielders better than the old model (0.526 vs 0.492 on 2025/26). So the old-model share of the midfield mix was re-chosen on a 0–1 grid on 2025/26, then checked on 2026/27.

| Old-model share | 0 | 0.2 | 0.3 | **0.4** | 0.5 | 0.7 (was) | 1.0 |
|---|---|---|---|---|---|---|---|
| 2025/26 MID ranking | 0.526 | 0.531 | 0.533 | **0.533** | 0.531 | 0.522 | 0.493 |
| 2026/27 MID ranking | 0.533 | 0.538 | 0.539 | **0.539** | 0.538 | 0.530 | 0.504 |

- **Ranking test:**

  | Position | 2025/26 | 2026/27 |
  |---|---|---|
  | MID | +0.011 (+0.006 to +0.015) | +0.009 (+0.002 to +0.017) |
  | All (other positions unchanged) | +0.003 | +0.002 |

- **Replay:** +0.35 points per GW (−0.83 to +1.54), better in 11 of 20 cells. Not worse.
- **Kept:** MID = 40% old + 60% v2 (`fpl_model_v2.NEXT_GW_MIX`).
- **Tracking:** the two-season averages behind the tracking flags were updated to the current model (`tracking.TWO_SEASON_AVG`): GK 0.348, DEF 0.449, MID 0.535, FWD 0.565.

## Return dates from FPL news (live only, cannot be backtested)

**What it does.** Flagged players whose FPL news says "Expected back DD Mon" or "Suspended until DD Mon" get a return GW: the first GW in which their own club plays on or after that day.
- **Chance of playing:** 0 before the return GW. Suspensions: 100% from the return GW. Injuries: 50% in the return GW, 75% the week after, then 100%.
- **Due back for the next GW** (changed on 31 Dec 2026, audit F05): he keeps his date. FPL's own chance of playing stands for that GW as it is, and the steps go on from the week after. Before, his date was dropped the moment the deadline before it passed, and his role with it: Saka ("Expected back 2 Jan") read 1.1 points over GW19-26 instead of 33.7.
- **"Ineligible to face parent club"** (changed on 31 Dec 2026, audit F14): a loan player misses only his club's matches against his parent club and is at 100% for the rest. FPL's news doesn't name that club, and its date is sometimes the day of that match (Garnacho, "21 Dec", against Chelsea that day) and sometimes of the next one (Grealish and Marmoush). So the parent is the club he was at before, this season or last, that his club meets in one of those two matches. When none fits, the date is the day he's back, at 100% as after a ban. Before, a day was added to every such date, so Marmoush also missed his next match.
- **A date that has passed while FPL still flags him** isn't used: FPL's chance stands for the next GW, and after it he has the low start chance of someone who has missed weeks. Checked on 31 Dec with Saka's news set to "Expected back 28 Dec": 0-2% to start and 1.1 to 1.6 points over GW19-26, whether FPL gives him 0%, 50% or 75%. No player was in that state that day (on the Later list in docs/PLAN.md).
- **Role on return:** minutes features come from the matches before the absence. The trailing zero-minute run is dropped, because the new streak feature would otherwise wipe out a regular's role.
- **Scale:** the same per-week chance goes into the actual-points rescale for weeks 2–8.
- **Recorded:** the list of adjusted players goes into `pipeline_meta.json` as `model_v2.news_returns`.

**Local run, 2026-12-17:** 14 players adjusted.

| Player | News | GW17 / GW18 / GW19 (before → after) |
|---|---|---|
| Saka | Thigh, back 27 Dec | 0.13 / 0.24 / 0.49 → 3.25 / 4.21 / 7.52 |
| Murillo | Suspended until 27 Dec | 0.80 / 1.68 / 2.97 → 3.18 / 3.38 / 4.00 |
| Okafor | Thigh, back 1 Jan | 0.47 / 0.95 / 1.54 → 0 / 0 / 1.12 |
| Bobb, King, Talbi | Back 16 Jan | Now 0 until GW21 (before: small non-zero values) |

Caveat: the 100% from the second week back (Saka 7.5 in GW19) is generous for a muscle injury. FPL usually updates the flag as the return nears, and the next run then uses its chance of playing.

## Local precompute check (2026-12-17)

- **Model:** v2 `ok`; captain Haaland (cap EV 13.9).
- **Midfield mix:** Gross 4.09 → 4.93, Tavernier 4.88 → 5.32 for GW16.
- **Top-20 overlap with the current files:** GK 20, DEF 18, MID 17, FWD 17.
- **Tests:** all 7 pages render; full suite passes (62, including tests for date parsing, GW mapping and the ramp); `data/` restored.

---

# Phase 2, item 3: goalkeepers and clean sheets

Written 2026-12-17 on branch `phase2`. Baseline = current `main` (lean minutes model, MID 40% old + 60% v2, GK 100% v2).
- Scripts: `analysis/exp_cleansheets.py`, `analysis/exp_saves.py`, `analysis/exp_gk_mix.py`.
- Results: `analysis/out/exp_cleansheets.csv`, `exp_saves.csv`, `exp_gk_mix_*`.
- The switches stay in `fpl_model_v2.py`, off by default, so these runs can be repeated: `DEF_SHRINK`, `CS_DISPERSION`, `SAVES_MODEL`.

## 1. Team model (clean sheets)

**Dixon-Coles can't help clean sheets.** Its correction re-weights only the 0-0, 1-0, 0-1 and 1-1 scores among themselves. Summed over the opponent's 0-goal row it cancels: e^(−λ)(1 − λμρ) + λe^(−λ)(1 + μρ) = e^(−λ)(1 + λ). So P(clean sheet) stays exactly e^(−μ). As the low-score correction for clean sheets, overdispersed goals (negative binomial) were tested instead: P(CS) = (1 + λ/r)^(−r), which raises the chance of 0 goals most for teams expected to score a lot.

**Team-level screen** (walk-forward, 75% odds blend). Skill = 1 − Brier ÷ Brier of the league clean-sheet rate from earlier GWs.

| Config | 2025/26 skill | 2026/27 skill | 2025/26 goal deviance | 2026/27 goal deviance |
|---|---|---|---|---|
| **Current** | **0.081** | 0.015 | 0.8976 | 0.9034 |
| Memory 180 days (was 90) | 0.081 | 0.015 | 0.8975 | 0.9033 |
| Defensive shrink 4 | 0.081 | 0.013 | 0.8971 | 0.9048 |
| Defensive shrink 10 | 0.080 | 0.012 | 0.8967 | 0.9061 |
| Negative binomial r = 10 | 0.074 | 0.021 | 0.8976 | 0.9034 |
| Negative binomial r = 5 | 0.062 | 0.021 | 0.8976 | 0.9034 |
| Shrink 4 + NB 10 | 0.073 | 0.019 | 0.8971 | 0.9048 |

- **2025/26 is already well calibrated:** teams given under 20% kept clean sheets 13% of the time, against 15% predicted.
- **The weak-defence shortfall is this season only:** 22% observed against 16% predicted, over 87 team-matches, about 1.5 standard errors.
- **Overdispersion trades seasons:** it fixes this season slightly but over-predicts weak teams in 2025/26 (16% predicted, 7% observed).
- **Shrinkage and memory change nothing or make things slightly worse.**
- **Verdict:** none improves both seasons. Dropped without the full pipeline run.

## 2. Saves from shots on target

**What was tried.** Shots on target faced per team-match = saves + goals conceded, for both seasons and last season's prior. A shots-on-target attack/defence model was fitted like the goals model. Expected saves = expected shots on target against − expected goals against.

Results for keepers with 60+ minutes:

| | Saves ranking 2025/26 | Saves ranking 2026/27 | MAE 2025/26 | MAE 2026/27 | Save-points MAE 2025/26 | Save-points MAE 2026/27 |
|---|---|---|---|---|---|---|
| **Current (saves per opponent xG × keeper's own rate)** | **0.241** | **0.253** | 1.400 | 1.491 | **0.532** | 0.569 |
| Shots-on-target model | 0.164 | 0.239 | 1.397 | 1.495 | 0.544 | **0.565** |

- **Ranking is worse on both seasons; errors are about equal.**
- **Likely reason:** the current method carries each keeper's own saves-per-xG history (how many shots his defence lets through), which a team-level shots model loses.
- **Verdict:** dropped.

## 3. Goalkeeper mix (v2 vs per-90), with v2 unchanged

| v2 share | 0 | 0.3 | 0.5 | 0.7 | 0.8 | **0.9** | 1.0 (was) |
|---|---|---|---|---|---|---|---|
| 2025/26 GK ranking | 0.289 | 0.333 | 0.345 | 0.366 | 0.372 | **0.375** | 0.372 |
| 2026/27 GK ranking | 0.329 | 0.338 | 0.323 | 0.319 | 0.302 | **0.285** | 0.276 |

- **Ranking test:**

  | Position | 2025/26 | 2026/27 |
  |---|---|---|
  | GK | +0.003 (−0.007 to +0.012) | +0.008 (−0.007 to +0.022) |
  | All | +0.001 | +0.002 |

  No other position changes.
- **Replay:** +0.31 points per GW (−0.01 to +0.68). Not worse.
- **Verdict: kept,** GK = 90% v2 + 10% per-90. It's a small gain on both seasons and not significant on either.
- **The seasons pull in different directions:** 2025/26's best is about 90% v2, this season's about 30%. Goalkeeper ranking stays the weakest position (0.375 and 0.285). Nothing tried here moves it much.
- **Tracking:** the goalkeeper two-season average was updated to 0.352.

## Local check

- **Precompute:** v2 `ok`.
- **Top goalkeepers:** Trafford 4.57, Verbruggen 4.46, Tzolakis 4.17, Raya 3.98.
- **Captain:** Haaland (cap EV 13.9).
- **Top-20 overlap with the live files:** GK 20, DEF 18, MID 17, FWD 17.
- **Tests:** all 9 smoke tests pass on the new files; full suite passes (70); `data/` restored.

# Phase 2, item 4: defensive contributions

**Rules (2026/27, unchanged from 2025/26):** 2 points for 10 CBIT (clearances, blocks, interceptions, tackles) by a defender, or 12 CBIRT (CBIT + recoveries) by a midfielder or forward, in one match; capped at 2; goalkeepers can't earn it; no minutes requirement. FPL's `defensive_contribution` field is exactly CBIT for defenders and CBIRT for midfielders/forwards (checked on every appearance of both seasons). The rate model is built from the components, so a position change between seasons uses the right count.

**Current model ("rate"):** each player's shrunk hit rate per 60+ appearance, the same in every fixture; a hit only counts with 60+ minutes (7 of about 1,400 hits came in under 60).

**New model ("count", `DC_MODEL = "count"` in `fpl_model_v2.py`):**
- each player's CBIT/CBIRT per 90: recent 6 GWs weighted 2, the rest of the season 1, last season 0.5 (the same weights as the attacking shares), shrunk to the position rate with 4 pseudo-90s; 2024/25 has no counts, so 2025/26 starts from the position rate;
- opponent and venue: how many actions teams make against each opponent, and at home vs away, relative to their own average this season, shrunk to 1 with 6 pseudo-matches;
- chance of reaching the threshold from a negative binomial over 87 minutes (60+) and 25 minutes (sub); any minutes count.

**Tuning on 2025/26 only** (`analysis/exp_defcon.py tune`, then hit log loss):
- shrinkage: 4 pseudo-90s beat 2 and 8 on the count likelihood;
- opponent adjustment: better for defenders, neutral for midfielders and forwards;
- negative-binomial size: defenders 16, midfielders 50, forwards 20 (all better than Poisson for defenders);
- defenders' expected count × 1.04: without it defenders' hits ran 10% short at every size; chosen on 2025/26, it also improves 2026/27.

**Calibration** (walk-forward, every player-fixture, chance of a hit at any minutes):

| Season | Position | Hits | Old predicted | New predicted | Old log loss | New log loss | Old Brier | New Brier |
|---|---|---|---|---|---|---|---|---|
| 2025/26 | DEF | 771 | 720 (0.93) | 775 (1.00) | 0.2160 | **0.2086** | 0.0637 | **0.0622** |
| 2025/26 | MID | 556 | 519 (0.93) | 546 (0.98) | 0.1241 | **0.1201** | 0.0350 | **0.0344** |
| 2025/26 | FWD | 9 | 5 (0.59) | 9 (1.00) | 0.0169 | **0.0137** | 0.0028 | 0.0028 |
| 2026/27 | DEF | 288 | 260 (0.90) | 273 (0.95) | 0.2548 | **0.2527** | 0.0771 | **0.0766** |
| 2026/27 | MID | 163 | 165 (1.01) | 181 (1.11) | 0.1376 | **0.1351** | 0.0375 | **0.0374** |
| 2026/27 | FWD | 1 | 1.3 | 2.3 | 0.0098 | **0.0080** | 0.0012 | 0.0011 |

By predicted band the new model is close to the diagonal (e.g. defenders 2025/26: 0.15 predicted vs 0.15 actual, 0.25 vs 0.28, 0.37 vs 0.42); the bands are in `analysis/out/exp_defcon_bands.csv`.

**Ranking test** (production mix, active players, paired vs current main; v2 rescale refitted on 2025/26 for both sides):

| Position | 2025/26 | 2026/27 |
|---|---|---|
| GK | 0 | 0 |
| DEF | +0.0008 (−0.0023 to +0.0038) | +0.0027 (−0.0032 to +0.0097) |
| MID | +0.0011 (−0.0000 to +0.0022) | +0.0010 (−0.0004 to +0.0026) |
| FWD | 0.0000 (−0.0010 to +0.0010) | −0.0006 (−0.0025 to +0.0010) |
| All | +0.0005 | +0.0008 |

**Replay guardrail** (app, current main's starts, paired, points per GW): **−1.15 (−1.94 to −0.36)**; 2025/26 −0.86 (−1.77 to +0.06), 2026/27 −1.57 (−2.96 to −0.25); candidate better in 6 of 20 cells.

The predictions barely move (per player-GW sd 0.08 for defenders, 0.06 for midfielders, mean +0.01), but single cells swing by 3–5 points either way: small changes flip a transfer and the season path diverges.

**Placebo** (`analysis/exp_defcon_placebo.py`): the same-sized changes scrambled across players (no information), through the same paired replay:

| Seed | Diff (pts/GW) | 95% interval | Better cells |
|---|---|---|---|
| 1 | −0.37 | −1.31 to +0.57 | 8/20 |
| 2 | −0.65 | −1.37 to +0.02 | 8/20 |
| 3 | +0.38 | −0.42 to +1.15 | 11/20 |

Changes this small do add noise (±0.6), but none of the placebos lands clearly below zero, and the DC model's −1.15 is worse than all three. So the replay loss looks real, not just path noise.

**Check: is the rescale biasing cross-position picks?** The per-position v2 rescale was refitted on 2025/26 for the count model (defenders' intercept 0.125 → 0.090, midfielders' 0.112 → 0.085), and that refit is what the ranking test and the replay above used. With it:

| Season | Model | DEF | MID | FWD | GK |
|---|---|---|---|---|---|
| 2025/26 | old: predicted / actual (active) · bias of the top 25 per GW · top 5 | 1.000 · −0.25 · −0.04 | 1.000 · −0.16 · +0.12 | 1.000 · −0.18 · +0.07 | 1.000 · 0.00 · +0.11 |
| 2025/26 | count | 1.000 · −0.29 · +0.09 | 1.000 · −0.16 · +0.07 | 1.000 · −0.17 · +0.13 | 1.000 · 0.00 · +0.11 |
| 2026/27 | old | 1.014 · +0.08 · +0.32 | 0.998 · −0.08 · +1.08 | 0.949 · −0.35 · −0.38 | 0.897 · −0.28 · −0.20 |
| 2026/27 | count | 1.011 · −0.02 · −0.22 | 0.998 · −0.05 · +1.07 | 0.949 · −0.31 · −0.38 | 0.897 · −0.28 · −0.20 |

No cross-position over-projection: totals match, and the top-25 pool the replay picks from has the same bias under both models. The ranking test and replay (deterministic, same inputs) stay at the numbers above.

**What the replay does differently** (`analysis/exp_defcon.py picks`, every start × variant):
- The squads differ from the first GW in nearly every cell and almost never coincide again, so the result is one path against another.
- XI points per GW by position (old → count): 2025/26 DEF 16.93 → 16.85, MID 19.79 → 20.28, FWD 10.29 → 9.52, GK 3.52 → 3.65, captain 6.84 → 6.94; 2026/27 DEF 17.26 → 14.77, MID 15.04 → 15.65, FWD 12.62 → 12.03, GK 4.18 → 4.55, captain 5.46 → 5.30. No consistent position tilt (2025/26 starts slightly more defenders, 2026/27 fewer).
- 2025/26: the players only one side held score the same (3.55 vs 3.54 points per GW held, 1,600 player-GWs each). The loss there comes from timing, XI, captain and chip choices (e.g. Free Hit in GW31 instead of GW33 in several starts), not from picking worse players.
- 2026/27: the count model buys high-CBIT defenders who then scored little (Leif Davis 1.58 and Calafiori 1.68 points per GW held) where the old model holds Gabriel (5.42) and Silva (4.62); its own-only holdings average 3.16 vs 3.25 and start more often (56% vs 51%).

**Control:** current main's own predictions through the same evaluation give a replay difference of exactly 0.00 in every cell, so the baseline cells are current.

**Verdict: not kept.** Better DC calibration doesn't translate into better squads: in 2025/26 it reshuffles equally good picks, and in 2026/27 the extra DC points tip it towards defenders who earn little else. The model was removed from `fpl_model_v2.py`; the experiment scripts (`analysis/exp_defcon.py`, `analysis/exp_defcon_placebo.py`) need the model code from commit 0153255 ("Phase 2 item 4: defensive-contribution count model (tried)") on phase2 to re-run.

# Phase 2, item 5: BPS-based bonus

**BPS rules:** third-party guides describe the 2026/27 changes as: no BPS deduction for being tackled, clearances/blocks/interceptions 1 BPS per 3 (was per 2), saves inside the box 3 and outside 2, +1 for saving a big chance; they disagree on a penalty save (7 or 8). Rather than hard-code a table I couldn't confirm from FPL, the model fits each season's weights from FPL's per-match `bps` totals. The fit explains 89% of match BPS (residual sd 4.0), and the fitted weights follow the published change: clearances/blocks/interceptions 0.62 BPS per action in 2025/26, 0.35 in 2026/27.

**Model ("bps", `BONUS_MODEL` in `fpl_model_v2.py`):**
- weights for minutes, goals by position, assists, clean sheets, goals conceded, saves, penalties, cards and own goals, fitted on this season's matches before each deadline;
- each player's BPS per 90 from everything else (passing, defending, ...), recent GWs weighted as for the attacking shares, shrunk to his position with 3 pseudo-90s;
- every fixture simulated 1,000 times (minutes, goals, assists, one goals-conceded draw per team, saves, cards, plus normal noise of the fitted spread), 3/2/1 to the top three BPS.

**Bonus calibration** (walk-forward, every player-fixture):

| Season | Position | Actual | Old predicted | BPS predicted | Old MSE | BPS MSE | Old rank corr. (appeared) | BPS rank corr. |
|---|---|---|---|---|---|---|---|---|
| 2025/26 | GK | 146 | 137 | 115 | 0.0996 | **0.0964** | 0.009 | **0.047** |
| 2025/26 | DEF | 615 | 657 | 542 | 0.1419 | **0.1377** | 0.120 | **0.170** |
| 2025/26 | MID | 1,033 | 1,085 | 1,071 | 0.1784 | **0.1734** | 0.168 | **0.207** |
| 2025/26 | FWD | 440 | 511 | 372 | 0.3157 | **0.3061** | 0.174 | **0.209** |
| 2026/27 | GK | 74 | 62 | 40 | **0.1768** | 0.1787 | 0.146 | **0.160** |
| 2026/27 | DEF | 171 | 233 | 135 | 0.1327 | **0.1265** | 0.088 | **0.149** |
| 2026/27 | MID | 347 | 380 | 412 | 0.2008 | **0.1990** | 0.189 | **0.210** |
| 2026/27 | FWD | 169 | 160 | 133 | 0.3974 | **0.3896** | **0.178** | 0.175 |

Totals 0.94 of actual on both seasons (old 1.07 and 1.10), but too low for keepers, defenders and forwards and too high for midfielders.

**Ranking test** (production mix, active players, paired vs current main, v2 rescale refitted on 2025/26):

| Position | 2025/26 | 2026/27 |
|---|---|---|
| GK | +0.0037 (−0.0089 to +0.0166) | −0.0127 (−0.0364 to +0.0117) |
| DEF | +0.0001 (−0.0032 to +0.0032) | −0.0014 (−0.0051 to +0.0022) |
| MID | +0.0004 (−0.0010 to +0.0018) | 0.0000 (−0.0023 to +0.0031) |
| FWD | +0.0003 (−0.0043 to +0.0049) | −0.0029 (−0.0093 to +0.0035) |
| All | +0.0011 | −0.0043 (−0.0108 to +0.0021) |

**Replay guardrail** (paired vs current main, points per GW): −0.93 (−1.74 to −0.08); 2025/26 +0.13 (−0.82 to +1.11), 2026/27 −2.52 (−3.13 to −1.98), worse in all 8 cells.

**Verdict: not kept.** Bonus is better predicted player by player, but it doesn't improve the ranking of total points, which gets worse in three positions this season, and the replay is below zero. The model was removed from `fpl_model_v2.py` after commit 0887595 ("Phase 2 item 5: BPS-based bonus model (tried)"); `analysis/exp_bonus.py` needs that commit's model to re-run.

**Both items lose most in this season's replay** (item 4 −1.57, item 5 −2.52): its starts run only to GW15, so a small change in the first picks has little time to wash out. The placebo (item 4) shows that same-sized changes without information land within about ±0.65 over both seasons.

# Phase 2, item 6: forwards running low at the top (penalties skipped)

**Penalties and set pieces: skipped.** FPL's xG already includes penalties, and no source has per-match penalties or free kicks for 2025/26 or 2026/27 (FPL has none, Understat's site no longer serves its data, vaastav's Understat files stop at 2024/25). FPL's set-piece order exists only as snapshots (end of 2025/26, today), so a backtest would see future takers. A penalty bump would double-count for regular takers. Noted in PLAN.md for when a source with non-penalty xG per match exists.

**Diagnosis** (`analysis/exp_forwards.py`, current main, top 10 forwards by the production prediction each GW):

| | 2025/26 | 2026/27 |
|---|---|---|
| actual / final production prediction | 1.050 | 1.111 |
| actual / v2 after its rescale | 1.027 | 1.089 |
| actual / per-90 after its rescale | 1.158 | 1.211 |
| actual / raw v2 | 1.001 | 1.062 |
| appearance points predicted / actual | 1.78 / 1.76 | 1.74 / 1.78 |
| predicted xG / actual xG / actual goals | 0.42 / 0.39 / 0.39 | 0.43 / 0.45 / 0.43 |
| predicted assists / actual | 0.10 / 0.14 | 0.08 / 0.16 |

Raw v2 is about right for top forwards; minutes, xG share and finishing are on target. The straight-line rescale (slope below 1) flattens the top, and the 20% per-90 share (its rescale has slope 0.55) pulls it further. Forwards' assists run a little low (and midfielders' high): FPL's assist definition is broader than xA.

**Candidates** (forwards only; weights and rescale chosen on 2025/26, checked on 2026/27):
- mix v2 + per-90: per-90 share grid 0–1, best 0.1 on 2025/26 (0.5627 vs 0.5625 at today's 0.2);
- mix old + v2: old share grid 0–1, best 0.3 on 2025/26 (0.5702), but 0.5673 on 2026/27 (today 0.5736);
- top-end rescale: a least-squares power curve came out concave (exponents 0.5–0.8) and left the top unchanged, so instead an extra v2 slope above the 80th percentile of 2025/26 active forwards (3.514), chosen so the forwards in each GW's top 50 score as predicted on 2025/26.

| Candidate | FWD ranking 2025/26 | FWD ranking 2026/27 | Top-50 FWD actual/pred 2025/26 · 2026/27 | Replay (pts/GW, 95%) |
|---|---|---|---|---|
| Current main | 0.5625 | 0.5736 | 1.042 · 1.067 | – |
| Mix v2 0.9 + per-90 0.1 | +0.0002 | +0.0023 | 1.021 · 1.050 | −0.12 (−0.72 to +0.45) |
| Mix old 0.3 + v2 0.7 | +0.0078 | **−0.0063** | 1.057 · 1.093 | −0.59 (−1.40 to +0.21) |
| Top-end rescale (slope +0.15) | +0.0005 | +0.0001 | 1.000 · 1.037 | −0.19 (−0.76 to +0.39) |
| Old/v2 mix + rescale | +0.0078 | **−0.0066** | 1.044 · 1.055 | −0.49 (−1.61 to +0.66) |
| **Mix 0.9/0.1 + rescale (slope +0.10, re-chosen under this mix)** | **+0.0003** | **+0.0025** | **0.995 · 1.031** | **+0.11 (−0.48 to +0.69)** |

No other position changes in any candidate. The last candidate combines the two that passed alone; it was added after the old/v2 combination failed, so it is the fifth look at 2026/27.

**Verdict: kept** (mix 0.9 v2 + 0.1 per-90 for forwards, forwards' v2 rescale 0.137 + 0.943x + 0.10 × max(0, x − 3.514)). Both seasons' replays are positive (2025/26 +0.14, 2026/27 +0.07), the ranking doesn't get worse anywhere, and this season's top-50 forwards go from 1.07 to 1.03 of their prediction.

**Local precompute** (today's data, compared with the live files): v2 `ok`; Haaland 6.20 → 6.68, Thiago 4.28 → 4.64, Havertz 3.89 → 4.14; top-20 overlap GK 20, DEF 20, MID 19, FWD 19; forwards in the overall top 50: 6 → 7. `data/` restored.

# Phase 2, item 7: the season before last as extra history

**What was tried** (`analysis/exp_history.py`; 2023/24 when testing 2025/26, 2024/25 for this season): the season before last in the team-rating prior (its team matches fitted with last season's at weight w), in the player shares and rates (weight 0.5 × w, so below last season's 0.5), and in the minutes models' training rows. The minutes model only used last season as a feature (start rate), so adding the season before last to its training meant adding last season's rows too (weight 0.5), tested as its own step. The defensive-contribution rate is untouched (those seasons have no column). Baseline = phase2 after item 6; a control run of the baseline through the same code gives exactly 0 in every cell.

**Production-mix ranking (active players), weight chosen on 2025/26:**

| Setting | 2025/26 All | 2026/27 GK | DEF | MID | FWD | All |
|---|---|---|---|---|---|---|
| Current (baseline) | 0.4831 | 0.2847 | 0.4136 | 0.5394 | 0.5761 | 0.4535 |
| Minutes trained on last season's rows too | 0.4834 | 0.2835 | 0.4171 | **0.5363** | 0.5743 | 0.4528 |
| + season before last, w = 0.25 | 0.4839 | 0.2836 | 0.4177 | 0.5353 | 0.5717 | 0.4521 |
| + season before last, w = 0.5 | 0.4845 | 0.2803 | 0.4173 | 0.5346 | 0.5724 | 0.4512 |
| **+ season before last, w = 0.75 (chosen)** | **0.4851** | 0.2775 | 0.4169 | **0.5343** | 0.5698 | 0.4496 |
| Priors only (no minutes change), w = 0.75 (chosen) | 0.4839 | 0.2843 | **0.4116** | 0.5393 | 0.5771 | 0.4530 |

- **Chosen setting (w = 0.75, everything):** 2025/26 +0.0020 (−0.0005 to +0.0044); 2026/27 midfielders −0.0052 (−0.0101 to −0.0009), goalkeepers −0.0073, forwards −0.0063 (not significant).
- **Minutes trained on last season's rows alone:** 2026/27 midfielders −0.0032 (−0.0066 to −0.0004).
- **Priors only:** defenders worse in both seasons (−0.0008, −0.0020).

More history helps 2025/26 slightly and hurts this season: last season's and older minutes patterns describe a different set of squads, and the priors pull this season's ratings and shares towards players' past roles.

**Verdict: not kept.** Every setting fails "no position worse" this season, so the replay wasn't run. The code was removed from `fpl_model_v2.py` after commit b7eab37 ("Phase 2 item 7: season before last as history (tried)"); `analysis/exp_history.py` needs that commit's model to re-run.

# Phase 2 summary (items 1–7)

| | Kept | Dropped |
|---|---|---|
| 1 | Season replay as the guardrail | |
| 2 | Lean minutes features (zero streak, returning, last-match minutes, sub share) | Congestion, European weeks, team churn |
| 2b | Midfield mix 0.4 old / 0.6 v2; FPL-news return dates (live only) | |
| 3 | Goalkeeper mix 0.9 v2 / 0.1 per-90 | Clean-sheet fixes (shrinkage, memory, negative binomial, Dixon-Coles), saves from shots on target |
| 4 | | Defensive-contribution count model (better calibrated, replay −1.15) |
| 5 | | BPS-based bonus (better bonus, ranking and replay worse) |
| 6 | Forwards' mix 0.9 v2 / 0.1 per-90 and top-end slope | Old/v2 mix for forwards; penalties (no data) |
| 7 | | Season before last as history |

**Phase start vs now** (same tests, same starts):

| | 2025/26 | 2026/27 |
|---|---|---|
| Replay, app points per GW | 58.91 → 60.49 (+1.58, +0.31 to +2.70) | 53.82 → 57.47 (+3.65, +1.73 to +5.27) |
| Ranking GK | 0.360 → 0.375 | 0.277 → 0.285 |
| Ranking DEF | 0.429 → 0.462 | 0.389 → 0.414 |
| Ranking MID | 0.503 → 0.533 | 0.513 → 0.539 |
| Ranking FWD | 0.522 → 0.563 | 0.505 → 0.576 |
| Ranking all | 0.454 → 0.483 | 0.421 → 0.454 |

Both seasons together: replay +2.41 points per GW (+1.27 to +3.50), better in 18 of 20 start × variant cells. Most of it came from the minutes model (item 2); the mixes (2b, 3, 6) added small, consistent gains.

# Wrap-up before Phase 3: model-related results

## January window and new arrivals (`analysis/exp_movers.py`)

- **Attribution:** FPL's per-match history has no club column, but every loader credits each match to the side the player was on (fixture + home/away for this season, that week's club in the vaastav seasons). A synthetic move (A, then C) keeps the first match with A (`tests/test_transfers_dgw.py`).
- **New arrivals with no Premier League history** had no row in the player rates, and `predict_gw` filled their xG/xA shares and bonus/card rates with 0: no goals, assists or bonus until they had played. They now get the position prior share and the position median of the other rates. Ranking unchanged (they aren't "active"); replay +0.19 points per GW (+0.06 to +0.33), all of it this season (+0.48, better in 7 of 8 cells). **Kept.**
- **Mover adjustment** (for a player's first 3 matches at a new club, shares and minutes chances pulled halfway, then less, towards the position average): forwards 2025/26 −0.0017 (−0.0036 to −0.0001), replay −0.09 (−0.20 to 0.00), 0 of 12 cells better in 2025/26. **Removed.** 15 movers in 2025/26 (Semenyo, Eze, Brennan Johnson, ...) and 5 this season would have been affected.

## Multi-week accuracy (`analysis/exp_horizon.py`)

Data cut at GW k's deadline (no later matches, no FPL news), v2 projecting GW k .. k+7 through the live path; within-position rank correlation of active players, averaged over starts (2025/26: 10 starts, GW4–31; 2026/27: GW4–8).

| Week | 2025/26 v2 | 2025/26 week-1 carried forward | 2026/27 v2 | 2026/27 week-1 carried forward | Predicted / actual (2025/26 · 2026/27) |
|---|---|---|---|---|---|
| 1 | 0.467 | 0.467 | 0.449 | 0.449 | 1.02 · 1.00 |
| 2 | 0.416 | 0.352 | 0.398 | 0.395 | 1.05 · 1.03 |
| 3 | 0.402 | 0.389 | 0.379 | 0.366 | 1.06 · 1.06 |
| 4 | 0.349 | 0.320 | 0.354 | 0.347 | 1.10 · 1.06 |
| 5 | 0.318 | 0.266 | 0.299 | 0.312 | 1.09 · 1.05 |
| 6 | 0.347 | 0.295 | 0.294 | 0.276 | 1.09 · 1.07 |
| 7 | 0.322 | 0.315 | 0.320 | 0.324 | 1.12 · 1.06 |
| 8 | 0.295 | 0.284 | 0.341 | 0.335 | 1.13 · 1.06 |

- Ranking falls from about 0.46 in week 1 to about 0.35 by week 4 and 0.30–0.34 by week 8.
- v2's fixture-by-fixture weeks beat carrying week 1 forward, clearly in 2025/26 and slightly this season.
- The 5-week sum the transfer planner uses ranks at 0.488 (2025/26) and 0.495 (2026/27), above week 1 alone (carrying week 1 forward: 0.467 and 0.488).
- Later weeks run 5–13% high (injuries and rotation that can't be foreseen), so the 5-GW gains slightly favoured far-off weeks; fixed by a scale per week ahead (below). The chip planner doesn't use these weeks: it scales next GW's xPts by each later fixture's difficulty.
- The GW+4 projection is now saved in each weekly snapshot and scored when that GW finishes (tracking rows with horizon 4, compared with these week-4 averages: GK 0.23, DEF 0.35, MID 0.39, FWD 0.43).

## Scale per week ahead (`analysis/exp_horizon_scale.py`)

The same backtest rows, put on production's scale (v2's per-position rescale, active players). One
scale per week ahead, chosen on 2025/26 so predicted / actual is 1.00, applied to the `proj_gw`
columns in precompute (`fpl_model_v2.HORIZON_SCALE`):

| Week ahead | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| Scale | 0.972 | 0.967 | 0.931 | 0.938 | 0.936 | 0.912 | 0.903 |
| 2025/26 predicted / actual, before → after | 1.029 → 1.000 | 1.034 → 1.000 | 1.074 → 1.000 | 1.066 → 1.000 | 1.069 → 1.000 | 1.097 → 1.000 | 1.108 → 1.000 |
| 2026/27 predicted / actual, before → after | 1.011 → 0.983 | 1.041 → 1.006 | 1.035 → 0.964 | 1.033 → 0.969 | 1.048 → 0.981 | 1.042 → 0.951 | 1.045 → 0.943 |

- Week 1 (GW+1) is untouched: 1.003 (2025/26), 0.979 (2026/27).
- This season's mean distance from 1.00 over weeks 2–8: 0.036 → 0.031 (closer, but mixed by week: weeks 3, 6 and 7 closer, week 2 slightly further, weeks 4, 5 and 8 overshoot below 1). This season's later weeks run less high than 2025/26's.
- 5-week-sum ranking: 0.4883 → 0.4884 (2025/26), 0.4951 → 0.4952 (2026/27).
- **Kept** (this season closer to 1.00 on average, 5-week ranking not lower). In a local precompute the next 8 GWs' totals go from rising (879, 895, 904, 935, 923, 934, 932, 937) to level (881, 870, 876, 871, 867, 876, 850, 847).
- **Chip plan: unchanged when this was written.** The chip planner then scaled next GW's xPts by each later fixture's difficulty, so the scale changed the Transfer Planner's 5-GW gains only. Since Phase 3 (`00f41c0`, 17 Dec) it uses the `proj_gw` weeks: `chip_planner.project_gw_points` takes `proj_gw{n}` when the data has it, the difficulty scaling only as a fallback, so the scale now reaches the chip plan too.
- The GW+4 tracking reference (a within-position ranking) doesn't move with a constant scale; its predicted / actual should now sit near 1.00.

## Season Tracker range

"Starting XI xPts 56.2, likely 39–73" came from a normal approximation of the XI's total (each player's 10th–90th percentile spread, variances added, captain doubled), not from adding lows and highs. FPL points are skewed, so it is now simulated (`transfer_maths.xi_total_range`): each player's points drawn from a split normal around his expected points with his own low and high setting the two sides, the XI summed with the captain doubled, 20,000 times; the range is the 10th–90th percentile of the total (players independent). Today: 56.2, likely 48–82.

# Phase 2, item 8: fixture congestion and rotation (all competitions)

**Source:** ESPN's public site API, no key (`all_comps.py`): each competition's fixtures by month (`.../soccer/<competition>/scoreboard?dates=YYYYMM`) for the Champions League, Europa League, Conference League, FA Cup and League Cup, past and upcoming (cup ties appear once drawn; an empty month is fine). About 100 requests for both seasons, cached in `analysis/cache/espn__*.json` (finished months for good, the rest for 12 hours), with delays and retries; failures fall back to Premier League matches only. ESPN's club names are mapped to FPL's; every Premier League club was matched in both seasons, and the European clubs found match the old hard-coded lists exactly. Not used: API-Football (no key set locally; free plan's request cap and season limits), football-data.org (free tier lacks the Europa/Conference Leagues and domestic cups), FBref (blocks scripts, 403).

**Features** (`fpl_model_v2.congestion_features`, from each club's full schedule): days of rest before and after the match (an unknown next date counts as a normal week), club matches in the previous 7 and 10 days, a European or cup game within 3 days either side, and the club's rotation after a midweek game (share of starters changed in its earlier league matches that followed a cup or European game within 4 days, shrunk to 0.3) times whether this match follows one, and that times the player's recent start rate. The hard-coded `EUROPE` club lists were removed; `in_europe` now comes from the fixtures.

**Start and 60-minute accuracy** (walk-forward, squad players: minutes in their last 6 matches):

| Season | Matches | Rows | Start Brier current → new | Start log loss current → new | 60-min log loss current → new |
|---|---|---|---|---|---|
| 2025/26 | all | 14,478 | 0.1383 → 0.1385 | 0.4387 → 0.4393 | 0.4509 → 0.4515 |
| 2025/26 | congested (festive or ≤3 days' rest next to Europe/cup) | 3,188 | 0.1473 → 0.1473 | 0.4624 → 0.4629 | 0.4737 → 0.4740 |
| 2025/26 | festive (20 Dec – 6 Jan) | 1,695 | 0.1417 → 0.1416 | 0.4502 → 0.4498 | 0.4730 → 0.4726 |
| 2025/26 | ≤3 days' rest next to Europe/cup | 1,569 | 0.1525 → 0.1527 | 0.4735 → 0.4749 | 0.4714 → 0.4727 |
| 2026/27 | all | 5,012 | 0.1322 → 0.1323 | 0.4245 → 0.4251 | 0.4467 → 0.4462 |
| 2026/27 | congested (no festive matches yet) | 1,004 | 0.1224 → 0.1226 | 0.4037 → 0.4043 | 0.4174 → 0.4184 |

Subsets (rest and match counts only; cup/European game and rotation only) were no better (2025/26 start log loss on congested matches 0.4629 and 0.4623 vs 0.4624).

**Ranking test** (production mix, paired vs phase2 with the wrap-up; control run reproduces the baseline exactly apart from one player's duplicate rows):

| Position | 2025/26 | 2026/27 |
|---|---|---|
| GK | **−0.0041 (−0.0094 to −0.0003)** | +0.0067 (−0.0016 to +0.0156) |
| DEF | +0.0002 | +0.0004 |
| MID | +0.0003 | +0.0014 |
| FWD | +0.0005 | **−0.0025 (−0.0050 to −0.0001)** |
| All | −0.0008 | +0.0015 |

**Replay:** −0.46 points per GW (−1.06 to +0.14); 2025/26 −0.91 (−1.46 to −0.36), 2026/27 +0.20 (−0.83 to +1.30).

**Verdict: not kept.** Even with every competition's dates the minutes model predicts starts no better than from recent starts and minutes (which already reflect a club's rotation habits), and two positions get worse. Production keeps `MIN_FEATURES_LEAN`; the congestion features are only computed when `attach_all_comps` is called (analysis), so precompute doesn't call ESPN. `all_comps.py` stays for later use.

**Start chances in the app (kept either way):** precompute writes `start_gw{N}` for the next 8 GWs (the minutes model's chance of starting, the higher of two games in a double, empty in a blank). The app shows "Starts 85% ⓘ" on My Squad's lineup tiles and bench, the captain picks, the Bench Boost card and the Transfer Planner's in and out cards; the label is hidden until the data files have the columns. In a local run: Haaland 93%, De Cuyper 91%, Tavernier 83%.

# Phase 2 summary, updated after the wrap-up and item 8

| | Kept | Dropped |
|---|---|---|
| Wrap-up | New arrivals get position priors (replay +0.19); a scale per week ahead for weeks 2–8; start chances shown | Mover adjustment for club changes |
| 8 | | All-competition congestion features |

Phase start → now (same tests and starts; "now" includes the wrap-up): replay 56.87 → 59.47 points per GW, **+2.59 (+1.39 to +3.75)**, better in 18 of 20 cells (2025/26 58.91 → 60.48, 2026/27 53.82 → 57.94). Ranking unchanged by the wrap-up (all positions 0.483 on 2025/26, 0.454 on 2026/27, as in the summary above).

## Starting XI range, fixed (`transfer_maths.xi_total_draws`, `analysis/exp_xi_range.py`)

- **Cause of the off-centre range** ("56.2, likely 48–82", middle 65): each player's simulated points came from a split normal centred on his expected points, but a split normal with a wider upper side averages above its centre (by 0.80 × the difference between the two spreads, plus the floor at −1), so the XI's simulated total averaged about 9 points too high.
- **Fix:** each player's draws are shifted to average his expected points, so the simulated total averages the XI's expected total exactly (the skew stays: the median sits a little below the mean).
- **Coverage on past gameweeks** (the replay's app XIs, every start, no chips; actual XI total with the captain doubled, no autosubs): centred, the range held 66.7% (2025/26, 150 XI-GWs) and 63.9% (2026/27, 36) of actual totals, too narrow on both sides (players drawn independently miss teammates' points moving together: shared clean sheets, goals and assists). A spread factor of 1.25, chosen on 2025/26, gives **80.0% (2025/26) and 77.8% (2026/27)**, 79.6% overall (11.8% below, 8.6% above).
- **Today:** 56.2, likely 35–78.

## Chip planner on v2's weekly projections (`chip_planner.py`, `analysis/exp_fh_shrink.py`)

- **Projections:** each GW now uses `proj_gw{n}` (v2 fixture by fixture, returning players' chance of playing, doubles summed, blanks 0, the week scale). Scaling next-GW xPts by fixture difficulty is kept only as a fallback when a week's column is missing or empty.
- **Free Hit picker:** the greedy best-XI could paint itself into a corner and pick only 10 players (it did in GW17, which showed +0.0). With a budget or club cap it now solves the XI exactly (PuLP); the greedy version is the fallback if PuLP is missing.
- **Free Hit halving: no longer needed.** On past gameweeks (the replay's app squads, every start, no chips; Free Hit = exact best XI within the squad's value + bank minus the bench reserve, 3 per club, captains on both sides) actual / predicted gain is 1.03 (95% interval 0.71 to 1.32) over 186 XI-GWs: 1.17 on 2025/26 (150), 0.25 on 2026/27 (36, interval −0.64 to 0.99). The halving (0.5) sits outside the interval, so `_FH_SHRINK = 1.0`. This season's sample is small: worth re-checking with the monthly re-tune.
- **Bench Boost card:** the "Starts" labels use the week Bench Boost is planned, with that week's bench (e.g. "Bench in GW17: Raya 95%, Konsa 41%, Kostoulas 70%, Van Hecke 53%").
- **Your GW16–19 plan** (team 5558831):

| | Free Hit | Bench Boost | Triple Captain | Total |
|---|---|---|---|---|
| Before (difficulty scaling, greedy Free Hit, halved), committed data files | GW17 +4.4 | GW19 +10.0 | GW18 +6.6 (Haaland v Everton) | 21.0 |
| After (weekly projections, exact Free Hit, no halving), committed data files | GW19 +11.1 | GW17 +10.9 | GW16 +6.2 (Haaland v Hull) | 28.2 |
| After, on freshly generated data (week scale, start chances) | GW19 +10.3 | GW17 +10.6 | GW16 +6.7 (Haaland v Hull) | 27.6 |

  Per-GW gains after (fresh data): Free Hit +5.8 / +7.4 / +5.9 / +10.3, Bench Boost +9.7 / +10.6 / +10.5 / +10.7, Triple Captain +6.7 / +5.8 / +5.9 / +5.8 for GW16–19. Bench Boost GW17 and GW19 are within 0.1, so the plan gives GW19 to the Free Hit, where it gains most. Rough planning numbers: re-check each week.

# Phase 3: season start and new signings (audit #21, 2026-12-18)

- **Players with no match history** (pre-season, January signings before their first match) were dropped by the old model's feature builder, so v2's position priors never reached the app. They now stay in (`has_history` False, old-model points 0) and their next-GW number is **v2 alone**: the old model and per-90 know nothing about them, so the per-position mix would only dilute v2's prior.
- **Season start** (no history at all): `train_models` returns no models instead of crashing; v2 runs on last season's priors. Its minutes models train on this season's rounds 2+, which don't exist at the GW1 and GW2 deadlines (production already failed over to the backup model there). Until 200 training rows exist, `_LastSeasonRate` stands in: chance of starting = last season's start rate, appearing +0.10, 60 minutes x 0.85.
- **Not backtested:** the walk-forward starts at GW4, and every player in it has history. Existing projections are unchanged: a precompute run on main and on this branch with the same inputs gives identical values for all 683 players (only the new `has_history` column differs), so the ranking test and replay don't apply.
- Tests: `tests/test_precompute_e2e.py` (a pre-season run writes valid files with model v2 "ok"; a January signing appears with v2's prior).

# Phase 3: per-90 share and the fixture count (audit #11, 2026-12-18)

The next-GW mix's per-90 part (10% for GK/DEF/FWD) is a per-match rate but was used once whatever the fixtures: a player with no fixture next GW still projected 0.2–0.4 points, and in a double it was counted once. It is now multiplied by the player's fixtures next GW (`n_fixtures` from the old model's feature builder: 0 blank, 2 double). Script: `analysis/exp_ppg90_fixtures.py` (baseline = the current production mix on the current v2 walk-forward, reproduced exactly; candidate = per-90 x fixtures).

- **Blanks** can't be judged on the backtest (no row for a player without a fixture; the replay already scores him 0). The change makes the live number match: a blanking player projects 0 (end-to-end test).
- **Doubles** (2025/26: 415 player-rounds; 2026/27: none yet). Ranking test, paired candidate − baseline:

  | Position | 2025/26 (95% interval) | 2026/27 |
  |---|---|---|
  | GK | 0.00000 | 0.00000 |
  | DEF | −0.00011 (−0.00038 to +0.00010) | 0.00000 |
  | MID | 0.00000 (no per-90 share) | 0.00000 |
  | FWD | −0.00059 (−0.00146 to +0.00004) | 0.00000 |
  | All | −0.00018 (−0.00041 to −0.00000) | 0.00000 |

  No position is significantly worse (every position's interval includes 0).
- **Replay** (app strategy, 20 start × variant cells): −0.035 points per GW (−0.31 to +0.17); 2025/26 −0.06 (−0.52 to +0.28), 2026/27 0.00 (identical; no doubles); 6 cells better, 10 identical.
- **Kept**: it passes both tests, and it is right for blanks, which the backtest can't see. It gains nothing measurable in doubles (point estimates slightly negative, within noise). Re-check when this season's doubles (GW32, 35, 36) have been played.

# Overnight: the multi-week planner vs the one-week rule (`analysis/exp_planner_replay.py`, 2026-12-18)

A paired season replay of transfer decisions. Both strategies run `season_replay.replay` on the same
data and the same next-GW predictions (the app's mix), with the same chip rules; only next GW's
transfers differ:

- **base**: the replay's one-week marginal rule (an extra free transfer if it adds ≥ 1 predicted
  point, a −4 hit if ≥ 5).
- **planner**: `planner.roll_or_use` (6 GWs, transfers only: the replay's chip rules play the chips
  for both) on honest projections made as of each GW (`analysis/exp_planner_horizon.py`: v2
  walk-forward with data cut at that GW's deadline, week 1 = the replay's own prediction, later weeks
  v2 rescaled × the scale per week ahead). Its horizon stops at the replay's last GW (2026/27 ends at
  GW15: a first run without that cut planned for weeks the replay never scores and lost 2.5–3.7
  points per GW there).

Standard starts (2025/26: GW4, 8, …, 24 to GW38; 2026/27: GW4, 6, 8, 10 to GW15), chips on and off,
20 cells; difference planner − base in points per GW, bootstrap 95% interval over cells. The replay's
free-transfer rule was corrected first (it added +1 in Wildcard / Free Hit weeks), so the base here
(58.50) isn't comparable with earlier sections' numbers.

| Free transfers left at the end worth | All cells | 2025/26 chips | 2025/26 no chips | 2026/27 chips | 2026/27 no chips |
|---|---|---|---|---|---|
| 0 pts | +0.20 (−0.94 to +1.31) | +2.60 | +0.03 | −1.53 | −1.44 |
| **1 pt** | **+0.48 (−0.63 to +1.59)**, 10/20 better | +2.19 (+0.26 to +3.83) | −0.77 (−1.57 to +0.23) | +0.03 | +0.22 |
| 2 pts | −0.15 (−1.61 to +1.21) | +2.86 | +0.69 | −3.77 | −2.29 |

- **Kept, with `FT_END_VALUE` = 1**: the planner's calls don't make the replay worse (+0.48 points
  per GW, interval includes 0). The gain comes with chips on (+1.33, −0.45 to +2.99 over both
  seasons); without chips it is −0.38 (−1.46 to +0.88), within noise. 2 points hoards free
  transfers and loses in the short 2026/27 runs.
- Caveats: three replays ran side by side, so some solves stopped at the 6 s time limit (logged)
  and took the best plan found, which makes the planner's runs slightly noisy; the replay's chip
  rules are its own fixed thresholds, so this measures the planner's transfer calls, not its chip
  timing (chips use chip_planner's weeks in the app).
- Cells: `analysis/out/exp_planner_replay_{0,1,2}_{season}.csv`.

## Re-run after the 0.2-point gap (2026-12-18, Part 2 items 1–3)

Same starts, data and chip variants; the planner now stops each solve within 0.2 points of its best
plan (was 0.5%, ~2 points) and calls it close from the solver's bound; budget as one row per week.
One solve in the three replays hit the time limit (now 20 s; 0 pts run). The one-week rule's cells are identical to the run above.

| Free transfers left at the end worth | All cells | 2025/26 chips | 2025/26 no chips | 2026/27 chips | 2026/27 no chips |
|---|---|---|---|---|---|
| 0 pts | +0.13 (−1.02 to +1.27) | +2.97 | −0.28 | −1.74 | −1.68 |
| **1 pt** | **+0.33 (−0.76 to +1.44)**, 10/20 better | +1.84 (+0.03 to +3.56) | −0.03 | −0.29 | −0.77 |
| 2 pts | +0.08 (−1.30 to +1.37) | +2.62 | +0.64 | −2.93 | −1.57 |

- With chips +0.99 (−0.90 to +2.62), without −0.32 (−1.52 to +0.93).
- New planner − old planner, cell by cell, 1 pt: −0.14 (−0.71 to +0.41); 9 of 20 cells identical,
  5 better, 6 worse. 0 pts: −0.07; 2 pts: +0.22. Within noise: a nearer-exact plan changes some
  transfers, and one changed transfer moves the rest of a replay.
- **Kept:** the planner's calls (still ahead of the one-week rule) and 1 point per free transfer left
  (still the best of 0 / 1 / 2).
- Run time: three replays side by side, ~38 min (2025/26 21–33 min, 2026/27 4–5 min).
- Roll vs use precision (`analysis/exp_planner_gap.py`, 20 of this replay's planner inputs): the call
  matches a fully optimal solve in 20/20 at 0.5% and at 0.2 points, but 0.5% got the use − roll margin
  wrong by up to 0.84 points (0.2: 0.00). Seconds per case (both plans): 0.5% 2.2, 0.2 points 3.3,
  optimal 3.4 (`analysis/out/exp_planner_gap.csv`).

## Margin for hits (2026-12-18; re-run on the committed planner, Phase 3 item 5)

A plan with a hit next GW must beat the best plan without one (using a free transfer, or rolling)
by `planner.HIT_MARGIN` points over the horizon; below that the call takes the best plan without a
hit. Same replay, starts and chip variants, 1 pt per free transfer left; margins 0 / 2 / 4 / 6
(`exp_planner_replay.py 1 --margin m`, cells `analysis/out/exp_planner_margin_{m}_{season}.csv`), on
the committed planner (fast solves first, solved again to 0.2 points when the bounds can't settle
the call; commit `6eb3ee1`). The first run used an earlier draft of that logic: margin 0 came out
identical, margin 2 moved from +0.37 to +0.34. Every GW of all four runs had a plan (the script now
counts GWs without one: a solver out of memory gives none, which stopped an earlier attempt).

| Margin | Planner − one-week rule | Better cells | With chips | Without chips | vs margin 0, cell by cell |
|---|---|---|---|---|---|
| 0 | +0.37 (−0.72 to +1.47) | 11/20 | +0.98 | −0.24 | |
| **2** | **+0.34 (−1.00 to +1.59)** | 10/20 | +0.81 | −0.12 | −0.03 (−0.75 to +0.63) |
| 4 | +0.23 (−0.99 to +1.36) | 12/20 | +0.47 | −0.01 | −0.15 (−0.81 to +0.49) |
| 6 | +0.20 (−1.06 to +1.37) | 12/20 | +0.29 | +0.12 | −0.17 (−0.94 to +0.61) |

- **None clearly helps or hurts.** A margin gains without chips (+0.12 to +0.36 per GW vs 0) and
  loses with them (−0.18 to −0.70: a hit that sets up a chip week pays), and every interval
  includes 0.
- **Kept 2** (the re-run doesn't clearly prefer another value): within 0.03 of no margin, and it
  turns down the closest hits, as on team 5558831 (a −4 hit plan 0.4 points above the free
  transfer). 4 and 6 cost a little more.
- Run time: four replays side by side, 2025/26 35–45 min each, 2026/27 5–6 min.

# Chip timing: the app's chip logic vs fixed rules (`analysis/exp_chip_timing.py`, Phase 3 item 2)

Both strategies make their transfers with the planner (hit margin 2, 1 pt per free transfer left)
on the same honest projections; they differ only in chips:

- **fixed**: the season replay's thresholds (Wildcard / Free Hit when the one-week squad gain is
  8 / 10+, Bench Boost / Triple Captain when predicted bench / captain points are 9 / 7+, each forced
  near the half's end).
- **app**: what the app does: `chip_planner.plan_chips` schedules the Free Hit, Bench Boost and
  Triple Captain, `planner.plan_team` plays or holds each in its week (the Wildcard next GW or in its
  later week) together with the transfers; the replay plays the chip the called plan plays next GW.

Chips on, the 10 standard starts. The replay's last GW is every strategy's chip deadline (2026/27
stops at GW15 before the half ends at GW19; otherwise a strategy that keeps chips for later loses
them uncounted, which first made the app look 2.7 pts/GW worse there). The Free Hit plays the
replay's own best one-week squad in both. Every GW had a plan.

| | app − fixed, per GW | 2025/26 (6 starts) | 2026/27 (4 starts) |
|---|---|---|---|
| first run | −0.05 (−2.01 to +1.76), 5/10 better | +1.74 | −2.72 |
| **after the Wildcard fix** | **+0.71 (−0.80 to +2.42)**, 5/10 better | +0.59 | +0.88 |

- The first run found a bug: a Wildcard expiring inside the planned weeks counted +8 for keeping,
  so the plan kept it until its week went to another chip and it expired unplayed (2026/27 start GW8
  lost its Wildcard: −6.6 pts/GW). Fixed (`3c990f6`): it now counts 0, like every other chip.
  Fixed vs old logic: +0.75 (−1.38 to +3.10), 5 of 10 starts identical.
- **The app's chip logic doesn't do worse than the fixed rules** (+0.71, interval includes 0), so
  no fallback. It isn't clearly better either.
- Planner time in the replay: 8.6 s a GW (2025/26, chips included; max 40 s), 7.1 s (2026/27).
- Both strategies play the Bench Boost in the first week of most starts: the replay starts each one
  from a fresh £100m squad whose bench is strong. That favours neither.
- Cells: `analysis/out/exp_chip_timing_{app,fixed}_{season}.csv` (with the chips each start played).

**Offline: the planner placing every chip freely** (`exp_chip_timing.py free`: no chip_planner
schedule, any chip in any week of the horizon, 60 s per solve), same starts and deadline:

| per GW | all 10 starts | 2025/26 | 2026/27 |
|---|---|---|---|
| free − app | +0.48 (−2.01 to +2.36), 6/10 better | +1.60 | −1.19 |
| free − fixed | +1.19 (−0.65 to +3.06), 7/10 better | +2.18 | −0.30 |

- **Not clearly better than the app's chip logic** (the interval spans −2 to +2.4), and it needs
  43.5 s of solving per GW in 2025/26 (max 183 s) and 79 s in 2026/27, against the app's 7–9 s.
  Not wired in (it would make the Transfer Planner several times slower). PLAN.md Later.
- Cells: `analysis/out/exp_chip_timing_free_{season}.csv`.

# Overnight: price watch (`analysis/exp_price_watch.py`, 2026-12-18) — not shown

- **FPL's own field:** bootstrap now has `price_change_percent` (progress towards a change),
  `price_change_projections` (the next 3 nights, each with a likelihood from about −5 to +3),
  `price_change_hourly_rate` and `price_change_locked_until`. The data files never saved them, so
  they can't be backtested from git history. One night as a sanity check (cached bootstrap of
  17 Dec 04:05 vs the 18 Dec data): both of the night's changes (falls) had likelihood ≤ −4, and
  2 of the 6 players at ≤ −4 fell; no rises that night. Too small to judge.
- **Our estimate from the saved data** (427 snapshots, 203 change nights, 2026-03 to 2026-12; 322
  rises, 986 falls): net transfers since the previous night's snapshot relative to ownership, and
  net transfers since the player's last change.

  | Signal | Strongest 50 rise calls | 200 | 400 |
  |---|---|---|---|
  | flow / ownership | 6% precision, 1% recall | 8%, 5% | 7%, 8% |
  | net since last change | 36%, 6% | 24%, 15% | 21%, 26% |

  Falls are worse (at most 18% precision). No threshold reaches 70% precision on the first 60% of
  nights. The snapshots are too irregular (several runs a day, none at a fixed time before the
  change) and the data has only the GW's cumulative transfers.
- **Not shown** (the brief's bar is about 70% precision). Suggested: save FPL's
  `price_change_percent` and the first projection's likelihood in the data files for a few weeks,
  then backtest that (Decisions for Advait). Cells: `analysis/out/exp_price_watch*.csv`.

# The odds path from The Odds API: match result only, next 1–2 GWs (`analysis/exp_odds_path.py`, 2026-12-21)

The AI news step (item 5) gets odds from The Odds API when football-data lacks the next GW: the match result only (one market, so 1 credit a call), for every match it lists (usually the next two GWs), blended at the tested 75%. Checked against no odds and the tested blend (match result + over/under, 75%) before keeping it.

- **Set-up:** football-data's history (market averages, a day before each match) for both odds versions; the new path uses the match result alone (`no_margin` + `market_lambdas` without over/under), on the same matches. Next GW: the two-season walk-forward (`backtest.run_v2`), each version through the app's production mix with v2's rescale refitted on 2025/26, ranked per GW × position cell. Two weeks ahead: `exp_horizon`'s cut data, GW k+1 made as of GW k (odds a little fresher than the API would have a week ahead), raw v2 ranked per start × position. Paired bootstrap 95% intervals.

**Ranking (active players; mean rank correlation, then new − none and new − blend):**

| Test | Season | Position | None | Blend | New | New − none | New − blend |
|---|---|---|---|---|---|---|---|
| Next GW | 2025/26 | GK | 0.3807 | 0.3751 | 0.3741 | −0.0066 (−0.0227 to +0.0098) | −0.0010 (−0.0081 to +0.0065) |
| | | DEF | 0.4545 | 0.4616 | 0.4619 | +0.0074 (+0.0037 to +0.0108) | +0.0003 |
| | | MID | 0.5324 | 0.5329 | 0.5337 | +0.0013 (+0.0003 to +0.0022) | +0.0008 (+0.0003 to +0.0014) |
| | | FWD | 0.5639 | 0.5627 | 0.5659 | +0.0020 | +0.0033 (+0.0014 to +0.0053) |
| | | All | 0.4829 | 0.4831 | 0.4839 | +0.0010 | +0.0008 |
| Next GW | 2026/27 | GK | 0.2753 | 0.2847 | 0.2831 | +0.0078 | −0.0016 (−0.0195 to +0.0155) |
| | | DEF | 0.4208 | 0.4136 | 0.4136 | −0.0072 (−0.0184 to +0.0018) | +0.0000 |
| | | MID | 0.5409 | 0.5394 | 0.5401 | −0.0009 (−0.0020 to +0.0002) | +0.0006 |
| | | FWD | 0.5690 | 0.5759 | 0.5777 | +0.0087 (+0.0007 to +0.0163) | +0.0017 |
| | | All | 0.4515 | 0.4534 | 0.4536 | +0.0021 | +0.0002 |
| 2 weeks ahead | 2025/26 | All (GK, DEF, MID, FWD) | 0.4157 | 0.4229 | 0.4235 | +0.0078 (FWD −0.0031) | +0.0006 (DEF −0.0005) |
| 2 weeks ahead | 2026/27 | All | 0.3978 | 0.4023 | 0.4093 | +0.0114 (+0.0028 to +0.0213) | +0.0070 (+0.0019 to +0.0131) |

- No difference is significantly worse, but a few positions are lower by point estimate (goalkeepers next GW against both, defenders and midfielders 2026/27 against no odds, forwards two weeks ahead against no odds, defenders two weeks ahead against the blend). By the strict reading used before ("priors only" was rejected on −0.0008 and −0.0020), that counts as worse, so the paired replay was run.

**Paired replay** (the app's strategy, season_replay's starts, with and without chips; points per GW; each version with its own rescale):

| Scope | Cells | None | Blend | New | New − none | New − blend |
|---|---|---|---|---|---|---|
| Both seasons | 20 | 56.80 | 58.09 | 58.31 | **+1.51 (+0.01 to +2.90)**, 13/20 | +0.22 (−0.51 to +1.00), 10/20 |
| 2025/26 | 12 | 57.98 | 58.68 | 58.34 | +0.36 (−1.62 to +2.32), 6/12 | −0.34 (−1.27 to +0.52), 5/12 |
| 2026/27 | 8 | 55.02 | 57.19 | 58.27 | +3.25 (+1.66 to +4.74), 7/8 | +1.08 (+0.12 to +2.28), 5/8 |

**Verdict: kept.** Odds from the match result alone rank as well as the tested blend (no position significantly worse, the small dips inside the noise), are level with it in the replay (+0.22 pts/GW, −0.51 to +1.00) and beat no odds (+1.51, +0.01 to +2.90), which is what the app had while football-data lacked the next GW. Two weeks ahead the odds help a little too. Cells: `analysis/out/exp_odds_path.csv`, `exp_odds_path_replay.csv`, `exp_odds_path_replay_cells.csv` (the per-player predictions are left out of git: about 16 MB).

# Finish phase 3: club start chances, keepers, saves (`analysis/exp_finish3_model.py`, 2026-12-24)

Each change alone against today's model (the v2 walk-forward on both seasons with only that change, the production
mix, the two-season ranking test: within-position rank correlation per GW × position cell, paired, bootstrap 95%
intervals); kept only if at least as accurate in both seasons. Change minus today's:

| Change | 2025/26, all | 2026/27, all | Keepers 2025/26 | Keepers 2026/27 | Verdict |
|---|---|---|---|---|---|
| A5-01: a club-match's outfield start chances scaled to 10 | +0.0013 (+0.0002, +0.0024) | +0.0005 (−0.0008, +0.0017) | 0 | 0 | kept |
| A5-02: its keepers' to 1 | +0.0005 (−0.0047, +0.0059) | +0.0020 (−0.0032, +0.0081) | +0.0021 | +0.0080 | kept |
| A5-03: save rate, 6 xG of the keepers' average and last season at W_LAST | +0.0016 (−0.0007, +0.0040) | +0.0026 (−0.0008, +0.0066) | +0.0064 | +0.0106 | kept |
| (6 xG alone, for reference) | +0.0003 | +0.0003 | +0.0014 | +0.0013 | |
| **The three together** | **+0.0027 (−0.0032, +0.0084)** | **+0.0042 (−0.0033, +0.0130)** | +0.0054 | +0.0150 | kept |

- **How the scaling works** (`fpl_model_v2.scale_club_starts`): after the minutes models (and, live, after FPL's
  flags, so a player ruled out is replaced), each club-match's outfield start chances are scaled to sum to 10 and its
  keepers' to 1; scaling up fills to 1 at most and passes the rest on. Each player's chance to play and to play 60
  minutes move by his start chance's factor, since they, not the start chance, decide his points. Midfielders gain
  most (+0.0016, +0.0026, intervals above 0); defenders 2026/27 −0.0009 (−0.0049, +0.0028), within the noise.
- **On the frozen data of 23 Dec** (the data job run twice on the same inputs, `D:\FPL\finish-work\tools\pre_run.py`):
  Fulham's GW17 outfield starters 7.6 → 10.0 (every club 10.0, was 7.6–10.4), Nott'm Forest GW20 10.2 → 10.0;
  Brentford's keepers 0.59 (GW17, Kelleher suspended) and 1.12 (GW18) → 1.0 and 1.0; Valdimarsson's expected saves
  at Arsenal (GW20) 6.34 → 5.29.
- **Suspensions** come from FPL's flags live; the walk-forward data has no flags, so the test measures the scaling
  only. Live, the scaling runs after the flags, so a suspended player's share goes to his club-mates.
- v2's points rescale is refitted on the changed model's 2025/26 walk-forward, as the ranking test does and as
  production's was for today's model.

# Finish phase 3: planner items in the paired season replay (`analysis/exp_finish3_replay.py`, 2026-12-24)

The app's decision logic (chip_planner's schedule + `planner.plan_team`, each week's first moves and chip) with one
planner setting changed, against today's, on the same data, predictions, starts and chip deadlines: 2025/26 from
GW4, 8, 12, 16, 20 and 24 to GW38, 2026/27 from GW4, 6, 8 and 10 to GW15. Three runs at a time; the app's 20 s limit
per solve lifted, as in the 20 Dec decision checks (with it, three base runs stopped 1-4 solves while other jobs
shared the CPU, and every chip's search 174 times in one start), so every run below has **0 time-limit hits** and
every GW a plan. Points per GW, the paired difference over the starts with its bootstrap 95% interval:

| Change | 2025/26 (6 starts): today → new | diff | 2026/27 (4 starts): today → new | diff | Verdict |
|---|---|---|---|---|---|
| A Free Hit week counts its bench (`planner.FH_BENCH`) | 62.73 → 63.23 | **+0.50 (−0.13, +1.27)**, 2/6 better, 3/6 same | 57.93 → 59.25 | **+1.32 (0.00, +2.70)**, 2/4 better, 2/4 same | passed alone; dropped after the together test (below) |
| Every chip gets the placement search (`planner.PLACE_ALL_CHIPS`) | 62.73 → 62.22 | **−0.50 (−2.33, +1.00)**, 3/6 better | 57.93 → 59.11 | +1.18 (−0.50, +4.05), 1/4 better, 2/4 same | dropped |

- **The Free Hit bench term**: the planner's objective counted `BENCH_WEIGHT` × the bench every week but a Free Hit's,
  which biased it against the Free Hit (Later list). Counting its pick's bench the same way (`FH_BENCH`) passed on
  today's model (neither season down), but not together with the changed model (below). Dropped by Advait (24 Dec),
  on the Later list to retest with more 2026/27 starts.

**The changed model in the replay** (today's walk-forward and freshly made planner projections, `--f3 base`,
against the changed model's, `exp_planner_horizon.py --f3 club_outfield+club_keepers+saves6_last`, with v2's rescale
refitted; the 10 starts, 0 time-limit hits; today's model reproduces the base runs above exactly):

| | 2025/26: today → new | diff | 2026/27: today → new | diff |
|---|---|---|---|---|
| The changed model (A5-01/02/03) | 62.73 → 62.71 | −0.02 (−1.72, +1.81), 3/6 better | 57.93 → 57.70 | −0.23 (−1.53, +1.40), 1/4 better |
| The changed model with the Free Hit bench term | 62.73 → 63.21 | +0.48 (−0.86, +2.06), 3/6 better | 57.93 → 57.38 | **−0.55 (−1.08, −0.01)**, 1/4 better |

Per start the changed model moves −3.05 to +3.53 pts/GW (paths split at the first different transfer); the bench
term's own share on it is +0.50 (2025/26, no start worse) and −0.32 (2026/27, one start −2.10).

**Released** (Advait, 24 Dec: the model changes' own test is accuracy, better in both seasons; their replay
differences, −0.02 and −0.23, are well inside its noise): the three model changes, with v2's rescale refitted and
`tracking.TWO_SEASON_AVG` updated (GW-weighted two-season ranking of the released model: keepers 0.352 → 0.360,
defenders 0.449 → 0.450, midfielders 0.535 → 0.536, forwards 0.565 → 0.568; the GW+4 averages were not re-measured).

**Calls before and after on the same inputs** (the data job run on the frozen inputs of 23 Dec with main's code and
with the released code; all 11 pages for 6 teams): no call changes kind; what moves:

| Team | Call | Before | After |
|---|---|---|---|
| 5558831 | roll (Free Hit GW17, Bench Boost GW19) | Free Hit +1.5 over 6 GWs; plan 351.7 | Free Hit +2.8; plan 347.4 |
| 54837 | use, captain Haaland | Vuskovic → De Cuyper, N.Jackson → Barry, Szoboszlai → Barnes; beats rolling by 1.0 | Van Hecke → De Cuyper, Vuskovic → Branthwaite, N.Jackson → Barry; by 0.6 |
| 863740 | use (a close call), captain Haaland | Egan → Silva, +0.5 for using now | Mateta → Calvert-Lewin, −0.1 |
| 6624040 | Wildcard GW17, TC GW18, BB GW19, captain Gibbs-White | 10 changes, +10.1; vice Gabriel | 11 changes, +9.5; vice Branthwaite |
| 2735635 | Wildcard GW17, TC GW18, BB GW19, captain Haaland | 10 changes, +16.0 | 9 changes, +15.1 |
| 8125051 | Wildcard GW17, captain Haaland | 9 changes, +5.2; TC GW18, BB GW19 | 8 changes, +4.5; **BB GW18, TC GW19** |

The header's projected XI: 52.4 → 52.5, 54.7 → 55.6, 53.5 → 54.1, 34.7 → 35.1, 48.3 → 49.3, 49.5 → 49.9. Every
page's projected figures move with the model (661 changed lines over the 66 pages, no page error); "Why this number"
still adds up (Haaland: parts 6.0, blend −0.1, shown 5.9, was 6.1, 0.0, 6.1). A2-06 solved 54837's and 863740's
runner-up plans again precisely ("quoted"); no captain changed.
- **Every chip's placement**: a Free Hit, Bench Boost or Triple Captain that doesn't expire within the plan was offered
  only in chip_planner's week; here every week of the plan is tried, each with its transfers re-solved
  (`planner.with_optional`). 2025/26 goes down (the GW4 start 62.23 → 57.60: one transfer at GW9 split the paths),
  and planning took about 10 times as long (that start 96 minutes against 10; the first, limited run averaged
  ~135 s a GW against ~17 s). Dropped; the code is removed.
- **Triple Captain**: checked against FPL's 2026/27 rules, no mismatch, so no replay (docs/PLAN.md).
