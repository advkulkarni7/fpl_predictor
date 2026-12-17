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

See the "Tier 2" section appended below, if it ran.
