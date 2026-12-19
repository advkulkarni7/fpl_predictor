# Overnight plan, 2026-12-18 (branch `overnight-1218`, from `phase3b`)

Started 04:25 EST. Rules: the overnight brief (no push, no merge, no workflow runs, no settings; one
commit per task; time-boxes; validate with the replay; never commit `data/`). A later session can
resume from the ticks below and the per-task notes.

## Baseline (branch `phase3b` at `a51b69e`)

- Tests: **183 passed** (`.venv\Scripts\python -m pytest -q`, exit 0).
- Pages, Team 5558831, local AppTest, fresh process per page (first load / rerun):

  | Page | First load | Rerun |
  |---|---|---|
  | Home | 5.1 s | 0.8 s |
  | My Squad | 5.4 s | 0.9 s |
  | Fixture Planner | 5.1 s | 0.9 s |
  | Transfer Planner | 5.6 s | 1.0 s |
  | Scout | 5.5 s | 1.0 s |
  | Season Tracker | 11.5 s | 0.9 s |
  | AI Analyst | 5.0 s | 0.8 s |

- Season replay, current production app strategy (one-week thresholds: an extra free transfer if
  it adds ≥ 1 predicted point, a −4 hit only if it adds ≥ 5; fixed chip rules), points per GW
  averaged over the standard starts with and without chips (`analysis/out/exp_ppg90_fixtures_replay.csv`,
  recomputed 2026-12-18 on the current mix): **both seasons 59.28, 2025/26 60.49, 2026/27 57.47**.
  (MODEL_CHECK.md's last summary, before Phase 3, said 59.47 / 60.48 / 57.94 on that day's mix.)

## Tasks

| # | Task | Estimate | Depends on | Done when |
|---|---|---|---|---|
| 1 | Multi-week planner (`planner.py`): transfers, rolls, hits, FT banking, all four chips, hold values, end-of-horizon FT value; wired into Home, Transfer Planner, My Squad; replay-validated | 5 h | phase3b | brute-force tests pass; < 3 s for team 5558831; replay vs one-week strategy reported; pages use one result |
| 2 | Use Chips page | 2 h | 1 | page smoke test; every squad shown legal |
| 3 | Bench order and autosubs | 2 h | 1 (XI) | autosub rules tested by enumeration; expected autosub points in the XI total |
| 4 | Captain picks with ownership | 2 h | — | safe / differential picks on Home and My Squad; ranking tests |
| 5 | Price watch | 2 h | — | backtest precision/recall reported; shown only if ≥ ~70% precision |
| 6 | AI Analyst fixes (audit #20) | 2 h | — | stub-LLM tests for each point |
| F | Finish: full suite, every page, review, `docs/OVERNIGHT_REPORT_1218.md` | 1 h | all | report committed |

Progress:
- [x] Phase 3 step 2 on `phase3b` (6 commits + PLAN.md log), not merged
- [x] 1 Multi-week planner: code, tests and pages committed; replay results in the next commit
- [x] 2 Use Chips page
- [x] 3 Bench order and autosubs
- [x] 4 Captain picks with ownership
- [x] 5 Price watch (backtested; below the bar, not shown)
- [x] 6 AI Analyst fixes
- [x] F Finish and report (`docs/OVERNIGHT_REPORT_1218.md`)

## Design notes

### 1. Multi-week planner

**What:** a new module `planner.py`: one exact multi-period integer programme over a shortlist, in
the style of the multi-period model in sertalpbilal/FPL-Optimization-Tools, solved with **HiGHS**
(`highspy`, new dependency). PuLP's bundled CBC 2.10 hangs on this model from a 3-GW horizon on
(ignores its time limit; bounding the integers and switching off cuts/heuristics/presolve didn't help).

- Horizon: `HORIZON` = 6 GWs. Week 1 points = `expected_pts`, weeks 2+ = `proj_gw{g}` (already scaled
  per week ahead; blanks 0, doubles summed).
- Shortlist: the squad (after pending transfers) + the best 5 players per position by horizon points
  + the cheapest scorer per position (a downgrade that funds upgrades).
- **Monotone transfers:** inside the horizon a player you own can only be sold and one you don't can
  only be bought (no buy-and-sell-back; the Free Hit covers one-week swaps). This cut the solve
  several times and removed the churn the time-limited solves produced.
- Rules: 2/5/5/3, ≤ 3 per club (a 4th kept if you already own 4), legal XI, captain ×2 (×3 TC), BB
  counts the bench, FH week scores chip_planner's exact Free Hit XI (today's money) and leaves the
  permanent squad unchanged, WC week transfers free and no hits, one chip per GW, each chip once,
  up to its expiry. FT: +1 a week up to 5; WC/FH weeks keep the bank without the +1; each paid
  transfer −4. Budget: selling prices + bank; prices held constant.
- Objective: weekly XI points + bench × 0.1 (the replay's rule) − hits + hold values for chips kept
  (chip_planner.hold_value; WC 8, the replay's WC threshold) + `FT_END_VALUE` × free transfers left.
- **Chips are pinned:** letting the solver place every chip made solves 5–30 s. FH/BB/TC may be played
  only in the week chip_planner's schedule picks (or held); the Wildcard only next GW, in its own
  solve. So `roll_or_use` runs up to three solves side by side: "use" (≥ 1 transfer next GW),
  "roll" (none) and "wildcard" (WC next GW, only if you have it); the best objective is the call.
  Within the solver's tolerance (0.5%) the call is shown as BORDERLINE.
- Determinism: gap stop, one thread, constraints in a fixed order (a `set` order made two runs
  differ). The time limit (6 s) is a safety net, logged when hit.
- Replaces: the Transfer Planner's 2-week plan (`transfer_maths.horizon_plans`, deleted), the
  ROLL/USE thresholds in `transfer_maths.recommendation` (kept as the fallback when the planner has no
  result), and the chip schedule shown on Home and My Squad (chip_planner's schedule as the plan
  plays it: `planner.chip_plan_after`).
- Pages: `cached_week_plan` (st.cache_data, keyed by squad, data, bank, FTs, chips) computed once per
  rerun under a spinner; Home's transfer card and the Transfer Planner's banner and RECOMMENDED card
  read `planner.transfer_call`; the Transfer Planner shows the week-by-week table (use / roll /
  wildcard plans).
- Tests (`tests/test_planner.py`): each rule in the brief, plus brute force on tiny cases.
- Replay (`analysis/exp_planner_replay.py`): honest projections as of every GW
  (`analysis/exp_planner_horizon.py`: v2 walk-forward, no look-ahead, week 1 = the production mix,
  later weeks v2 rescaled × the week scale); the planner plans transfers only (chips {}), both
  strategies use the replay's chip rules; standard starts, chips on and off, paired, 95% interval;
  FT_END_VALUE 0 / 1 / 2 compared. The replay's FT rule was fixed (it added +1 on WC/FH weeks) for both.

### 2. Use Chips page

**What:** a new menu page "Use Chips", rendering only the planner's result (the one computed per
rerun) plus chip_planner's exact solvers. Back-end in small pure functions; the page only renders.

- Play or hold: `planner.chip_calls(result, chip_plan, have)` -> one row per chip you have: "Play
  GWx" / "Hold", one-line reason (the planned week's gain, or the hold value no week beats; the
  Wildcard: its plan's total vs the best plan without it).
- Free Hit: a GW picker over the horizon; `chip_planner.free_hit_pick` (the exact solver
  `free_hit_total` already uses, refactored to return the XI too) vs your own best XI that GW.
- Triple Captain: the plan's captain each GW and his points (= the TC gain): `Week.captain_pts`.
- Wildcard: the "wildcard" plan's squad for the next 6 GWs vs your current squad (in / out, totals).
- Bench Boost: the plan's bench points per GW (`Week.bench_pts`) and the best bench upgrades
  before the planned BB week (`planner.bench_upgrades`: same position, affordable, club limit).
- Tests: every squad shown is legal (FH XI: 11, formation, ≤ 3 per club, budget; WC: 15, 2/5/5/3,
  ≤ 3 per club, budget); the page in the smoke-test list.

### 3. Bench order and autosubs

**What:** pure functions in `transfer_maths.py`, used by `pick_xi` and `xi_total_and_range` (so My
Squad and Season Tracker keep showing the same total).

- Play chance per player next GW (FPL autosubs only on 0 minutes): 1 − (1 − start chance) × 0.58,
  start chance from `start_gw{next}` (else `reliability`); a blank next GW is 0. 0.58 = the share of
  a regular's non-starts with 0 minutes in 2025/26 (2,302 non-starts; the same for 2, 3 and 4 of the
  previous 4 GWs started). Treating every non-start as 0 minutes gave team 5558831 ~4.0 autosub
  points, this ~2.3.
- `autosubs(...)`: FPL's rules for one outcome: the bench goalkeeper replaces an absent
  goalkeeper; each absent outfield starter, in XI order, is replaced by the first bench outfield
  player who played and keeps a legal formation (≥ 3 DEF, ≥ 2 MID, ≥ 1 FWD, max 5/5/3).
- `autosub_points(xi, bench, ...)`: the exact expected autosub points: starters' absences per
  position (Poisson-binomial counts) × the bench's 2^4 outcomes; a sub adds his points if he plays
  (xPts / play chance). Checked against brute force over all 2^15 outcomes in the tests.
- `best_bench(...)`: the outfield order (3! = 6) with the most expected autosub points (goalkeeper
  last, as now). `pick_xi` uses it and returns `autosub_xpts`; `xi_total_and_range` adds it to the
  total (range shifted by the same amount).
- Flags: captain or vice-captain with a start chance under `LOW_START` (75%, FPL's yellow flag) gets
  a warning line in My Squad's captain banner and Home's captain card.
- Tests: the autosub rules (GK only for GK, formation limits, bench order), the expectation vs
  enumeration, the best order, the flag.

### 4. Captain picks with ownership

**What:** `transfer_maths.captain_picks(xi)` -> a "safe" and a "differential" captain from the XI's
expected points and FPL ownership (`selected_pct`, FPL's selected-by %):
- safe: the most expected points among players owned by ≥ 15% (a "template" pick most rivals also
  have; the usual FPL line); if nobody is, the top scorer;
- differential: the most expected points among players owned by < 10%, only if he projects at least
  80% of the best captain's points (otherwise none: the armband isn't worth the gamble);
- players without a fixture next GW or under the 75% start flag are left out.
Shown on Home's captain card and My Squad's captain banner, with an ⓘ: ownership is only a stand-in
for effective ownership (it ignores who rivals captain). Tests: ranking on synthetic XIs.

### 5. Price watch

**What:** a backtest first (`analysis/exp_price_watch.py`); the page part only if it reaches ~70%
precision. Bootstrap check: FPL now publishes `price_change_percent`, `price_change_projections`
(3 nights, with a likelihood), `price_change_hourly_rate` and `price_change_locked_until`, but the
data files never saved them, so they can't be backtested from git history. The backtest uses what
the files have: net transfers since the previous night's snapshot (and since the player's last
change) relative to ownership, over 427 snapshots / 203 change nights. The selling-price rule
becomes one pure function (`fpl_phase1_model.selling_price`) used by the app and the replay.
Tests: the half-the-rise rule; the backtest's night pairing, flow (GW restarts) and scoring.

### 6. AI Analyst fixes (audit #20)

**What:** in `fpl_phase7_analyst.py` (the page stays hidden without a key):
- player and comparison context on `expected_pts` and `pts_5gw` (one `_xpts` accessor; the squad
  context's own copy removed); "Owned" from `selected_pct`; the 5-GW verdict on `pts_5gw`;
- `_chance()`: FPL's chance of playing with 0% kept as 0 (was `or 100`, which made 0% players fit);
- captain news for the top 3 by expected points, and every fetch list ordered (was a `set`);
- the prompt gets the app's chip plan (Home's one line) and this season's rules (`RULES_2026_27`);
- news fetches: feeds through `requests` with the timeout (`_parse_feed`); a slow source times out
  alone (the answer goes ahead; the pool doesn't wait for it);
- logs: `_redact()` removes API keys (the odds key sat in failed request URLs);
- cache key: question, squad, free transfers, bank and GW; a cached answer keeps its own confidence
  (was a fixed "HIGH 85%");
- keys read when used (`_key`, `analyst_status()`), so a key added in the secrets works without a restart.
Tests (`tests/test_analyst.py`) with a stub AI and stub fetchers; each fails on the old code.
