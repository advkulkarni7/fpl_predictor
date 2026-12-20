# Plan

Working rules are in `CLAUDE.md`. One step per session; stop for review after each.
Progress notes for each step are at the bottom of this file.

## Step 1: make the deployed app reliable and simpler

- [x] 1.1 Remove the database path completely: the DB-first loading in `fpl_dashboard.py`, `db/`, `jobs/build_snapshot.py`, `.github/workflows/build_snapshot.yml` and psycopg in `requirements.txt`.
- [x] 1.2 The app reads the `data/` files. If they're older than 30 hours, show them anyway with a warning; only the Refresh button runs the live pipeline. Make the stale badges follow the same rule.
- [x] 1.3 `precompute.yaml`: cron `"23 */6 * * *"`, also commit `data/model_metrics.json`, and stop committing `data/fpl_model.pkl` if nothing reads it.
- [x] 1.4 Delete `app.py` and your scratch scripts, and add `squad_value_history.json` to `.gitignore`.
- [x] 1.5 Test every page locally and show me the diff summary. After my OK, commit, push and check fplanalyticsai.streamlit.app.
- [x] 1.6 Plan the first-half chips in the chip advice: Free Hit, Bench Boost and Triple Captain expire after GW19, one chip per GW.
- [x] 1.7 `precompute.yaml`: run `git pull --rebase` before `git push`.

## Step 1b: smaller fixes before Step 2

- [x] 1b.1 Season Tracker: build the value trend from `entry/{id}/history/` (value and bank per GW) instead of `squad_value_history.json`.
- [x] 1b.2 Refresh Data button: re-fetch only my team's data. Full rebuilds happen only in the GitHub workflow. Keep the fallback for missing `data/` files.
- [x] 1b.3 Test, show the diff, and wait for OK.

## Step 2: study this season's player data

No app code changes. Scripts in `analysis/` (gitignore its cache), write-up in `docs/PLAYER_DATA.md`.
For the comparison with last season, use the May 2026 versions of the files in `data/` from git history.

- [x] 2.1 Pull bootstrap-static, fixtures and every player's element-summary. Cache them and go easy on the API.
- [x] 2.2 List the fields available per player and per match, and flag any that are new since last season.
- [x] 2.3 Build one table with a row per player: price and price change, minutes and starts, points, points per 90, xG/xA/xGI per 90, defensive contributions, bonus/BPS, last-5-GW form, next-5 fixture difficulty, ownership and net transfers.
- [x] 2.4 Note what changed since last season: new and departed players, position changes, promoted teams, big price moves.
- [x] 2.5 Compare this with the features `fpl_phase1_model.py` uses, and list the gaps and any features that no longer make sense.
- [x] 2.6 Summarise the top findings in plain language.

## Step 3: check how good the predictions are this season

Still no app changes. Scripts in `analysis/`, write-up in `docs/MODEL_CHECK.md`.

- [x] 3.1 Walk forward through the season: train on the GWs before k, predict GW k, and compare with actual points by position.
- [x] 3.2 Compare against simple baselines: last-5-GW average and season points per 90.
- [x] 3.3 Check how the captain picks and top transfer suggestions would have scored.
- [x] 3.4 Say whether the XGBoost model is worth its complexity, and which changes from `docs/PLAYER_DATA.md` would help most.

## Step 4: audit the code, read-only

Must-have decisions each GW (confirmed 2026-12-17): transfers, captain, chip timing, value picks.

For each module (`fpl_phase1`–`4`, `fpl_phase7_analyst`, `fpl_model_v2.py`, `transfer_maths.py`, `chip_planner.py`, `tracking.py`, `backend_reload.py`, `precompute.py`, `fpl_dashboard.py`) and both GitHub workflows, write in `docs/AUDIT.md`:

- [x] 4.1 What it does and which pages use it.
- [x] 4.2 Dead or duplicate code.
- [x] 4.3 Bugs and rules outdated for 2026/27: chips (wrong endpoint, all four per half), free transfers (banking up to 5), defensive contribution points, BPS changes.
- [x] 4.4 Slow parts (Transfer Planner takes ~70 s).
- [x] 4.5 End with a ranked fix list (impact vs effort) and which pages to keep, merge or cut, based on the must-haves and `docs/MODEL_CHECK.md`.

## Step 5: work through the ranked list in `docs/AUDIT.md`

One item at a time: explain the plan in 2–3 lines, make the change, test the affected pages, update `docs/AUDIT.md` and stop for OK. Commit after each approved item. Push only when told to, then check the live site.

Branch `step5` (one commit per item, not merged or pushed). Items 9–25 are filed under Phase 3 and Phase 4 below, marked "(audit #N)".

- [x] 5.1 Chip planner holds second-half chips unless a week beats what the chip typically gains later in the half (2025/26 optimal-stopping hold values, `analysis/exp_chip_hold.py`); 8 `proj_gw` weeks; chips that expire inside them are still all used.
- [x] 5.2 After a deadline, until new data arrives, advice uses `proj_gw{live next GW}` (`transfer_maths.shift_to_next_gw`) and says so in one line.
- [x] 5.3 Precompute: GitHub's history showed every run succeeded but most scheduled runs were never started; now hourly with an "is a run due?" check (`jobs/precompute_due.py`). An outside scheduler is still recommended (see "Left for Advait").
- [x] 5.4 My Squad: a ruled-out player's 0 xPts stays 0 (`_xpts_base`).
- [x] 5.5 One value measure: 5-GW projected points per £m, likely starters only (≥ 60% start chance), your own players out of the pick lists (`transfer_maths.add_value_columns`).
- [x] 5.6 My Squad "Best Replacements" = the Transfer Planner's swaps (`transfer_maths.replacements_for`).
- [x] 5.7 Transfer advice: FREE HIT / WILDCARD WEEK when the chip plan plays one; a strong gain or a blank beats rolling for a double; every DGW in the list counts.
- [x] 5.8 Precompute: a failed player fetch keeps his cached rows, more than 10 (3%) failures stop the run, and a failed v2 run doesn't replace v2 data under 24 h old.
- [x] 5.9 "Ask AI" boxes on My Squad and the Transfer Planner are hidden without an AI key; with one, their question is answered.

---

# Progress log

## Step 1

### Done earlier in this session, before this plan existed (already pushed to `main`)

Commits `626965f`, `024eb27` and `d91ca8b`, pushed 2026-12-17 with your OK:

- 1.3: cron `"23 */6 * * *"`; commits `data/model_metrics.json`; `data/fpl_model.pkl` untracked and gitignored. Checked: nothing reads `data/fpl_model.pkl` at runtime (the dashboard uses `data/model_metrics.csv`/`.json`; the root `fpl_model.pkl` used by the phase CLIs is a different, local file).
- 1.6: `chip_planner.py` plans FH/BB/TC across GW16–19, one per GW. Home chip card and My Squad Bench Boost banner follow it and show the expiry. Chips are read from `entry/{id}/history/`, all four per half.
- 1.7: `precompute.yaml` runs `git pull --rebase` before `git push`.
- Partly done before this plan:
  - 1.1: removed `.github/workflows/build_snapshot.yml`; the dashboard skips the DB when `DATABASE_URL` is unset; the `DATABASE_URL` secret was deleted from Streamlit Cloud. The code itself (`db/`, `jobs/build_snapshot.py`, psycopg) was still there.
  - 1.2: one 30 h rule for all Fresh/Stale badges. But stale `data/` files still made the app fall back to the live pipeline.
  - 1.4: `app.py` deleted; `/squad_value_history.json` gitignored.
- Also done, outside this plan: free-transfer sidebar input (0–5, pre-filled from history) driving the hit analysis; 2026/27 season label; `.gitignore` rewritten as UTF-8. To-dos in `TODO.md`: `use_container_width` migration and the Transfer Planner speed-up (~70 s).

### Done in this session (committed `22d4db2`, pushed 2026-12-17)

- 1.1: removed the DB-first loading and the page-level snapshot lookup from `fpl_dashboard.py` (`_build_runtime_from_snapshot_bundle`, `_attach_snapshot_fixture_wide_cols`, the stale-snapshot check and the "DB Snapshot" source label). Deleted `db/`, `jobs/build_snapshot.py` and `jobs/__init__.py` (it only existed for `python -m jobs.build_snapshot`). Removed the team-cache hooks from `fpl_phase1_model.py` (they were no-op stubs) and `psycopg[binary]` from `requirements.txt`.
- 1.2: the app always serves the `data/` files. Older than 30 h, it shows a visible warning ("Projections are N h old ... Click Refresh Data") and every badge turns Stale. Every badge (top bar, snapshot banner, Home deadline strip, sidebar) now uses the data's own timestamp. Before, the sidebar used the page-load time, so it always said Fresh. The sidebar caption reads "Data as of <time> UTC · Fresh/Stale".
- 1.4: removed my leftover `.claude/launch.json`. My test scripts live in the session scratchpad, outside the repo. Kept `jobs/run_viewport_qa.py`, which is a QA tool, not a scratch script (`requirements-dev.txt` and `UI_QA_REPORT.md` refer to it).

Decisions:
- If the `data/` files are missing or unreadable (not just old), the app still falls back to the live pipeline, so it never shows an empty page. Otherwise only Refresh runs the live pipeline.
- `data/model_metrics.json` is not in git yet. `precompute.yaml` adds it on its next run.

- 1.5: you approved, so I committed `22d4db2` and pushed it to `main` on 2026-12-17. Local tests before the commit: all 7 pages passed with Team ID 5558831 (Transfer Planner 71 s, others 1–14 s). A simulated 79 h-old `data/` showed the warning and Stale badges, and the live pipeline did not run.
- Live check (fplanalyticsai.streamlit.app, Team 5558831): Source Precomputed File, Data Fresh, no pipeline warnings, Home renders fully. One check right after the push hit Streamlit's "Error running app" page while two redeploys overlapped (mine, then the bot's `d86a0e4` a few minutes later). It was fine on the recheck.
- The bot's first run under the new workflow (`d86a0e4`) committed `data/model_metrics.json` and did not commit `fpl_model.pkl`.

**Step 1 complete.** Next session: Step 2 (player data study). Fill in the Step 4 must-haves before Step 4.

## Step 1b

### Done (committed `49351a1`, pushed 2026-12-17)

- 1b.1: Season Tracker value trend now comes from `entry/{id}/history/`. `fetch_transfer_info` already downloads it and now returns `value_history` (per-GW `value` and `bank` in £M; the API's `value` includes the bank). `track_squad_value(value_history)` builds the trend from those rows, with no file reads or writes. Before, it rewrote `squad_value_history.json` on every page load, so the trend only covered GWs when someone opened the app, and Streamlit Cloud wiped the file on every restart. The page shows Team Value (incl. bank), Starting Value (GW1 or the GW the team joined), Total Change, and a chart of team value with bank bars. The phase3 CLI uses the same function. Removed the `SQUAD_VALUE_LOG` setting (`config.example.py`, phase3 import). Team 5558831: £100.0M at GW1 → £103.2M at GW15 (incl. £4.4M bank), 15 GWs plotted.
- 1b.2: Refresh Data clears only the per-team cache (`load_all_data`) and the free-transfer estimate, then reloads. That re-fetches picks, bank, value history and chips and re-reads `data/`. It no longer clears every cache or runs the full pipeline. Removed the `refresh` parameter and the `force_refresh_once` flag. The full pipeline now runs only when the `data/` files are missing or unreadable. The stale-data warning no longer says Refresh rebuilds projections. Refresh also re-estimates free transfers, replacing a manual value. Test: Refresh took 4 s, stayed on Precomputed File, and FT went from a manual 4 back to the estimate of 2.
- 1b.3: all 7 pages passed locally (Transfer Planner 77 s, others 1–15 s). You approved; committed `49351a1` and pushed. Live check (Team 5558831): Home is on Precomputed File and Data Fresh; Season Tracker shows Team Value £103.2M (incl. £4.4M bank), Starting Value £100.0M (GW1), Total Change +3.2M, and the "Team Value and Bank by Gameweek" chart.
- Small UI note for later: Streamlit draws an up-arrow next to the "incl. £4.4M bank" and "GW1" metric notes even with `delta_color="off"`.

**Step 1b complete.** Next session: Step 2.

## Overnight 2026-12-17 (branch `overnight-1217`, not pushed)

Tasks and per-task log: `docs/OVERNIGHT_PLAN.md`. Morning summary: `docs/OVERNIGHT_REPORT.md`.

- Step 2 done: `docs/SEASON_REPORT.md`, `analysis/players_gw15.csv`. Gap list vs the model's features is in `docs/MODEL_CHECK.md` ("What this means for the app") rather than PLAYER_DATA.md. The brief's file name for Step 2 changed to SEASON_REPORT.md in the overnight instructions.
- Step 3 done: `docs/MODEL_CHECK.md` (walk-forward GW4–15, no look-ahead).
- Tests: `tests/`, run instructions in `docs/TESTING.md`.
- GW16 briefing: `docs/GW16_BRIEFING.md`.
- Model fix on the branch: `82393bc` (off-by-one in next-GW features, opponent-strength lookup). Not verified by a full precompute run.
- Not done overnight: 8-GW projections, Transfer Planner speed, selling prices, Step 4 audit. Found: the app overstates the budget by using current prices instead of selling prices (~£1.5–2m for team 5558831).

## Model v2 (branch `model-v2`, started 2026-12-17) — merged to main (`97e9abf`, 2026-12-17), live

- Items 1–4 and the first walk-forward are done in `analysis/model_v2.py` and `analysis/walk_forward_v2.py`. Results and design are in `docs/MODEL_CHECK.md` ("Model v2").
- Result: best overall, but only narrowly and not statistically clear. Clean-sheet chances have no skill.
- Not wired into the app at this point; wired in and merged later (`97e9abf`). Boosts: v2.2–v2.4 below.

### Next model steps

Now, before any other boosts:

- [x] v2.1 Bigger test: the same walk-forward over 2025/26 (GW4–38, 2024/25 as the prior) for v2, the fixed old model and points per 90, with bootstrap intervals.
- [x] v2.2 Boost 1, market odds: historical EPL match odds (football-data.co.uk, 1X2 and over/under 2.5) turned into each team's expected goals and blended into the team model. Check clean-sheet calibration and goalkeeper ranking.
- [x] v2.3 Calibration: shrink team ratings and player goal chances where they're overconfident (clean sheets, the 20–40% goal range).
- [x] v2.4 Blend: a per-position mix of v2 and points per 90, weights chosen on 2025/26 and checked on this season. Report which model wins per position on both seasons.

After that:

- [x] A. Season replay: simulate following the app every GW of 2025/26 and this season (transfers, captain, chips, hits), and compare total points with simple strategies and with the actual 2026/27 season of team 5558831 so far.
- [x] B. Multi-week planner (done in Phase 3: `planner.py`, `7e2d8fc` and the follow-ups below): one optimiser for transfers, hits, banked free transfers and chips over the next 6–8 GWs, using v2's per-fixture projections. Open-source FPL solvers (e.g. sertalpbilal/FPL-Optimization-Tools) show the approach.
- [x] C. Live inputs: player goalscorer/assist odds and team news for minutes, as optional live adjustments, if a reliable source is available. **Checked and closed, nothing built** (Phase 3 finish, item 3): The Odds API's player markets can't be validated on the free plan (no history) and come from US bookmakers only; no team-news source beats FPL's own. Revisit only with historical player odds (Later).

- v2.1–v2.4 done (results in `docs/MODEL_CHECK.md`, "Two-season test"):
  - The v2/per-90 blend is best overall on both seasons.
  - Midfield: the fixed old model wins. Goalkeepers: v2 wins on 2025/26, points per 90 this season.
  - Odds help team probabilities only. Calibration dropped (no out-of-sample gain).
- Committed and merged (`97e9abf`). A, B and C: see the list above.

- Midfield mix (70% old + 30% v2) wins on both seasons.
- The per-position predictor and 8-week projections are wired into `precompute.py` on `model-v2` (`fpl_model_v2.py`). The local run is sane and all 7 pages render on the new files; `data/` restored.
- Merged to main (`97e9abf`).
- Open: week-1 vs weeks-2–8 scale mismatch for midfielders in `proj_total`; old/v2 mix for forwards found but not adopted.
- Scale fixed: per-position a + b × prediction rescale to actual points (fitted on 2025/26, checked on 2026/27) before mixing and for weeks 2–8. Totals are within ±3% per position on both seasons; ranking unchanged; GW16 vs GW17 levels now match. See `docs/MODEL_CHECK.md` "Scale".
- Merged to main (`97e9abf`).

## Phase 1 (branch `phase1`)

- [x] P1.1 Weekly accuracy tracking: keep each GW's final pre-deadline projections in data/; after each GW, score them against actual points (ranking, average error, predicted vs actual totals, by position) into data/model_tracking.csv; flag a position whose ranking stays below its two-season average for 3 weeks running; show the trend in Season Tracker.
- [x] P1.2 Selling prices from entry/{id}/transfers/ and the GW history (Free Hit transfers reverted); selling value + bank for every budget (transfers, chip planner, Free Hit squad); "Money available" in the sidebar.

### Phase 1 progress (merged to main `518e2d9`, 2026-12-17)

- P1.1 tracking:
  - `tracking.py`. Each precompute run writes the next GW's projections to `data/projections/gw{N}.csv` until that GW's deadline; once FPL marks the GW current, the file is frozen.
  - Finished, data-checked GWs are scored once by position: ranking (final mix plus old, v2 and per-90 for comparison), active MAE, predicted vs actual totals. Results go to `data/model_tracking.csv`.
  - A position is flagged after 3 tracked GWs in a row below its two-season average (GK 0.339, DEF 0.420, MID 0.506, FWD 0.520).
  - The workflow commits both files; `pipeline_meta.json` has a `tracking` entry.
  - Season Tracker → Model tab shows the trend chart, the latest GW and any flag.
  - First scored GW will be GW16. Tested with synthetic data.
- P1.2 selling prices:
  - `compute_selling_prices` (phase 1): last non-Free-Hit purchase price or start price; sell = purchase + half the rise rounded down to £0.1m, or the full fall.
  - Used for every outgoing player in phase-3 budgets (single, ILP, hits, doubles, horizon, value breakdown, wildcard) and in the chip planner's Free Hit budget.
  - If the current GW was a Free Hit, plans start from the pre-Free-Hit squad.
  - Sidebar shows "Money available".
  - Team 5558831: squad sells for £96.4m + £4.4m bank = £100.8m. Before, budgets used £103.2m (current prices).
- Correction: De Cuyper sells for £5.3m, not the £5.2m in the overnight briefing (float slip in that night's script).

## Phase 2 (branch `phase2`): accuracy sprint — complete (merged to main 2026-12-18)

- [x] 2.1 Season replay (`analysis/season_replay.py`).
  - App ≈ v2 (tied), and both beat old, per-90, form and hold by 2–10 pts/GW.
  - From your GW3 squad, the app with Wildcard only scores 690 vs your 645.
  - Baseline for pass/fail in `docs/MODEL_CHECK.md`. Waiting for OK.
- [x] 2.2 Minutes: in-match minutes + injury-return features kept.
  - Ranking +0.026 / +0.027; replay +1.6 pts/GW (+0.4 to +3.0).
  - Congestion, Europe and churn added nothing.
  - Follow-ups: re-choose the midfield mix weight; news-based return dates (item C).
- [x] 2b Midfield mix re-chosen (40% old + 60% v2): MID ranking +0.011 / +0.009, replay +0.35 (n.s.). FPL-news return dates ramp the chance of playing (live only, recorded in `pipeline_meta.json`).
- [x] Season Tracker fixes (for the next push):
  - Manager scorecard now uses the real transfer history: entry/{id}/transfers/ plus per-GW points from event/{gw}/live/, player in minus player out over that GW and the next two. Free Hit transfers excluded.
  - Team 5558831: 65% good, net +119 pts over 3 GWs.
  - Value Delta removed; Sell Value replaced by Money available (with explanation); arrows removed from the Team Value / Starting Value notes.
- [x] Money available explained (for the next push):
  - sidebar line with an ⓘ tooltip;
  - My Squad strip and a player-by-player expander (bought / now / sells for);
  - "sells £x (now £y)" next to every outgoing player in the Transfer Planner.
- [x] Reload safeguard (`backend_reload.py`): stale backend modules are reloaded after a deploy, and an ImportError triggers a full reload and one retry, so a push no longer needs a manual reboot. Verified by loading the pre-Phase-1 `fpl_phase1_model` into memory and running today's dashboard: it recovers.
- [x] Free-transfer and sidebar fixes (for the next push):
  - FT estimate: Wildcard / Free Hit weeks keep the bank but add no +1. That rule gave team 5558831 an extra FT since its GW6 Wildcard; now 1 for GW16, matching the FPL app. Test with the real history.
  - A typed FT number is kept until the team changes or the gameweek moves on (Refresh no longer resets it).
  - Refresh Data crash fixed. Phase 1 had put `_attach_sell_price` between `@st.cache_data` and `load_all_data`, which also left `load_all_data` uncached; the decorator is back. Smoke tests now click Refresh and change the FT box.
  - Bank input relabelled "Bank override (leave at 0 to use your FPL bank)".
- [x] 2.3 Goalkeepers and clean sheets.
  - Dixon-Coles can't change clean-sheet chances (shown in MODEL_CHECK).
  - Defensive shrinkage, longer memory and negative-binomial goals don't improve both seasons. This season's weak-defence clean-sheet shortfall isn't in 2025/26.
  - Saves from shots on target ranked keepers worse than the current saves-per-xG.
  - Kept only GK mix 90% v2 + 10% per-90: GK +0.003 / +0.008 (n.s.), replay +0.31.
- QA now – part A: transfer maths and Transfer Planner speed (branch `qa-transfers`)
  - [x] A1 Score every transfer as the change in the best XI's points: re-pick the XI after the swap, not "new player minus sold player". Use it for Home's transfer card, every Transfer Planner tab and the hit checks.
    - New `transfer_maths.py`: exact best XI over the 8 legal formations, captain counted twice, vectorised over all candidate swaps. 5 weeks of points: `expected_pts` (next GW) + the next four `proj_gw` columns; the 5-GW gain sums the weekly XI changes. Selling prices for budgets, 3-per-club limit.
    - Pairs come from a shortlist per player sold (best next GW, best 5 GW, two that free money), so a downgrade that pays for an upgrade is found. Checked against brute force.
    - Used by Home, the Planner's top card, all tabs, the focus-player panel and the multi-GW plan. The AI Analyst still feeds the old ILP/rolling numbers to the LLM (left for B1).
  - [x] A2 Before vs After XI: show the re-picked XI by position, with the points change.
  - [x] A3 Home, the Transfer Planner's top card and its "1 Transfer" tab name the same best move (best next-GW XI gain). If the 5-GW pick differs, it's labelled "Best over 5 GWs"; gains are shown in points (the combined score is gone from the Planner).
  - [x] A4 Hits: −4 per move beyond the free transfers in "2 Transfers" (tab label, cards, table) and "Take a Hit". Hit options have a real 5-GW gain. "Take a Hit" and "2-Move Hit" merged: it lists options that need a hit and beat the best free option (nothing with 0 FT, the best single with 1 FT) next GW or over 5 GWs.
  - [x] A5 Multi-GW plan rebuilt on the same maths (move now counts 5 GWs, follow-up weeks 2–5); the same moves in another order count once. One confidence number: the decision banner (per-card confidences and the duplicate stat cards removed).
  - [x] A6 Speed: profiled the old backend (GW15 squad, data/ files): horizon plan 62.8 s, rolling advice 2.4 s, hit 2.0 s, double hit 1.8 s, ILP 0.8 s ×2. New maths: singles 0.03 s, pairs 0.2 s, horizon 0.25 s. Transfer Planner first render in the local app: 3.0 s (was 40–50 s), so no lazy loading needed.
  - [x] Tests for A1–A4: `tests/test_transfer_maths.py` (19) and a smoke test that Home and the Planner name the same move. Full suite: 90 passed.
- QA now – part B: broken pieces (branch `qa-fixes`)
  - [x] B1 AI Analyst:
    - keys (GROQ, NewsAPI, API-Football, Odds) read with `_cfg_or_env`: environment, then Streamlit secrets, then config.py; template placeholders ("your_..._here") count as no key;
    - with no working key: one line ("The AI Analyst is off: it needs an AI key (GROQ_API_KEY) in the app's secrets.") and no questions or chat box;
    - "pip install" text, the per-answer diagnostics caption and the context snapshot removed; LLM failures show a plain sentence (not cached);
    - the DGW question only when a double gameweek is coming; the price question removed (B3);
    - the analyst now gets the Transfer Planner's numbers (transfer_maths: best move next GW and over 5 GWs, best pair, hit options, the same recommendation); the old ILP/rolling/hit wrappers are gone from the dashboard.
  - [x] B2 Scout: price slider from the pool's real min and max (£3.8M–£15.8M today, £0.1M steps); the comparison waits for two players; the Objective column removed; Value/£ to 2 dp.
  - [x] B3 `SHOW_PRICE_PREDICTIONS = False`: the price-change column is dropped at load, so Price Δ, the ↑/↓ tags, Sell/Buy Watch and Strongest Rise/Fall are hidden (Shield Picks stays). Transfer EV no longer uses price changes since part A.
  - [x] B4 Season Tracker: the old "Transfer History & Prediction Accuracy" section (local transfer_history.json) removed.
  - [x] B5 Wrong Team ID: "No FPL team found with ID X. Check the number in your FPL web address", with a Team ID box and Load team button on the spot. Raw errors replaced on every page (load failure, pipeline warnings, backend import, Monte Carlo, captaincy differential, transfer history, analyst); details go to the log.
  - [x] B6 Captain: TC label and 3× only when the chip plan plays Triple Captain this week; the vice's "if the captain misses" is 2 × xPts (3× only in a TC week, as FPL moves it); Home and My Squad show "2 × xPts = pts", and Cap EV is explained (2 × xPts + 0.15 × the high–low gap).
  - [x] B7 expected_pts everywhere: the XI picker maximises next-GW expected_pts (it used combined_score × chance of playing; Tzolakis 4.17 now starts over Raya 4.01, and the XI matches transfer_maths exactly), the brute-force fallback and formation table too; the Pred column is gone from My Squad, Scout, Fixture Planner and chart hovers; Scout's filter is "Min xPts".
  - [x] B8 Formatting helpers `_signed` (no "-0.0"), `_money_delta` ("+£1.9M"), `_pct` ("75%", "1.8%"); "No hits"; pending 3-GW transfer gains say "waiting".
  - [x] B9 News return GW = first match of the player's own team on or after the return date (kickoff times), deadline rule only without fixtures. "Ineligible to face parent club" dates are the missed game, so counted from the next day. On today's data: Baleba GW24 → GW23 (Man Utd play on 1 Feb); takes effect at the next precompute run.
  - [x] B10 FPL short names (web_name) everywhere, set once at load; names two players share get the club code ("Silva (FUL)"); full names kept in `full_name` for the AI Analyst's news search. Last-word name hacks removed.
  - [x] B11 Developer text only with FPL_DEBUG_UI=1: the "Source" chip, the snapshot banner ("#file-precompute · Healthy") and the RMSE/SHAP section; "ILP-backed" and "Solver" went in part A.
  - [x] Tested every page with Team ID 5558831 (local app + a page scan for "-0.0", "£+", "x.0%", NaN). Tests: `tests/test_qa_fixes.py`, wrong-ID smoke test, return-date test. Full suite: 96 passed.
  - Seen, not fixed (not in B): Season Tracker's "Current Squad xPts" shows Q10/Q90 as sums over 15 players (14.9 / 135.0), which isn't a meaningful range.
- [x] 2.4 Defensive-contribution threshold chance from rate per 90: tried, not kept.
  - CBIT/CBIRT per 90 (recent + season + last season, shrunk), opponent and venue adjusted, negative-binomial threshold chance: better calibrated on both seasons (hits predicted 1.00 / 1.01 of actual vs 0.93 / 0.94; log loss and Brier better in every position).
  - Ranking flat (DEF/MID slightly up, FWD −0.0006 this season); replay −1.15 pts/GW (−1.94 to −0.36), worse than all three placebos of the same size.
  - The rescale was refitted for it; totals and the top of each position show no cross-position bias. The replay's squads part from the first GW; 2026/27's loss comes from high-CBIT defenders who score little else.
  - Model removed again (code kept in phase2's history); write-up in MODEL_CHECK.md item 4.
- [x] 2.5 BPS-based bonus (2026/27 BPS rules): tried, not kept.
  - BPS weights fitted per season from FPL's match BPS (they follow the published 2026/27 change); player BPS per 90 for the rest; each fixture simulated, 3/2/1 to the top three.
  - Bonus itself better predicted (lower error, better rank correlation in almost every position and season), totals 0.94 of actual.
  - Ranking test worse this season for GK/DEF/FWD (not significant), replay −0.93 (−1.74 to −0.08). Removed again; details in MODEL_CHECK.md item 5.
- [x] 2.6 Penalties, set pieces, top forwards ~12% low
  - Penalties and set pieces: skipped for now. FPL's xG already includes penalties and no source has per-match penalties or free kicks for 2025/26 or 2026/27 (FPL has none, Understat's site changed, vaastav's Understat files stop at 2024/25); FPL's set-piece order exists only as snapshots (end of 2025/26, today). A penalty bump would double-count for regular takers. Revisit when a source with non-penalty xG per match exists: take penalty xG out of each player's share and give the team's expected penalty xG to the current taker.
  - Top forwards: the shortfall comes from the rescale (slope below 1) and the 20% per-90 share in the forwards' mix; raw v2 is about right (analysis/exp_forwards.py).
  - Kept: forwards' mix 0.9 v2 + 0.1 per-90 and an extra v2 slope (+0.10) above a prediction of 3.514. Ranking FWD +0.0003 / +0.0025, replay +0.11 (−0.48 to +0.69); this season's top-50 forwards 1.07 → 1.03 of prediction. The old/v2 mix was worse this season. Details in MODEL_CHECK.md item 6.
- [x] 2.7 2023/24 as extra history: tried, not kept.
  - Season before last in the team prior, player shares and minutes training (with last season's rows), weight chosen on 2025/26 (0.75): 2025/26 +0.0020, but this season midfielders −0.0052 (significant), goalkeepers and forwards down. Minutes-only and priors-only versions also make a position worse. Removed again; details in MODEL_CHECK.md item 7.
- Phase 2 result (phase start → now): replay +2.41 pts/GW (+1.27 to +3.50); ranking all 0.454 → 0.483 (2025/26), 0.421 → 0.454 (2026/27). Summary table in MODEL_CHECK.md.

## Wrap-up before Phase 3 (branch `phase2`) — complete (merged to main 2026-12-18)

- [x] 1 Tracking per season: snapshots in `data/projections/<season>/gw{N}.csv`, a season column in `data/model_tracking.csv`, the old top-level `gw16.csv` moved on the next run.
- [x] 2 Precompute workflow: concurrency group that queues runs, 30-minute timeout, pip cache; the FPL history cache saved under each run's id and restored from the newest (`fpl-history-<run id>`, restore-keys `fpl-history-`), the prior-season files under one key per season.
- [x] 3 FPL history: only clubs with a finished fixture the cache doesn't hold, or whose latest match is in a gameweek FPL hasn't marked data_checked, are refetched (84 players instead of 683 after one match; identical data); everyone is refetched if the last full fetch is over 7 days old (`player_history_cache.meta.json`).
- [x] 4 Backup model: the app shows "Today's projections use the backup model." and the workflow run gets a warning; raw pipeline messages only in debug mode.
- [x] 5 Tests workflow: the fast tests (`-m "not smoke"`) on every push and pull request.
- [x] 6 January window: each past match already counts for the club he played for. New arrivals with no history got 0 shares (no goals, assists or bonus); now position priors (replay +0.19). A mover adjustment (shares and minutes towards the position for 3 matches) made forwards worse and was removed.
- [x] 7 Doubles and blanks: tests through v2's projections (a synthetic season, runs anywhere), transfer_maths, the XI picker and the chip planner.
- [x] 8 Multi-week accuracy backtest (`analysis/exp_horizon.py`); one scale per week ahead for weeks 2-8 (`HORIZON_SCALE`, chosen on 2025/26) so later weeks aren't inflated; GW+4 projection saved in the snapshot and scored (tracking rows with horizon 4).
- [x] 9 Re-tune script (`analysis/retune.py`), see "Monthly re-tune" below.
- [x] 10 Housekeeping: price model no longer trained; hard-coded 2025-26 path in `load_data` removed; `width="stretch"` everywhere; merged local branches deleted; `analysis/profile_transfer_planner.py` deleted (it profiled functions the planner no longer uses); `TODO.md` folded in here (both its items are done: `use_container_width` replaced, Transfer Planner speed in QA A6).
- [x] 11 Season Tracker: "Starting XI xPts" with an 80% range of the best XI's total (captain x2), simulated from each player's low / expected / high projections.
- [x] 12 FPL updating after a deadline: one line plus the top projected players from the precomputed files.
- [x] 13 "Report a problem" link in the sidebar (new GitHub issue, page filled in, no team ID).
- [x] 14 Staging: `staging` branch created locally from main (push and Streamlit Cloud steps in the wrap-up report).

### Monthly re-tune

## Phase 2 item 8: congestion and rotation — complete (merged to main 2026-12-18)

- [x] Source: ESPN's public site API (no key) for the Champions League, Europa League, Conference League, FA Cup and League Cup, past and upcoming (`all_comps.py`, cached in `analysis/cache/`).
- [x] Features: rest before/after, matches in 7/10 days, European or cup game within 3 days, club rotation after midweek games; hard-coded `EUROPE` lists removed.
- [x] Judged: start/60-minute accuracy no better (overall and on congested matches); ranking worse for GK 2025/26 (−0.0041) and FWD 2026/27 (−0.0025); replay −0.46 (−1.06 to +0.14). **Not kept**: production unchanged, features computed only in the analysis.
- [x] Start chances: `start_gw{N}` for 8 GWs in precompute; "Starts 85% ⓘ" on lineup tiles, bench, captain picks, Bench Boost card and Transfer Planner cards (hidden until the data files have the columns).

## Left for Advait (outside the code)

- [ ] **Odds key:** add `ODDS_API_KEY` as a GitHub secret (repo Settings → Secrets and variables → Actions). After the next precompute run, `data/pipeline_meta.json` should show `odds_source` as The Odds API with `fixtures_with_odds` above 0.
- [ ] **Groq key:** add `GROQ_API_KEY` to the Streamlit app's secrets (Manage app → Settings → Secrets) to turn the AI Analyst on; the workflow already passes it if set as a GitHub secret too.
- [x] **Reliable precompute runs** (done by Advait, confirmed 19 Dec 2026: data runs landed on main at 08:07, 08:53, 09:53, 10:54 and 11:53 UTC):
  - cron-job.org job "FPL precompute", every hour at :53 (crontab `53 * * * *`, America/New_York), failure emails on.
  - It POSTs to `https://api.github.com/repos/advkulkarni7/fpl_predictor/actions/workflows/precompute.yaml/dispatches` with body `{"ref":"main","inputs":{"force":"false"}}` and header `X-GitHub-Api-Version: 2026-03-10`. Success is HTTP 200. (Version `2022-11-28` returned 204 and stops working on 10 Mar 2028.)
  - Its token is fine-grained: this repository only, Actions read and write, no expiry (the token itself is kept outside the repo). Its runs show on GitHub as "Manually run by advkulkarni7"; the workflow's own "Is a run due?" check skips runs that aren't due.
- [x] **Staging app** (done by Advait): https://fplanalytics.streamlit.app, branch `staging`, Python 3.12, no secrets. It gets new data only when main is merged into it. It sleeps when unused and wakes in about a minute.
- [ ] **Decisions waiting on Advait:**
  - Railway and a rebuilt front end: consider after track 1 (`docs/UI_AUDIT.md` 5.1);
  - navigation: 5 tabs (audit 5.2) or 4 pages (the Phase 4 sketch, 4.10);
  - [x] removing every confidence %: decided yes (19 Dec 2026), done in track 1 step 2.

## Post-deploy check (2026-12-18, after the reboot and the precompute run e46fdd9)

- `data/pipeline_meta.json`: status "ready", no warnings, model v2 "ok" (weeks 16–23, all 683 players), odds "none" (no `ODDS_API_KEY` yet); tracking moved the GW16 snapshot to `data/projections/2026-27/gw16.csv`.
- Data files: `start_gw16`–`start_gw23` in both CSVs (683 players); the snapshot has its season and the GW19 projection (`proj_plus4`); the week scale keeps the 8 weekly totals level (878 → 847); Haaland 6.68 with the forwards' change.
- Live site, Team ID 5558831: all 7 pages without errors (Season Tracker fixed by the reboot: "Starting XI xPts 57.3, likely 36–79"); "Starts" labels on My Squad (e.g. "Bench in GW17: Raya 95%, Konsa 41%, Kostoulas 70%, Van Hecke 53%") and the Transfer Planner (Konsa 41% → Gabriel 93%); chip plan on Home and My Squad TC GW16 (+6.7) · BB GW17 · FH GW19, the same as the local run.
- Tests workflow passes on main.

## Step 4: code audit (2026-12-17, read-only) — done, committed (`7248e76`)

- `docs/AUDIT.md`: every module and both workflows (what it does, pages, dead/duplicate code, bugs and 2026/27 rules, speed), page first-load times, a ranked fix list (25 items; Phase 3/4 items marked, not ranked), and keep/merge/cut per page for the Phase 4 layout.
- Most urgent: the chip planner spends every chip within 5 weeks once the second half starts (fix before the GW20 deadline); the app keeps advising on last week's projections after a deadline until precompute runs, and the 6-hourly cron actually runs about once a day.
- Page first load (local, cold): 10–11 s, Season Tracker 18 s; reruns 1.3–2.0 s. The Transfer Planner's old ~70 s is gone.
- Added Phase 4 item 4.9 (data age as "Updated 5h 47m ago").
- Next: Step 5, the ranked list one item at a time.

## Step 5 review fixes, merge and deploy check (2026-12-18)

- Three more fixes on `step5`, one commit each:
  - **Backup-model data** (`6821a59`): when v2 fails, precompute fills `proj_gw` for the 5 fixture weeks from the backup's next-GW points (fixtures, difficulty, v2's week scale), so 5-GW gains and value picks cover 5 weeks. In a simulation the backup inflated Free Hit to +17.6, so on backup data the chip plan is shown on My Squad with a warning but not acted on: Home says CHECK AFTER UPDATE, no 3x captain, no chip weeks in transfer advice. Starts labels stay hidden (no `start_gw`). Smoke test opens all 7 pages on backup-style files (`FPL_DATA_DIR`).
  - **FPL updating** (`168aaa1`): a 503 / "being updated" (or too many failed player fetches while bootstrap answers 503) ends the run with "FPL is updating; the next hourly run will retry." and exit 0; other errors still fail.
  - **Phase 4 item 4.15** (`1b5b13c`): value picks per position.
- Full suite: 153 passed. Merged into `main` (`3117082`, no conflicts, no new bot commits on origin) and pushed.
- A delayed run of the *old* 6-hourly schedule started a minute after the push (05:39 UTC, on the pre-merge `9f8fb38`) and committed data (`6e356ae`, v2 ok). Harmless; later scheduled runs use the hourly workflow.
- Live site, Team 5558831, all 7 pages: no errors or missing-function messages (no reboot needed); new code live (Fixture Planner caption, Scout "pts/£M"). The app was still serving the 04:13 data at the time ("Data Fresh (88m)").
- Manual workflow run `50236751060` (06:02 UTC, `6e356ae`): due check passed as a manual run, precompute 15 s, data commit `7e67258`. `data/pipeline_meta.json`: status "ready", warnings [], model_v2 "ok" (weeks 16–23, 683 players). Both data files: `proj_gw16`–`proj_gw23` and `start_gw16`–`start_gw23`, none empty.
- Still to do (Left for Advait): the outside hourly scheduler (cron-job.org + fine-grained token).

## Phase 3: the engine behind transfers, captain, chips and value picks — complete (merged to main `c4d4dd3`, 2026-12-19, live)

- [x] Bench order and autosub-aware advice (overnight task 3).
- [x] Captain advice that accounts for ownership (safe vs differential picks) (overnight task 4).
- [x] Chip planner on v2's weekly projections (`proj_gw`, difficulty scaling only as fallback); exact Free Hit XI; Free Hit halving removed (actual / predicted gain 1.03, 0.71 to 1.32); Bench Boost start labels for the planned week. Re-check the Free Hit ratio with the monthly re-tune (this season's 36 XI-GWs gave 0.25).

From the Step 4 audit (`docs/AUDIT.md` ranked list; numbers are the audit's):

- [x] Speed (audit #9): build the asset maps without `st.cache_data` hashing the 2 MB bootstrap (~0.7 s every rerun) and key `cached_differential_picks` on `others` only; fetch `entry/{id}/history/` once per load (now 3×); cache bootstrap and fixtures for all teams; import shap/sklearn/xgboost/matplotlib (phase1) and groq/google-genai (phase7) lazily (~4 s per cold start).
- [x] Wildcard planning (audit #10, done: `effe262`): plan the second-half Wildcard with FH/BB/TC, one chip per GW, and show it on Home's chip card. Partly done (overnight task 1): the planner weighs a Wildcard next GW against using or rolling, with the other chips in their weeks, and shows it on Home's chip card and Use Chips; a Wildcard in a later week isn't planned yet (it made each solve 3–10 s).
- [x] Plan the Wildcard in later weeks, not only next GW (the rest of audit #10; done: `effe262`). A free Wildcard week made each solve 3–10 s at the old 0.5% gap; at 0.2 pts it needs a faster model first (or one solve per candidate week, run only on Use Chips).
- [x] Test the planner's chip timing in the paired replay (done: `c69e567`, MODEL_CHECK.md "Chip timing"). Today the replay gives the planner no chips (`chips {}`) and its own chip rules play them for both strategies, so only the transfer calls are tested.
- [x] Blank and double weeks in the next-GW mix (audit #11): scale the 10% per-90 share by next GW's fixture count (a blanking GK/DEF/FWD now gets ~0.4, a DGW player runs ~0.3 low). Before the GW30 blank.
- [x] 3+ free transfers (audit #12, overnight task 1): 3-move plans when 3–5 FTs are banked; the multi-GW plan takes the FT count (−4 with 0 FT); fix "two moves cost no hit" text.
- [x] Delete dead code, one XI picker (audit #13): ~5,000 lines (phase3 ~1,900, phase4 ~830, phase2 ~550, phase1 ~600, phase7 ~500, dashboard ~400; CLIs, superseded transfer engine, component/price/quantile models, dev QA panel, config/team fallbacks); replace `optimize_xi_ilp` and `chip_planner._best_xi` with `transfer_maths.lineup` + vice/bench helpers (fixes the two vice-captains); move `test_rules.py`'s budget tests to `transfer_maths`.
- [x] My Squad XI total and range (audit #14): `tm.lineup` + `tm.xi_total_range` (captain ×2) instead of summed Q10/Q90, so it matches Season Tracker.
- [x] DGW labels for next GW only (audit #15): captain "DGW upside", Home's TC fallback use `double_gws` (any double in 5 GWs).
- [x] Pending transfers (audit #16): apply transfers already made for the next GW (`fetch_transfers`, `event == next GW`) to the squad and the FT count.
- [x] Position-aware fixture difficulty (audit #19): rate GK/DEF fixtures on the opponent's attack, not its defence (`fpl_phase2_fixtures.py:609-623`).
- [x] AI Analyst before turning it on (audit #20, overnight task 6): player/compare context on `expected_pts`/`pts_5gw` (not `predicted_pts`/`combined_score`); "Owned" from `selected_pct`; `chance or 100` hides 0% players; captain news for the top 3 by xPts; chip plan and 2026/27 rules in the prompt (DGW alerts contradict Home); catch the news-fetch timeout (one slow source fails the answer) and give feedparser a timeout; keep the odds key out of logs; cache key with FT/bank/GW; read keys at use, not import.
- [x] Season start and January signings (audit #21): `train_models` crashes on empty history (precompute exits 1 in August); players without history rows are dropped before v2's priors reach the app. Before August 2027.
- [x] Live fallback pipeline (audit #22): it uses the old model (no v2, no `proj_gw`); replace it with a "data missing" message or call `precompute.run_pipeline`.
- [x] Small back-end fixes (audit #23): `free_hit_recommendation` points FH at doubles not blanks; opponent/clean-sheet history bonuses become one-match noise after GW20; Refresh clears every user's cache; `pulp.value(x)==1.0`; phase modules set up file logging at import; `pd.Timestamp.utcnow()` deprecated.
- [x] Reload safeguard (audit #24): reload the modules that import from a changed one; stamp `chip_planner`/phase7 in the same rerun; drop `fpl_model_v2`/`tracking` from the list.
- [x] Workflow hygiene (audit #25): drop the four secrets precompute never reads; slim requirements for precompute (~20–30 s); shallow clone (119 MB of bot history); prior season from one place; tests run once per PR; an end-to-end precompute test.

### Phase 3, step 1: cleanup and speed (branch `phase3`, 2026-12-18) — done, merged to main (`58b8b8c`, 2026-12-18)

One commit per item (item 2 in four parts, item 4 plus a test follow-up).

1. **Missing projections** (audit #22, `89617f1`): when `data/` is missing or unreadable the app no longer runs the old pipeline; it says "Projections are missing right now; the next update will rebuild them." and shows the squad (prices, selling prices), bank, money available, chips left and the next deadline. Smoke test with an empty and an unreadable data folder.
2. **Dead code, one XI picker** (audit #13):
   - a (`9c18590`) phase 2–4 CLIs and the superseded phase 3 transfer engine (~2,950 lines), found with an AST reachability scan over pages, precompute, workflows, tests, analysis and jobs; `test_rules.py`'s budget tests moved to `transfer_maths`.
   - b (`15d8ca0`) `transfer_maths.pick_xi` (lineup + captain by Cap EV + `vice_captain` + `bench_order`) for Home, My Squad, the Bench Boost banner and the analyst; `formation_totals`; the chip planner uses `lineup` for the squad and keeps an exact Free Hit solver (`free_hit_xi`) for the whole-pool budget case. One vice-captain everywhere (De Cuyper today on the board, the captain tab and the VC box).
   - c (`b35b877`) component, price and q10/q90 models, SHAP and its charts, `fpl_model.pkl`, the phase 1 CLI; the old model's training and CV (its 60/40 blend) stay. Precompute's projections are identical (compared column by column with a pre-change run; only the removed columns differ); a run takes ~21 s instead of ~27 s.
   - d (`2a06d91`) dashboard: `FPL_DEBUG_UI` dev mode entirely (QA panel, readiness table, Source chip, RMSE/SHAP, system status), the config fallback to someone else's team, never-used helpers.
   - Lines: 19,421 → 14,113 across the Python modules (−5,308, all six items); `fpl_phase4_optimizer.py` deleted (item 3).
3. **My Squad total and range** (audit #14, `afb7ebb`): `tm.xi_total_and_range` for My Squad and Season Tracker: both show 57.3 xPts, likely 36–79 (My Squad showed "Range 14–111" from summed Q10/Q90). Fixed `xi_total_draws` filling a missing low/high by index. Smoke test that both pages agree.
4. **Speed** (audit #9, `781ad8f`, `63a0db4`): asset maps uncached (no 2 MB bootstrap hashing), differentials keyed on `others`, one `entry/{id}/history/` fetch per team per 5 min (was 3 per load), bootstrap and fixtures cached once for all teams, sklearn/xgboost and groq/google-genai imported only where used. Local, fresh process per page, Team 5558831:

   | Page | First load before → after | Rerun before → after |
   |---|---|---|
   | Home | 9.4 → 5.2 s | 1.3 → 0.8 s |
   | My Squad | 9.2 → 5.4 s | 1.4 → 1.0 s |
   | Fixture Planner | 8.8 → 5.0 s | 1.3 → 0.8 s |
   | Transfer Planner | 10.2 → 5.9 s | 2.0 → 1.0 s |
   | Scout | 9.5 → 5.6 s | 1.9 → 0.9 s |
   | Season Tracker | 15.4 → 11.8 s | 1.4 → 0.9 s |
   | AI Analyst | 8.5 → 4.9 s | 1.4 → 0.8 s |

   ("Before" is after items 1–3; on `main` at the start of this step Home took ~11 s.) Season Tracker's extra ~6 s is the per-GW `event/{gw}/live` fetches (Phase 4 item 4.12).
5. **Reload safeguard** (audit #24, `ba6660a`): a reloaded module's dependents are reloaded too; every backend module (chip_planner and phase 7 included) is stamped in the first rerun; the list is the dashboard's modules in dependency order.
6. **Workflow hygiene** (audit #25, `4304075`): only `ODDS_API_KEY` passed; `requirements-precompute.txt` (checked in a clean venv: a real run trains the old model and gives identical projections); shallow clone (`pull --rebase` from a depth-1 clone checked locally); prior season from `fpl_season.py` for both v2 and the cache key; tests once per PR (pushes to main and pull requests); `tests/test_precompute_e2e.py` runs precompute end to end offline on a synthetic season.

Results:
- Full suite: 162 passed, 1 expected failure (strict xfail: audit #11, a blanking player still projects ~0.2–0.4 from the per-90 share; found by the new end-to-end test).
- Every page with Team 5558831: no errors or slips. Home: BORDERLINE Konsa → Gabriel (+1.6), captain Haaland 3 × 6.68, chip plan TC GW16 · BB GW17 · FH GW19. My Squad: 3-4-3, 57.3 xPts, likely 36–79, VC De Cuyper.
- Not checked: the workflows on GitHub and the live app (not pushed).
- Follow-ups: `requirements.txt` still installs shap, matplotlib and seaborn, which nothing imports any more (slower Streamlit Cloud installs); `data/fpl_model.pkl`, `model_metrics.json` and `shap_*.png` in the working folder are stale local leftovers (gitignored).

### Phase 3 step 1: merge and deploy check (2026-12-18)

- Before merging:
  - `requirements.txt` (`33b7757`): dropped shap, matplotlib and seaborn, plus contourpy, cycler, fonttools, kiwisolver and pyparsing (pinned only for matplotlib); pillow stays (Streamlit). Nothing needs matplotlib indirectly: no pandas Styler gradients or bars, no colormaps, no `st.pyplot` (Plotly has its own colour scales). A clean venv from the new file passes the full suite (162 passed, 1 xfail).
  - Season Tracker's Model tab: only the dev-mode RMSE/SHAP block (82 lines) was removed. With scored tracking rows (a temp data copy) it shows the weekly accuracy chart, the position table, the 3-week flag and both captions; live it shows "No gameweek scored yet" until GW16 is scored.
- Full suite 162 passed, 1 xfail (pytest exit 0). Merged `phase3` into `main` (`58b8b8c`, no new commits on origin, no conflicts) and pushed 08:32 UTC.
- Tests workflow on `58b8b8c`: passed, one run (fast tests 10 s).
- Live site, Team 5558831: all 7 pages without import or other errors, before and after your reboot; new code live (My Squad "57.3 xPts · Likely 36–79", Scout "pts/£M"); after the run "Data Fresh (2m)".
- Manual precompute run `50258623302` (08:38 UTC, `58b8b8c`, first with the slim install and shallow clone): succeeded in 1 min 19 s (install 16 s, was ~39 s; precompute 9 s). The history cache was restored from the previous run's `fpl-history-50236751060` and saved as `fpl-history-50258623302`; `vaastav-prior-2025-26` was restored with the key from the due step. Data commit `c5f057a`: status "ready", warnings [], model_v2 "ok" (weeks 16–23, 683 players); both data files have `proj_gw16`–`proj_gw23` and `start_gw16`–`start_gw23` with no gaps; the removed columns are gone.
- Not seen: the due step's printed reason and the cache steps' "restored from key" log lines (GitHub's job logs need a token); cache use is confirmed from the repository's cache list (access and creation times).

### Phase 3 step 2: rules and data fixes (branch `phase3b`, 2026-12-18) — done, merged to main 2026-12-18

One commit per item (merge and deploy check below).

1. **Pending transfers** (audit #16, `b9baedd`): transfers already made for the next GW (`entry/{id}/transfers/`, event = next GW) are applied before anything else: squad, bank (+ selling price received − cost), selling prices of the new players, free transfers left and any hit; one line says which are included. The sidebar's FT box follows the estimate after them unless you typed a number. Checked with a synthetic Konsa → Gabriel: bank £4.4M → £0.7M, FT 1 → 0, Home "NO FREE TRANSFERS".
2. **Season start and January signings** (audit #21, `398908e`): an empty history no longer crashes training; v2 runs on last season's priors (its minutes models fall back to last season's start rate until 200 rows of this season exist, i.e. the GW1–2 deadlines). Players without history stay in the data with v2's number alone. Existing projections unchanged (identical precompute output for all 683 players). End-to-end tests: pre-season run, new signing.
3. **Per-90 share × fixtures** (audit #11, `7e8bbd0`): blank → 0, double → twice. Ranking test: no position significantly worse (DEF −0.0001, FWD −0.0006, intervals include 0; only 2025/26's doubles differ); replay −0.035 pts/GW (−0.31 to +0.17). Kept (MODEL_CHECK.md). The end-to-end test's strict xfail is gone and passes.
4. **DGW labels** (audit #15, `df3ac5d`): captain "DGW upside", podium, Monte Carlo table, lineup tag, Home's TC fallback and the Planner's move cards mean a double next GW (`transfer_maths.dgw_next`); the "DGWs" columns still count the 5-GW window.
5. **Position-aware difficulty** (audit #19, `3c90aca`): teams get an attack rating as well as a defence rating; GK/DEF fixtures use the opponent's attack, MID/FWD its defence (`fixture_difficulty`), in every per-player difficulty column and run label (labels binned within each side). Precompute writes `data/team_difficulty.json` (the workflow commits it); the Fixture Planner rates fixtures for attackers or for goalkeepers and defenders. Projections unchanged.
6. **Small fixes** (audit #23, `459b013`): Free Hit fallback points at blanks; head-to-head bonuses dropped; Refresh refetches only this user's team (per-session cache key); no file logging at import (`configure_logging()` in precompute and the app); `utcnow` replaced. Skipped `pulp.value(x) == 1.0`: it went with `fpl_phase4_optimizer.py` in step 1.

Results: full suite 183 passed (pytest exit 0). Every page with Team 5558831, no errors or slips; first load Home 5.1 s, My Squad 5.4, Fixture Planner 5.1, Transfer Planner 5.6, Scout 5.5, Season Tracker 11.5, AI Analyst 5.0; reruns 0.8–1.0 s (unchanged from step 1). `data/team_difficulty.json` appears after the next precompute run; until then the Fixture Planner uses FPL's ratings.

### Phase 3 step 2: merge and deploy check (2026-12-18)

- Pulled origin/main (one data commit, `3343769`, no conflicts), merged `phase3b` into `main` (`39d797b`); full suite 183 passed (pytest exit 0); pushed 18:20 UTC.
- Tests workflow on `39d797b`: passed.
- Live site, Team 5558831: all 7 pages without import or other errors, no reboot needed; new code live (Fixture Planner "Rate fixtures for" attackers / goalkeepers and defenders).
- No precompute run came in the 30 minutes after the push (GitHub started no scheduled run after 18:12). Manual run `50383253915` (20:36 UTC, `39d797b`, force on): succeeded in 53 s. Data commit `ad5c128`: `pipeline_meta.json` status "ready", warnings [], model_v2 "ok" (weeks 16–23, 683 players); both data files have `proj_gw16`–`proj_gw23` and `start_gw16`–`start_gw23` with no gaps (683 rows each); `data/team_difficulty.json` written (20 teams, defence and attack, home and away) and committed, so the Fixture Planner now uses position-aware ratings instead of FPL's.

### Overnight session (branch `overnight-1218`, from `phase3b`, 2026-12-18)

Plan, baseline and design notes: `docs/OVERNIGHT_PLAN_1218.md`. Report: `docs/OVERNIGHT_REPORT_1218.md`.

1. **Multi-week planner** (plan item B, audit #10 and #12): `planner.py`, one integer programme over the next 6 GWs (transfers, rolls, hits, free-transfer bank up to 5, Wildcard / Free Hit / Bench Boost / Triple Captain, hold values, a value for free transfers left), solved with HiGHS (`highspy`, new in requirements: PuLP's CBC hangs on it). Monotone transfers (no buying back inside the horizon) and chips pinned to chip_planner's weeks (Wildcard: next GW, its own solve) keep each solve ~2 s. Home's transfer card and the Transfer Planner's banner, top card and new week-by-week table read one cached result per rerun ("Use now: X pts over 6 GWs · Roll and make 2 next GW: Y"); the chip schedule on Home and My Squad is chip_planner's as the plan plays it. The fixed thresholds stay only as the fallback. Removed `transfer_maths.horizon_plans` (the old 2-week plan). Fixed the "two moves cost no hit" text. Tests: `tests/test_planner.py` (rules, chips, brute force on tiny cases). Replay vs the one-week rule (MODEL_CHECK.md): +0.48 pts/GW (−0.63 to +1.59) with 1 pt per free transfer left at the end (0 pts: +0.20, 2 pts: −0.15), so the planner's calls stay. Planner time for team 5558831: ~3.3 s (use and roll side by side), cached per team and data.
2. **Use Chips page** (new menu page): play or hold for each chip with a one-line reason (`planner.chip_calls`: the plan's captain and bench points in the planned week, the hold value no week beats, or the Wildcard plan's total vs the best without it); the Free Hit XI for a chosen GW (chip_planner's exact solver, `free_hit_pick`, which replaces `free_hit_total`) next to your XI; the plan's captain each GW with what a Triple Captain adds; the Wildcard squad (the planner's Wildcard plan) against yours; the plan's bench points per GW and the best bench upgrades before the planned Bench Boost (`planner.bench_upgrades`). No chip calls on backup-model data. Tests: `tests/test_use_chips.py` (Free Hit XI and Wildcard squad legal, calls, upgrades) and the page in the smoke list.
3. **Bench order and autosubs**: the bench is ordered for the most expected autosub points (`transfer_maths.best_bench`, goalkeeper last), computed exactly under FPL's autosub rules (`autosubs`, `autosub_points`: starters' absences per position × every bench outcome; checked against enumerating all 2^15 outcomes). A player plays with 1 − (1 − start chance) × 0.58 (0.58 of a regular's non-starts are 0 minutes, 2025/26). The XI total on My Squad and Season Tracker includes the expected autosub points (team 5558831: +2.3; ⓘ says so; cached per squad). A captain or vice-captain under a 75% start chance gets a warning on Home's captain card and My Squad's captain banner. Tests: `tests/test_autosubs.py`.
4. **Captain picks with ownership**: `transfer_maths.captain_picks`: a safe captain (the best scorer owned by 15%+; else the top scorer) and a differential (the best scorer owned by under 10%, only within 80% of the best captain's points), leaving out blanks and anyone under a 75% start chance. On Home's captain card and My Squad's captain banner; the ⓘ says ownership is only a stand-in for effective ownership. Team 5558831: safe Haaland (78% owned), no differential close enough. Tests: `tests/test_captain_picks.py`.
5. **Price watch** — backtested, not shown: FPL's bootstrap now has its own price-change progress and projections, but the data files never saved them, so there's no history to test them on; our estimate from saved transfers reaches at most 36% precision (strongest 50 rise calls) against the 70% bar (MODEL_CHECK.md). Kept: the selling-price rule as one function (`fpl_phase1_model.selling_price`, also used by the replay), the backtest script and its tests (`tests/test_price_watch.py`).
6. **AI Analyst fixes** (audit #20): context on expected_pts / pts_5gw and ownership from selected_pct; 0% players no longer treated as fit; captain news for the top 3 by expected points (ordered, not a set); the app's chip plan and the 2026/27 rules in the prompt; feeds fetched with a timeout and a slow source no longer holds up the answer; API keys redacted from logs; cache key with free transfers, bank and GW (and a cached answer keeps its real confidence); keys read when used (`analyst_status()`). Tests: `tests/test_analyst.py` (stub AI), each failing on the old code.

Review fixes (a separate strict review of the whole overnight diff): no "use" plan when the Free Hit is scheduled next GW; a Wildcard keeps its hold value while it can still be played after next GW; chips scheduled after the plan's 6 weeks stay scheduled; Home's transfer card text for Wildcard / Free Hit / borderline calls (`planner.first_week_line`); the Wildcard's gain on Home's chip card; the solver's errors caught; Use Chips' Free Hit solve cached; text slips. Full suite 239 passed; every page clean. Report: `docs/OVERNIGHT_REPORT_1218.md`.

### Overnight follow-up fixes (branch `overnight-1218`, rebased onto `main` 39d797b, 2026-12-18) — done, merged (`c4d4dd3`)

Not merged or pushed. One commit per item. Some of the report's numbers above are superseded here (planner speed and precision, Home's transfer card).

1. **Roll vs use precision** (`6514f06`): each solve stopped within 0.5% (~2 pts of ~360), more than many roll / use margins. Now HiGHS stops within 0.2 pts (`planner.GAP_ABS`, mip_abs_gap), and a call is close only when the runner-up's proven bound reaches the called plan's points (right even after a time-limit stop; limit now 20 s). Budget as one row per week in tenths (same plans). Team 5558831 (data of 3343769): use (−4 hit) 357.98 pts vs roll 356.32 over 6 GWs (objectives 365.37 / 363.64, bounds 365.55 / 363.83): USE NOW, not close; use solve 9.0 s, roll 7.2 s, 9.0 s side by side. 20 replay cases (`analysis/exp_planner_gap.py`): call = fully optimal call in 20/20 at 0.5% and at 0.2; 0.5% got the margin wrong by up to 0.84 pts, 0.2 by 0.00; 3.3 s a case (optimal 3.4, 0.5% 2.2).
2. **Speed** (`2a7c87d`): nothing got a 0.2-pt plan under 3 s (HiGHS options, heuristics off, 5 or 4 GWs, 3–4 per position: 3–7 s for the two solves; the budget makes it hard: unlimited money solves in 0.5 s). So the fallback: the plan is made only on the Transfer Planner and Use Chips, kept per team and data version (hash of squad, pool, bank, FTs, chips, chip weeks; 256 kept, shared by sessions). Home and My Squad show it once made, else the one-week call / chip planner's weeks and one line: "The 6-GW plan (rolls, hits and chips together) is made on the Transfer Planner." The AI Analyst uses it when it exists (no longer plans on a question). Note: before the plan exists Home can give a different call (tonight one-week BORDERLINE "Konsa → Gabriel", the plan USE NOW with 2 moves and a hit).
   Page times, first load / rerun in s (fresh process, the three versions interleaved, mean of 2):

   | Page | Delivered overnight (0.5%) | Item 1 only (0.2 pts) | After item 2 |
   |---|---|---|---|
   | Home | 10.9 / 1.1 | 15.4 / 1.0 | 5.6 / 1.0 |
   | My Squad | 10.8 / 1.2 | 15.6 / 1.2 | 6.2 / 1.4 |
   | Fixture Planner | 5.6 / 1.0 | 5.8 / 1.0 | 5.8 / 1.0 |
   | Transfer Planner | 10.7 / 1.2 | 15.9 / 1.2 | 16.2 / 1.1 |
   | Use Chips | 10.3 / 1.0 | 14.5 / 1.0 | 15.2 / 1.2 |
   | Scout | 5.8 / 1.0 | 5.6 / 1.0 | 5.6 / 1.0 |
   | Season Tracker | 12.4 / 1.0 | 12.4 / 1.0 | 12.2 / 1.0 |
   | AI Analyst | 5.4 / 0.9 | 5.6 / 1.0 | 5.4 / 0.9 |

   The Transfer Planner and Use Chips pay ~10 s once per team and data version; after that every page reads the stored plan (Home 0.9 s in the same session).
3. **Replay re-run** (`6c51bbf`, MODEL_CHECK.md): planner vs one-week rule, same starts, chips on and off: 1 pt per free transfer left +0.33 (−0.76 to +1.44), 10/20 better (was +0.48); 0 pts +0.13; 2 pts +0.08. New vs old planner cell by cell −0.14 (−0.71 to +0.41), 9/20 identical: noise. Kept the planner's calls and 1 pt.
4. **Price-change history** (`9a229d5`): precompute appends FPL's price fields to `data/price_changes.csv` each run, only values changed since the player's last row (cost, progress in whole percent, likelihood for 3 nights, locked); the workflow commits it; a failure never fails the run. Estimate 3–5 MB for the season (two bootstraps 38 h apart: 437 of 683 players changed, 11 KB). To-do added: backtest after GW25.
5. **Label** (`999fb93`): "60.4 xPts incl. autosubs" (My Squad) and "Starting XI xPts incl. autosubs" (Season Tracker); the ⓘ: "58.0 from your best XI plus 2.3 expected from autosubs: …".
6. **PLAN.md to-dos** (`53aa8de`): the Wildcard in later weeks; the planner's chip timing in the replay.

Results: full suite 245 passed (pytest exit 0); a clean venv from `requirements.txt` (+ pytest) installs highspy 1.16.1 and PuLP 3.3.0 and passes 245. Every page with Team 5558831 in one session, before and after the plan is made: no exceptions or slips.

### Overnight follow-ups, round 2 (branch `overnight-1218`, rebased onto `main` 6641cac, 2026-12-18) — done, merged (`c4d4dd3`)

Not merged or pushed. One commit per item.

1. **Hit margin** (`ff834dc`): a plan with a hit next GW must beat the best plan without one (a free transfer, or rolling) by `planner.HIT_MARGIN` points over the 6 GWs, else the call takes the best plan without a hit and says the hit was close; the plans' ⓘ explains it; the Transfer Planner can show "With the hit". Replay, margins 0 / 2 / 4 / 6 vs the one-week rule: +0.37, +0.37, +0.27, +0.25 pts/GW; vs no margin cell by cell +0.00, −0.10, −0.13 (intervals around 0): none clearly helps (it gains without chips, loses with them); kept 2 (MODEL_CHECK.md). Team 5558831 now: USE NOW with the free transfer (Konsa → Gabriel, 357.9 pts) over rolling (356.2); the −4 hit plan (357.7 pts, +0.4 on the objective) is under the margin and shown as close.
2. **Speed** (`169e60e`): every plan solved to 0.5% first, solved again to 0.2 pts only when another kind of plan's bound (less the margin for a hit) reaches the called plan's score; the no-hit plan solved alongside use and roll. Team 5558831: 4.2–4.5 s, no re-solve, the same call as solving everything to 0.2 (8.6–8.7 s). 20 replay cases: call = fully optimal in 20/20; 3.3 s a case (precise only 3.9, optimal 3.6); solved again in 3/20 (`analysis/out/exp_planner_stages.csv`).
3. **One answer** (`476cb00`): the quick plan doesn't get under ~3 s (4.3 s here for the fast solves alone; capped at 1–2 s its plans can't settle a call), so the fallback stays and is labelled: before the plan exists Home's card reads "Transfer · Quick check, this week only" with "Quick check, this week only: the best moves for next GW alone. The 6-GW plan … is made on the Transfer Planner." Once made, every page shows the plan (tonight both name Konsa → Gabriel: quick check BORDERLINE, plan USE NOW).
4. **Rounding** (`723fade`): the autosub part is rounded first and the XI part is the shown total less it: "60.2 xPts incl. autosubs", ⓘ "57.8 from your best XI plus 2.4"; the smoke test checks the sum as shown on My Squad and Season Tracker.

Page times, first load / rerun in s (fresh process, before = `793e372`, interleaved, mean of 2): Home 5.8 / 1.0 → 5.6 / 1.0; My Squad 6.4 / 1.0 → 6.0 / 1.0; Fixture Planner 5.4 / 1.0 → 5.2 / 0.9; Transfer Planner 13.8 / 1.0 → 10.2 / 1.0; Use Chips 13.4 / 1.0 → 10.3 / 1.0; Scout 5.7 / 1.0 → 5.7 / 1.0; Season Tracker 12.1 / 1.0 → 12.6 / 1.0; AI Analyst 5.2 / 1.0 → 5.4 / 0.9. No exceptions.

Results: full suite 250 passed (pytest exit 0). Every page with Team 5558831 in one session, before and after the plan is made: no exceptions or slips.

### Phase 3 finish (branch `overnight-1218`, 2026-12-18) — done, merged (`c4d4dd3`)

1. **Wildcard in later weeks** (rest of audit #10): besides next GW, the planner tries the Wildcard in one later GW: inside the horizon, up to its expiry, never a GW with another chip (nor next GW when a chip is scheduled then), the GW where the squad falls furthest behind the best XI its money buys (`planner.wildcard_later_week`, `chip_planner.free_hit_gain`, now shared with the chip planner). That plan gets its own solve with the Wildcard forced (an optional Wildcard week inside the other plans made each solve 2–4× slower: 17–42 s vs 7.5–9.5 s); it is classed by what it does next GW, so the hit margin and the bound checks apply. Keeping the Wildcard counts `chip_planner.WILDCARD_HOLD_VALUE` (+8, the replay's threshold; moved from the planner). Home's chip card shows the planned week and its gain (in the schedule, or the Wildcard card when it is the only chip, which replaces the old "3 injury risks → CONSIDER WC" rule); Use Chips shows the Wildcard squad for the planned or best week with the call and an ⓘ. Team 5558831 has no Wildcard; with one added it would hold (GW16 has the Triple Captain; best week GW20: 360.4 pts vs 357.9 keeping it, +8 kept); planner time +0.7 s with a Wildcard, unchanged without. Tests: later week planned when worth more, held under the hold value, never a chip week (and expiry), no hit in the Wildcard week.
2. **Chip timing in the replay**: the app's chip logic (chip_planner's schedule, the planner playing or holding) is now a replay strategy (`season_replay.replay(chip_rule=…)`, `analysis/exp_chip_timing.py`), compared with the fixed chip rules on the same 10 starts, chips on, planner transfers in both, the replay's last GW as the chip deadline. After the Wildcard fix below: app − fixed +0.71 pts/GW (−0.80 to +2.42), 2025/26 +0.59, 2026/27 +0.88: not worse, so the app's logic stays (not clearly better). The first run (−0.05) exposed the bug fixed below. MODEL_CHECK.md "Chip timing".
   Offline, the planner placing every chip freely (no schedule): free − app +0.48 (−2.01 to +2.36), not clearly better, and 44–79 s of solving per GW against 7–9 s: not wired in (Later).
3. **Live inputs (plan item C): checked, nothing built.**
   - *Player odds:* The Odds API lists EPL player markets (`player_goal_scorer_anytime`, `player_assists`, shots, cards) but "coverage is currently limited to US bookmakers", one match per request (`/events/{id}/odds`), 1 credit per market per region per match: anytime scorer + assists ≈ 20 credits a GW. The free plan's 500 credits a month would allow one fetch per GW (not every run), on top of the match odds (which come from football-data.co.uk first and cost nothing). But the history needed to validate it (two-season ranking test, paired replay) is on paid plans only, US books may not price every match, and no `ODDS_API_KEY` is set to test a call. An unvalidated adjustment to projections breaks the validation rule, so none was built.
   - *Team news:* no source with checked accuracy beats FPL's own news and chance of playing (which v2 already reads for return dates); predicted-XI providers publish only their own claims (e.g. Sportmonks' paid expected lineups, 84% for the EPL by its own count) or none.
   - Closed. Revisit only with a plan that includes historical player odds (to test them first). Sources: the-odds-api.com betting-markets page, v4 docs and pricing; Sportmonks' expected-lineups page.
6. **Python versions**: the Tests workflow now compiles every project file on Python 3.10, 3.11, 3.12 and 3.13 (`tests/test_syntax.py`, which only needs pytest: the other fast tests never import `fpl_dashboard.py`, which is how the 3.12-only f-string nearly reached the live app) and runs the fast tests on 3.11, 3.12 and 3.13. **3.10 can't install the requirements**: numpy 2.4.1, scipy 1.17.0, scikit-learn 1.8.0 and google-genai 3.11.1 need Python 3.11+ (PyPI `requires_python`; a 3.10 install fails on numpy). Checked locally (interpreters from `uv`): the compile test passes on 3.10–3.13 and fails on 3.11 with the f-string; 3.11 and 3.12 install `requirements.txt` and pass the fast tests (319 passed each). Not run on GitHub (nothing pushed).
4. **Free Hit budget in the planner: no fix needed, one known limitation.** The plan values a Free Hit week with today's money, and that is exact inside the model: prices stay at today's, so each sale adds its selling price to the bank and each buy moves money into a player worth what was paid; bank + squad value going into the Free Hit week equals today's (hits cost points, not money). Team 5558831's plans (use and roll, transfers in GW16–18, Free Hit GW19): £83.8M both ways, difference 0.00 (test `test_the_free_hit_budget_is_unchanged_by_the_plans_earlier_transfers`). The real gap is price changes, which the planner doesn't model at all: over every 3-week window since Nov 18 the squad's selling value fell £0.8–1.2M; £1M less costs the GW19 Free Hit XI ~0.6 pts (64.3 → 63.7). Stated in the plans' ⓘ ("Prices stay at today's for every GW …") and the Use Chips Free Hit caption ("at today's prices"). Tracked under Later.
5. **Hit-margin replay on the final code**: re-run on the committed planner (`6eb3ee1`), same starts, chips on and off: margins 0 / 2 / 4 / 6 vs the one-week rule +0.37 / +0.34 / +0.23 / +0.20 pts/GW; vs no margin −0.03 / −0.15 / −0.17, all intervals around 0. No clear preference, so 2 stays (MODEL_CHECK.md). A first attempt was stopped by memory (four replays plus tests): the planner now returns no plan instead of crashing, and the replay counts GWs without a plan (0 in all four runs). The replay script's player frame is now one function (`planner_frame`), shared with the chip-timing replay.
7. **Speed**: every page, first load / rerun, before (`4feac75`) and after (`b575032`), interleaved: Transfer Planner 11.4 / 1.1 → 11.2 / 1.1 s, Use Chips 11.0 / 1.0 → 11.0 / 1.0 s (not slower; the plan for team 5558831 4.4 s, no re-solve); the other pages within noise (Home 6.0 → 6.2, My Squad 6.4 → 6.6, Fixture Planner 5.6 → 5.9, Scout 5.8 → 6.1, Season Tracker 12.0 → 12.8, AI Analyst 5.4 → 5.4; reruns 0.9–1.2). Round 2's 10.2 / 10.3 s were on a quieter machine.

Audit fixes (Step 2):

- **One captain rule** (`planner.py`): the plan's next-GW captain is now the XI's top Cap EV player, the rule Home and My Squad use (`tm.pick_xi`), and its points follow; later weeks keep xPts (Cap EV exists only for next GW). Before, two close players could make Use Chips' Triple Captain table name a different captain than Home. Team 5558831: Haaland either way. Test `test_next_gws_captain_is_the_cap_ev_pick_as_on_home` fails without the fix.
- **Never the opposite call before the plan exists** (`fpl_dashboard.py`): Home's quick check used the one-week thresholds, which could say USE NOW where the plan says ROLL (or the reverse). Now, before the Transfer Planner or Use Chips has made the plan, Home's transfer card reads "QUICK CHECK" with the best single move and its next-GW gain, and no roll-or-use verdict; the chip card shows the scheduled chip as "TC GW16 · scheduled; the plan … decides play or hold" instead of "PLAY TC"; the captain isn't counted ×3 until the plan plays the Triple Captain; the AI Analyst's context says "no plan yet" rather than a verdict. Once the plan exists every page shows its call. The smoke test checks the card has no verdict and nothing reads "PLAY" before the plan.
- **No silent broad excepts** (27 places in the app, model, precompute, analyst and two scripts): each now catches the errors that can happen (e.g. `OSError`/`ValueError` reading the data files, `requests.RequestException` fetching match odds, `TypeError`/`ValueError` parsing numbers) and logs them; where users see something, one plain line (e.g. "The latest projections can't be read right now."). The match-odds fetch, which hid every failure, now says which source failed (without the key). `tests/test_no_silent_except.py` scans the code and fails on any broad except that only passes, continues or returns (27 before the fix).
- **A Wildcard expiring inside the planned weeks is played, not lost** (`planner._hold_value`): keeping it counted +8 whenever it could still be played after next GW, even when it expired inside the horizon, so the plan kept it until its week went to another chip and it expired unplayed (found by the chip-timing replay, item 2: 2026/27 start GW8 lost its Wildcard). It now counts 0, like every other chip: the plan plays it next GW or in its later week, whichever is better. Paired replay vs the old logic, same starts: +0.75 pts/GW (−1.38 to +3.10), 5 of 10 starts identical; not worse, kept. The test fails without the fix.
- **End-to-end scenarios** (`tests/test_smoke_scenarios.py`, smoke): one session per scenario goes Home → My Squad (before the plan) → Transfer Planner (makes it) → Use Chips → Home → My Squad and checks no exception or slip on any page, no verdict or chip played before the plan, then Home's call = the Transfer Planner's, a chip Home plays = Use Chips' call, Home's captain named on My Squad. Scenarios: 0, 1 and 5 free transfers; a transfer already made; files from before the last deadline (the app shifts to the live week and says so); backup-model data; a synthetic blank (Man City) and double (Arsenal) next GW (Haaland never captain). FPL updating stays `test_fpl_updating_shows_one_line_and_projections`. All pass.

Results: full suite 358 passed (33 smoke; pytest exit 0); a clean venv from `requirements.txt` + pytest (highspy 1.16.1) passes the same 358; every page with Team 5558831, before and after the plan, no exceptions or slips. Completion audit, one row per Phase 3 item with its evidence: `docs/PHASE3_REVIEW.md`.

Follow-up before the merge (2026-12-18):

- **Near-ties shown as a close call** (display only; the plan is unchanged, so no replay): when the use and roll totals are within 0.5 pts over the horizon (`planner.NEAR_TIE_PTS`), Home and the Transfer Planner say "CLOSE CALL – either is fine" with the difference to one decimal ("+0.1 pts for using now"; "Level on points" when it rounds to 0.0) instead of a firm USE NOW / ROLL, and show no confidence % or risk level; the plan shown stays the planner's pick. On stand-in data it had shown "Use now: 357.6 pts · Roll and make 2 next GW: 357.6 pts" with USE NOW and 76%. Team 5558831 today: 1.7 pts apart, still USE NOW. Tests: `test_plans_0_1_pts_apart_are_a_close_call_either_is_fine`, `test_a_near_tie_shows_a_close_call_without_confidence_or_risk` (both fail without the change).
- **Syntax test counts only tracked files**: it compiled every `.py` on disk, including the git-ignored local `config.py` (settings and keys, never committed), so it counted one more test locally than on a clean checkout. It now lists files with `git ls-files`. Full suite 359 passed (pytest exit 0).

### Phase 3 merge and deploy check (2026-12-19)

- Pull request #3 (`overnight-1218` → `main`, at `84a2ccd`): Tests run `50439625961` passed all 7 jobs (compile on Python 3.10, 3.11, 3.12, 3.13; fast tests on 3.11, 3.12, 3.13).
- Pulled origin/main (no new commits since `6641cac`, no conflicts), merged `overnight-1218` (`c4d4dd3`); full suite 359 passed (pytest exit 0); pushed 04:08 UTC. Tests run `50441506895` on `c4d4dd3`: all 7 jobs passed.
- Live site after the reinstall with highspy (no reboot needed), Team 5558831: all 8 pages (Home, My Squad, Fixture Planner, Transfer Planner, Use Chips, Scout, Season Tracker, AI Analyst) without import or other errors and without formatting slips; Use Chips in the menu; Home "USE NOW" once the plan exists, the Transfer Planner's call.
- Planner time on Streamlit Cloud (in an open session, the page's own load): Use Chips 4.2 s when it made the plan, 0.7 s rerun (old data); Transfer Planner 4.9 s when it made the plan for the new data ("Data Fresh (1m)"), 0.9 s rerun; a page reading the stored plan 0.7–0.9 s.
- No manual precompute run came in the 30 minutes after the push. Manual run `50445080638` (04:46 UTC, `c4d4dd3`, force on): succeeded in 47 s. Data commit `4beec22`: `pipeline_meta.json` status "ready", warnings [], model_v2 "ok" (weeks 16–23, 683 players); both data files have `proj_gw16`–`proj_gw23` and `start_gw16`–`start_gw23` with no gaps (683 rows); `data/price_changes.csv` written and committed for the first time (683 rows, one full row per player, 20.7 KB).
- **Phase 3 complete.** What's left waits on games or a trigger (lists below).

## UI audit and Phase 4 track 1

- **UI audit** (19 Dec 2026, staging, read-only): `docs/UI_AUDIT.md` (74 issues, benchmarks, redesign, plan), raw results `docs/ui_audit/results_*.json`, capture script `tools/ui_audit/capture.py` (setup in its docstring; `tools/ui_audit/requirements.txt`). Screenshots and run logs stay local (gitignored, ~87 MB).

### Step 1.2a: wrong data (branch `ui-1-2a`, merged into main 19 Dec 2026)

- [x] Item 0 records: audit files committed, screenshots/logs gitignored; I-DL-3's cause corrected (staging's data, not the scheduler); "Keep" section and the new track 1 order in the audit; Phase 4 objectives, track 1 order and the decisions waiting on Advait in this file; scheduler and staging ticked in "Left for Advait".
- [x] Two smoke tests made independent of the live chip plan (since GW16 the team's plan plays the Free Hit in GW17, so Home showed FREE HIT WEEK): the Home card regex reads the whole card; the near-tie test schedules no chips.
- [x] Item 1, no advice on default data (I-DL-1): every FPL call the advice depends on (bootstrap, fixtures, picks, history, transfers) now raises instead of falling back; the page shows one plain line ("FPL is updating after the deadline, back shortly." on a 503, "FPL isn't answering right now…" on a timeout, connection error or incomplete answer) plus the team-free top projections, and no transfer, captain or chip call. Removed defaults: `fetch_transfer_info` (bank 0, no chips, 1 FT, empty history), `build_chip_status`'s own history fetch and its "no chips" fallback (chips now always come from the one history call), the dashboard's chip fallback and `_history_ok`, `_pending_summary` (no pending transfers on a failed call), the selling-price fallback to current prices, the free-transfer estimate's guessed 1 FT and 0 transfers made. A history without its chips list is `FPLIncompleteAnswer`. Tests: `tests/test_no_default_advice.py` (history 503, transfers timeout, chips missing; each fails on the old code).
- [x] Item 2, raw HTML in banners (I-DL-2): a decision card with no risk or no confidence (a close call) left a whitespace-only line in its HTML; Markdown ends the HTML block there and shows the indented rest as a code block. New `ui_html.py` (pure, in `backend_reload.BACKEND_MODULES`): `html_one_line()` (strip each line, drop blank ones, join), `decision_banner_html()` (the card, always one line) and `safe_text()` (moved from the dashboard). Sweep of every multi-line HTML string given to `st.markdown`: only the decision banner had optional whole lines; the rest were safe but now also go through `html_one_line()` so a future optional part can't break them: entry-gate steps, top status bar, stat cards, Home deadline strip, My Squad bench cards, Transfer Planner before/after points block, transfer OUT and IN cards, Scout top picks. CSS `<style>` blocks are left as they are (a style block ends at `</style>`, not at a blank line). Tests: `tests/test_ui_html.py` (every banner variant: risk High/Medium/Low/none × confidence none/0/72 × with/without reasons; no blank or indented line), the near-tie smoke test checks the banner's source is one line (fails on the old code), and the every-page smoke test fails on any HTML with a blank line followed by an indented one. `tools/ui_audit/capture.py` flags any page whose visible text contains `<div`, `</div`, `<ul` or `<span` (`raw_html` per page, `raw_html_pages` per run) and takes `--url` (alias of `--base`; a local address skips the Cloud iframe path and the wake-up). Full suite 394 passed (pytest exit 0).
- [x] Item 3, one figure per chip and GW (I-CH-1/2). Source chosen: chip_planner's per-GW formula (`chip_planner.gw_chip_values`: Bench Boost = the bench of the best XI, Triple Captain = the captain's points, Free Hit = the best XI the money buys less the squad's own), because it is the calculation that picks the chip weeks and the only one that covers all three chips. Once the 6-GW plan exists, `planner.chip_plan_after` restates every figure in the plan's weeks with the plan's squad that GW (`planner.plan_squad_at`: today's squad and bank through the plan's moves) and the plan's captain (next GW's by Cap EV, as on Home); before the plan, the figures are today's squad. Every page says which ("with the plan's squad" / "with today's squad", `planner.chip_basis_text`). The planner's own `Week.bench_pts` / `captain_pts` are deleted: in a Bench Boost week all 15 players score, so its XI/bench split was arbitrary and Use Chips showed +16.3 for GW19 where the plan's bench is +14.1. My Squad's chip table, Home's chip card, Use Chips (play-or-hold, Bench Boost and Triple Captain tables, Free Hit "your XI") and the AI context (`chip_plan_summary(..., gains=True)`) all read the same restated values. Bench upgrades are worked out on the plan's squad for the Bench Boost GW, with the money it has left then. The Free Hit week box opens on the planned week. The AI Analyst never found the stored plan (its squad had the face/badge columns added before it looked: `ASSET_COLUMNS` are now left out of the plan's key), so its context said "NO PLAN YET" and had no chip figures. Chip weeks and every transfer, captain and chip call are unchanged on teams 5558831, 54837 and 863740 (the last two have no chips left). Full suite 403 passed (pytest exit 0). Tests: `tests/test_chip_figures.py` (schedule values unchanged, plan squad and bank, restated figures and basis, the plan's captain, a player the plan sells never in bench upgrades, and a smoke test that one figure shows on My Squad, Use Chips, Home and the AI context; each fails on the old code).
- [x] Item 4, Season "Last 5 vs Prior 5" (I-ST-1): it averaged the *next* GWs' fixture difficulty and built "What worked / What hurt" on it. Now `fpl_phase3_constraints.last_vs_prior` reads FPL's own per-GW rows (`entry/{id}/history/` "current", passed on as `transfer_info["gw_rows"]`), finished GWs only (the GW in progress has 0 points and no rank): average GW points (before hits), hits paid, average points on bench, overall rank at the end and its change from the GW before the period. "What worked / What hurt" is removed; the comparison returns as part of the season page (PLAN 4.12 updated). Team 5558831: GW11–15 44.0 avg, rank 2,867,401 (dropped 958,967) vs GW6–10 63.4 avg (climbed 2,305,777). Tests: `tests/test_season_periods.py` (finished GWs only, averages, hits, bench and rank on a fixed history, too few GWs; smoke: the page shows the new table and no fixture difficulty or worked/hurt; main fails it). Full suite 408 passed (pytest exit 0). Follow-up from the phone capture: the table is sized to its 2 rows (it kept the old fixed 360 px with 7 empty rows) and shows one decimal; `render_insight_table`'s default "normal" size passed `height=None`, which Streamlit 1.53 rejects (no page used it until now): it is "content" now.
- [x] Item 5, Fixture Planner presets and swing (I-FP-1/2). Presets now come from FPL's club codes (`teams[].code`, the same every season; `teams[].id` follows each season's alphabetical order): `fpl_phase2_fixtures.team_presets` with `TOP6_CLUB_CODES` (Arsenal, Chelsea, Liverpool, Man City, Man Utd, Spurs: "Top 6" had 5, it looked for "Tottenham") and `PROMOTED_CLUB_CODES` (Coventry City, Hull City, Ipswich Town; "Promoted / Budget" was last season's Burnley/Leeds/Sunderland and showed 2). Last season's club list is only in the git-ignored analysis cache, not in the app's data, so promoted is a named constant marked UPDATE EACH SEASON, and a test checks it against the cache when present. Position filter **removed**: it only ever narrowed "My Squad Teams" when no preset or custom teams were chosen (never, by default), and the "Rate fixtures for" choice already covers attack vs defence. Swing: one calculation, `fpl_phase2_fixtures.fixture_swing` (the last 2 GWs' average difficulty minus the first 2, blanks as the hardest), used by the Fixture Planner and the Scout compare (which had its own copy); the banner line now names the team whose fixtures get easiest over the window and explains the number (it was labelled "last2−first2" but computed average − next 2, and picked the team getting *harder*). Tests: `tests/test_fixture_presets.py` (Top 6 has the six clubs, promoted matches the fixed list, swing on and sorting a fixed example, smoke: presets track 6 and 3 teams, no position filter; main fails it: 5 and 2). PLAN 4.13's presets, filter and swing parts are done. Full suite 414 passed (pytest exit 0).
- [x] Item 6, the data label after a deadline (I-DL-3, label only). `ui_html.freshness_label`: "Waiting for new projections · updated 11h 5m ago" when the projections were made before the most recent passed deadline (`ui_html.last_passed_deadline`, from bootstrap's events), "Projections fresh · updated 4h 37m ago" otherwise, "Projections stale · …" past 30 h (the 30 h rule and the stale warning are unchanged). The age is in hours and minutes (`ui_html.age_text`) in the top bar, the Home deadline strip and the sidebar, instead of "Data Fresh (347m)"; waiting and "Data age unknown" show amber, not green, with the words saying it. `_freshness_label_tone` is deleted. This also does PLAN 4.9. Tests: `tests/test_freshness_label.py` (age text, made before and after the last deadline, over 30 h, the last passed deadline from events; smoke with the data's timestamp set before and after the live last deadline). Full suite 427 passed (pytest exit 0).
- [x] Reload list (review of 1.2a): `backend_reload.BACKEND_MODULES` was missing `planner`, which the dashboard imports and this step changed, so after the push Streamlit Cloud could keep the old copy and pages fail with missing-function errors. Now every local module the dashboard imports, directly or through another, is on the list in dependency order: phase 1, 2, 3, transfer_maths, chip_planner, planner, phase 7, ui_html (`config.py` is git-ignored and never deployed; `backend_reload` can't reload itself). New test `test_every_local_module_the_dashboard_imports_is_on_the_reload_list` follows the imports from `fpl_dashboard.py` and fails on a missing module (it fails on the old list). Full suite 429 passed (pytest exit 0).
- [x] Empty is not failed (review of item 1): only a failed call, a timeout, a 503 or a missing or malformed list now gives the "FPL isn't answering" view. Checked with fixed answers today: no chips played (`"chips": []`) and no transfers ever (`[]`) already loaded normally; a team that hasn't played a GW yet (empty `"current"`: it joined after the last deadline) did not: its picks for this GW are a 404, so the app said "No FPL team found", and the empty history would have read as an incomplete answer. Now the history is fetched before the picks; `fetch_transfer_info` raises `TeamNotStarted` (not a request error) for an empty `"current"`, and the page says "Team N plays its first gameweek in GW17. FPL shows your squad after that deadline (…), and your advice starts then" with the top projected players. `FPLIncompleteAnswer` now means a missing or wrong-type `"current"`/`"chips"`, a picks answer without `"picks"`, or a transfers answer that isn't a list. Tests: `tests/test_empty_answers.py` (unit and smoke; the not-started and malformed cases fail on the old code). Real teams, every page: 6624040 (16 GWs, no chips, no transfers), 2530830 (no chips), 11432068 (first GW in progress) load normally; 11452068 (starts GW17) shows the line above; no errors. Full suite 438 passed (pytest exit 0).
- [x] Staging (19 Dec 2026): origin/main then `ui-1-2a` merged into `staging` and pushed (`9b9e7de`, 19:34 UTC). The first load after the push failed with a TypeError in `planner.chip_plan_after` (the running app kept the old `planner`: its in-memory reload list didn't have it yet); Advait rebooted the app. Then `capture.py --url https://fplanalytics.streamlit.app --configs phone390,laptop1366 --only pages --no-controls`: every page on both sizes loads, no exceptions, no raw HTML, no console errors except the known player-photo 403s; first load 2.0 s phone, 1.4 s laptop. Waiting for Advait's check on phone and laptop before main.
- [x] **Main (19 Dec 2026)**: Advait checked staging on phone and laptop; the pull request's Tests check passed. `ui-1-2a` merged into main (`bf33e33`, no conflicts, no `data/` changes; full suite 439 passed, pytest exit 0), pushed 20:19 UTC. Advait rebooted the live app (fplanalyticsai: the old in-memory reload list lacked `planner`); it then loaded with no error. Precompute run by hand (force true): data commit `0e69fb9` at 20:25 UTC, status ready, warnings [], model_v2 ok, odds_source football-data (fixtures_with_odds 0, as before), 683 players. Live capture `--tag live-1-2a` (phone390, laptop1366; `docs/ui_audit/results_live-1-2a.json`): every page loads, no exceptions, no raw HTML, no console errors except the known player-photo 403s; first load 2.5 s phone, 2.1 s laptop. Every page with Team 5558831 on main: no exceptions, errors or slips; first load / rerun Home 5.6/0.9 s, My Squad 1.3/1.1, Fixture Planner 1.0/0.9, Transfer Planner 3.4/1.2, Use Chips 1.3/1.1, Scout 1.0/1.0, Season Tracker 7.1/1.0, AI Analyst 0.9/0.9. Every capture run from now on uses `--tag`, so it never overwrites earlier screenshots or results (the untagged staging run overwrote the audit's local screenshots; its `results.json` was deleted). Staging then matched to main; branch `ui-1-2a` deleted. **Step 1.2a is done; next is 1.2b.**

### Track 1 step 2: honest numbers and the new look (branch `ui-2`, merged into main 20 Dec 2026)

- [x] Item 0, the plan: the new track 1 order (steps 1–9 under "Track 1 order" below and in `docs/UI_AUDIT.md` section 6); "removing every confidence %" decided yes; the deferred "confidence % from the single best move" (`docs/PHASE3_REVIEW.md` R7, there was no such item in this file's Later list) closed, because the % is removed and the transfer box gives the call's margin from the plan instead; "the track 2 rebuild" is now "Railway and a rebuilt front end: consider after track 1"; hosting stays on Streamlit Community Cloud until then.
- [x] Item 1, no made-up confidence or risk figures (I-HO-6, I-MS-5, I-SC-5). Deleted: `compute_transfer_decision_confidence` (Home's "Confidence X%" caption, the Transfer Planner's confidence), `compute_fixture_decision_confidence` (Fixture Decision), `_fixture_confidence_and_swing` (the compare's), `ui_html.CONFIDENCE_HELP`; the decision card takes no confidence or risk any more (`ui_html.decision_banner_html(title, action, reasons)`, one neutral style); My Squad's Bench Boost score, thresholds, risk, confidence, "Bench EV (reliability-weighted)" reasons and its four stat cards (Bench EV, Raw xPts, Avg Reliability, Bench Blanks); the `captain_confidence` column, the captain risk from reliability, "Conf X%" on the captain card and podium, and the hand-made "Upside" score (xPts + 0.5 × DGW − 0.35 × blanks) on the banner, podium and matrix (its y-axis is now xPts); Scout's grouped bar chart and the 0.6 × xPts + 0.4 × difficulty "Comparison Verdict" with its % and risk. Reasons from the result behind each call instead: the transfer call's first reason is its margin over the alternative (`planner.call_margin`: "Beats rolling by 1.5 pts over 6 GWs", on the plans' points, or on the planner's objective with "counting the free transfers and chips it keeps for later" when the called plan scores fewer points; none for a near tie, where "CLOSE CALL" says it); the captain's is the gap to the next best on the score the pick is made on (`tm.captain_margin`, Cap EV, via `tm.captain_score`, which `pick_xi` now uses too). My Squad's Bench Boost box shows `planner.chip_calls`' call and figure with its basis, the same as Use Chips and Home. Scout compare: side-by-side rows, each in its own units, ✓ on the better one, and plain facts on 5-GW points and points per £m (`tm.compare_players`). The AI context carried none of the removed figures. Tests: `tests/test_honest_numbers.py` (margins equal the plans' differences, captain gap, compare rows and facts, no "Confidence"/"Conf "/risk label on any page for teams 5558831, 54837 and 863740 before and after the plan, My Squad's Bench Boost box = Use Chips; the page tests fail on the old code).
- [x] Item 2, one availability figure (I-MS-2). Every player card shows one minutes figure, the start chance ("Starts 85% ⓘ", `ui_html.start_text`), plus FPL's own chance of playing next GW only when FPL flags the player, worded as FPL does ("75% chance of playing", `ui_html.fpl_flag_text`), both from `ui_html.availability_html` via the dashboard's `start_badge_html`. A missing start chance shows "Starts —", never 100%. Removed as labels: "Full X%" and the Red/Amber/Green badge on the bench cards (where `... or 1.0` turned a 0% into 100%), "Reliability X%" on the captain podium, "X% reliability" on the VC box (from `tm.reliability`, a different source; the VC pick itself is unchanged), the captain matrix's "Reliability (p_plays_full)" axis (now the start chance), Scout's Safety mode "X% reliability" label, and Home's unused `cap_df_home["reliability"]` with its `fillna(1.0)`. Scout's Safety mode now ranks by xPts × the start chance (was xPts × p_plays_full with missing values as 100%), so its top picks can differ; a player without a start chance isn't ranked. Home's attention lines use FPL's wording ("Saka: 25% chance of playing."). The AI context lists "Starts:85%" (was "Full:85%"). Tests: `tests/test_availability.py` (0% never 100%, missing shows "—", at most the start chance plus FPL's flag, no "Full"/"Reliability" on Home, My Squad, Transfer Planner and Scout's Safety mode; the page test fails on the old code for My Squad and Scout).
- [x] Item 3, wrong and duplicate sections (I-MS-4, I-MS-6, I-ST-4). Deleted from `fpl_phase3_constraints.py`: `run_monte_carlo_captain` (treated the triangular mode as the mean; the captain's range comes back in the Team step after the calibration check), `get_captaincy_differential_analysis` (averaged your own squad, not the field; the safe and differential captain picks answer that question), `get_squad_value_breakdown` and `MONTE_CARLO_N`, with the empty section headers between them; nothing else used them (not the AI Analyst, precompute or a test). My Squad: the two expanders and "Sell Price Breakdown" (it read `buy_price`/`current_price` columns that never existed) removed; "Money available, player by player" lists Bought, Now and Sells for for all 15. Season Tracker: "Manager Scorecard" removed (the same % good as "Over 3 GWs", which keeps its explanation); its colour thresholds (55% / 40%) went with it. Tests: `tests/test_removed_sections.py` (the functions are gone; My Squad shows none of the three and a full money table; Season shows the 3-GW rate once; each fails on the old code).
- [x] Item 4, the new look part 1 (I-SH-1/3/4/5/13/14, I-HO-2/5, I-EN-3). New `.streamlit/config.toml`: a dark theme (the app's teal `#27e8a7` as primary, its navy background, surface and text) and a light one (the app's light background, surface and text, with the teal darkened to `#0A7354`, 5.1:1 on the background); Streamlit 1.53 supports both, so the app follows the device's light or dark mode and Streamlit's own menu can switch. The app's CSS follows the same choice (`active_theme()`, from `st.context.theme`), so its own light/dark toggle was redundant and is **removed** (with its CSS and the dead "theme capsule" CSS); the light palette's maroon primary and accents became the teal (no red accents). `initial_sidebar_state="auto"` (phones open on the content). The styles are injected before the entry gate (no white first screen); the entry screen's step numbers and the primary buttons' labels now read on both themes (the label took the page text colour). The page hero cards and the top bar's chips are gone (deleted: `render_page_hero`, `render_top_status_bar`, `get_current_page_title`, the shell CSS); one header line instead (`ui_html.header_html`): page, team name from `entry/{id}/` (`fpl_phase1_model.fetch_entry`, cached an hour; "Team 5558831" when it fails; the ID is the name's hover text), GW, the deadline in the viewer's time zone (`st.context.timezone`) with a countdown, amber under 24 h and red under 3 h (`ui_html.deadline_status`), bank and free transfers, and the data status from 1.2a. Home's deadline strip is removed (`render_home_deadline_strip`, its first-fixture name and UTC time): the header says all of it. "Always verify bank balance…" is no longer under every page; Settings says it once. Known gap for the type and colour step: some labels use fixed dark-theme colours (e.g. Home's chip card and My Squad's info strip, `#D5A46A`/`#BFB48F`) and read faintly in light mode. Tests: `tests/test_header.py` (countdown text, the deadline in a time zone and its tones, the header's parts and the ID fallback, config.toml's themes with no red, every page has one header and no hero, top bar or bank footer, Home has no old strip, Settings has the reminder). `tools/ui_audit/capture.py` now closes the sidebar on phones only when it's open (it starts closed now; clicking its off-screen button timed out). Full suite 469 passed (pytest exit 0). Follow-up from the light-mode screenshots: player names on the My Squad pitch (always dark green) were dark text in light mode; they're fixed to the pitch's light text, and the "Starts X%" badges off the pitch take the theme's colours instead of the pitch's pale blue.
- [x] Checks for step 2 (19 Dec 2026, local run of `ui-2`, the same data as main): every page for teams 5558831, 54837 and 863740 loads with no exception, error box or formatting slip, first load and rerun the same as main within noise; `capture.py --tag ui-2` (phone390, laptop1366 and both dark) shows no console errors (only the known player-photo 403s), no raw HTML and no "Confidence" on any page, and Home's transfer, captain and chip cards are all on the first screen at 390 × 844 in light and dark (`results_ui-2.json`; laptop1366 and phone390-dark were read before the app had rendered and re-run as `results_ui-2-rerun.json`). Main vs branch for the three teams: the transfer, captain and chip calls and the planned moves are identical; the figures that differ are only the displays these items target (confidence/risk lines, the margin lines, My Squad's Bench Boost box and captain reasons, the removed sections, the header and labels).
- [x] Review follow-up 1, dark for everyone until step 3: light mode still had fixed dark-theme colours that read faintly (Home's chip line, My Squad's info strip), so `.streamlit/config.toml` has one dark `[theme]` again (no light/dark pair, so Streamlit doesn't follow the device) and the app's CSS uses `APP_THEME = "dark"` (`active_theme()` deleted). The light colours are recorded under step 3, which brings light mode back. Checked with a phone in light mode (WebKit, 390 × 844): the Streamlit header and the app are `#090e1a`, the primary button teal, and no element uses Streamlit's red (`#ff4b4b`), on the entry screen and Home. Test: `test_config_toml_is_dark_for_everyone_with_the_apps_teal` (fails on the light/dark config).
- [x] Review follow-up 2, plain words: My Squad's captain lead is "2.5 ahead of Ødegaard, the next best" with an ⓘ: "The captain score: double his projected points, plus a little for a wider range of outcomes." (`ui_html.captain_gap_text`; decision cards take a (text, help) reason for the ⓘ); the same on the captain stat card; the box's first line says "captain score 13.2" instead of "Cap EV 13.2 (adds a ceiling bonus)". Every other line this branch added, checked for jargon: Scout compare's "xPts next GW" row is "Projected points next GW", and the captain chart is "Captain options: projected points vs start chance" with a "Projected points next GW" axis; the rest is plain already ("Beats rolling by 1.1 pts over 6 GWs", "Starts 85%", "75% chance of playing", the header's "1 FT" is FPL's own short name). Tests: `test_the_captain_gap_in_plain_words`, `test_a_reason_can_carry_an_info_mark_with_its_explanation`, smoke `test_my_squads_captain_lead_is_in_plain_words_with_an_info_mark`.
- [x] Review follow-up 3. Two changes beyond the step's list, **kept**: (a) the hand-made "Upside" score (xPts + 0.5 × a double next GW − 0.35 × blank GWs) is removed from the captain banner, the podium and the captain chart, because it was another made-up figure with no test behind it, the step's aim was no made-up numbers, and the captain is picked on the captain score, which the banner now explains; (b) Scout's Safety mode ranks by projected points × the start chance next GW (was × p_plays_full, with a missing value counted as 100%), because the start chance is the one minutes figure every card now shows, and ranking on a different one would contradict the cards. Safety leaves out players without a start chance: none today (683 players, all with a GW17 start chance; 189 have 0% and are ranked last, not left out), so the count can't say whether any are likely starters (the data's `likely_starter` counts a missing start chance as a starter). When any are left out, the page says so in one line ("3 players have no start chance yet, so Safety leaves them out.", `ui_html.safety_left_out_text`). Also logged: the AI Analyst's "Sources & Confidence" follow-up under Later. Tests: `test_safety_says_how_many_it_leaves_out`, smoke `test_scout_safety_says_when_it_leaves_players_out` (a data copy with three start chances removed). Full suite 475 passed (pytest exit 0).
- [x] Staging (19 Dec 2026): origin/main (no new commits) then `ui-2` merged into `staging` and pushed (`9f49bf3`, 23:30 UTC); it redeployed with no error (no reboot needed: the reload list had `planner` since 1.2a). `capture.py --tag staging-2` (phone390, laptop1366, phone390-dark, laptop1366-dark; `results_staging-2.json`): no exceptions or error boxes, no raw HTML, no console errors except the known player-photo 403s, no "Confidence" on any page; Home's transfer, captain and chip cards on the first screen in every config; Home's first load 1.98 s phone, 1.34 s laptop, 2.41 s phone dark, 1.28 s laptop dark (all under 5 s; 3.1–4.2 s wall clock from the request); other pages 1.3–2.9 s on laptops, 2.5–5.8 s on phones (time from the menu tap, slowest My Squad, as on live-1-2a). Waiting for Advait's check on phone and laptop.
- [x] **Main (20 Dec 2026)**: Advait checked staging on phone and laptop. **Replay check first** (the captain score moved into `tm.captain_score` and the margin lines were added; neither may change a decision): the paired season replay of the app's decision logic (`analysis/exp_chip_timing.py`'s `app` rule: `chip_planner.plan_chips` + `planner.plan_team`, each week's first moves and chip played; 2025/26 starts GW4, 8, 12, 16, 20, 24 and 2026/27 starts GW4, 6, 8, 10: 186 GWs) with main's modules and with `ui-2`'s, plus main against main as the control. Both: 11,341 pts each side, 0.0 pts difference per start (95% interval 0.0 to 0.0), and the same transfers, hits, chips, captains, squad, XI, roll/use call and plan totals every week. The replay picks its own captain, so `tm.pick_xi` was also run on 1,500 random squads (750 with Cap EV, 750 picked on xPts): the same captain, vice-captain, XI, bench order and totals under both. The first attempt was unusable: with 9 replays at once the planner's 20 s solve limit was hit ~100 times per run, and even the control differed (from 2025/26 start GW16, GW21); re-run with the limit lifted in the scratch wrapper, 6 at a time: 0 limit hits. **For future replays**: lift the limit (or run few enough at once that no solve reaches it) and always run the control. Pull request #5: Tests passed. `ui-2` merged into main (`94f4e0a`, no conflicts, no `data/` changes; full suite 475 passed, pytest exit 0), pushed 01:09 UTC. No reboot needed: as a light-mode phone (phone390) the live app showed the new header, a dark header bar and app, the teal button, no red and no error, so the redeploy read the new `.streamlit/config.toml`. Precompute run by hand (force true): data commit `3073e9b` at 01:12 UTC, status ready, warnings [], model_v2 ok, odds_source football-data (fixtures_with_odds 0, as in every run since at least 19 Dec), 683 players. Live capture `--tag live-2` (phone390, laptop1366 and both dark; `docs/ui_audit/results_live-2.json`): no exceptions or error boxes, no raw HTML, no "Confidence", no console errors except the known player-photo 403s (Chromium reports them as ERR_BLOCKED_BY_ORB); Home's three cards on the first screen in every config; Home's first load 2.4 s phone, 2.1 s laptop, 2.8 s phone dark, 2.1 s laptop dark (3.7–4.6 s wall clock); other pages 1.5–4.7 s on laptops, 2.6–6.6 s on phones (from the menu tap, slowest My Squad). Every page with Team 5558831 on main with the new data: no exceptions, errors or slips; first load / rerun Home 6.5/0.8 s, My Squad 1.4/1.0, Fixture Planner 0.9/0.9, Transfer Planner 3.6/1.2, Use Chips 1.2/1.0, Scout 0.9/0.9, Season Tracker 7.7/0.9, AI Analyst 0.7/0.7. Two older slips seen, not from this step: the Transfer Planner's hits tab, with no move worth a hit, says "none beats your best free move: +1.2 pts next GW, +4.3 over 5 GWs, next GW or over 5 GWs, after the hit." (since `c5ee7ad`), and the captain card's reason line is cut off on laptop Home (as on staging-2): for the Transfers and Home steps. Then staging matched to main, branch `ui-2` deleted. **Step 2 is done; next is step 3.**

### Free Hit squad (before GW17) (branch `fh-squad`, from main `1a7d910`, 20 Dec 2026)

Side step before track 1 step 3: the Free Hit on Use Chips becomes the full 15 you'd enter in FPL, picked better, with how it did afterwards. Must be live before the GW17 deadline (Sat 26 Dec, 11:00 UTC). Minimum to ship: items 1 and 4.

- [x] Item 1, the full 15, with the captain and vice-captain (**revised after item 3**). What's live: `chip_planner.free_hit_pick` keeps the old XI pick (`free_hit_xi`: the best XI by projected points, players over 0.5, within the budget less `FH_BENCH_RESERVE` £17.0M, 3 per club) and completes it to 15 with the best bench the money left buys (`free_hit_bench`: the most projected points, 2/5/5/3, 3 per club with the XI, players under 0.5 included); the budget is the squad's selling value + bank. If no legal bench fits what the XI leaves, the XI leaves £0.5M more until one does (`FH_RESERVE_STEP`, up to 10 steps; the replay's 2025/26 GW5 needed one). Captain, vice-captain and bench order are Home's (`tm.set_xi`, split out of `tm.pick_xi` so a given XI gets the same rules: captain by Cap EV, vice by `tm.vice_captain` = the best of the rest by points × chance of playing, so Use Chips and My Squad agree, bench in autosub order). `chip_planner.gw_view` shows a later GW as it stands (its points, start chance, blanks, a Cap EV from its points). One pick a GW: `plan_chips` keeps them (`chip_plan["free_hit"]`), the planner reuses them (`plan_weeks(free_hit=…)`; before, every plan it solved re-picked the XI) and counts a Free Hit week's bench at the bench weight like its other weeks (`BENCH_WEIGHT` moved to `transfer_maths`), and Use Chips shows the same pick. **What was tried first** (commit `79c949e`): all 15 in one HiGHS solve, the captain inside it (Home's rule as linear constraints over the top 40 by captain score; over all 683 players a solve took 10–14 s), the bench at the 0.1 weight; item 3's backtest scored it −0.34 pts/GW against this pick, so it isn't used (deleted). Not taken from the planner's Wildcard builder either: it builds from a shortlist (5 per position + 1 cheap) and picks its captain on points before swapping in Cap EV. `analysis/exp_chip_hold.py` and `exp_fh_shrink.py` call `free_hit_pick` now (their recorded results came from the XI-only pick). Tests (`tests/test_free_hit_squad.py`): a legal squad (counts, clubs, formation, budget, the XI within budget less the reserve, bench order); captain and vice by Home's rule; on a fixed pool the XI is the best by points and the bench the best £17.0M buys, a 0.3-pt forward included; a bigger reserve when no bench fits (and no squad rather than 11 when none does); a given XI kept when scoring; nothing fits; the budget; a later GW's view.
- [x] Item 2, autosubs counted. `tm.expected_points` (new): `pick_xi` plus the expected total = the XI's points (a blank 0) + the armband (`tm.armband_points`: the captain's points once more, or the vice-captain's when the captain doesn't play, from the captain's chance of playing: `pts_c + (1 − play_c) × pts_v`) + the expected autosub points with the bench in autosub order (`tm.best_bench`, the exact autosubs). The Free Hit squad's `FreeHitPick.total` and your own squad in the comparison (`chip_planner.gw_chip_values`, which the schedule, My Squad, Home and Use Chips read) are both scored this way, so the Free Hit gain is like for like (before: the XI with its top scorer twice on both sides, no autosubs, no vice). The planner still values a Free Hit week on its own basis (`FreeHitPick.points`: the XI with the captain twice, the bench at the bench weight), like its other weeks. My Squad's "incl. autosubs" XI total (`tm.xi_total_and_range`) is unchanged: it doubles the top scorer and has no vice term, so it can differ from Use Chips' "your XI" by a few tenths; making them one figure is for the Team step. Tests (`tests/test_free_hit_squad.py`): the Free Hit total = XI + armband + autosubs with the bench in its best order; the armband (a sure starter, a 50% starter: +29% of the vice, a blank captain: the vice, no vice); the gain = the two totals' difference; all 3 fail on item 1's code.
- [x] **Item 3, backtest** (`analysis/exp_fh_squad.py`, 20 Dec 2026). For every GW the season replay covers (2025/26 GW4–38, 2026/27 GW4–15: 47 GWs; the frozen snapshots, 2026/27 GW16–17, weren't finished weeks), a squad from that week's projections (`pred_app`) and prices with £100.0M, scored with actual points: the XI, the captain once more (the vice if the captain played 0 minutes), FPL's autosubs (`tm.autosubs`); start chance = the minutes model's 60+ minutes chance (`p_60`). Three runs at a time; 0 solves hit a time limit; the control (pick vs pick) is exactly 0 in all 47 GWs. **The joint 15-man solve vs the pick: −0.34 pts/GW (95% interval −2.49 to +1.81; 2025/26 −0.29, 2026/27 −0.50; joint better in 14 GWs, the pick in 17), projected +0.35/GW**, so it isn't used. Where: the joint solve's XI scored ~0.7 less and its autosubs ~0.3 more (its bench weight moves money from the XI to the bench); the captain was the same in 96% of GWs (the replay data has no Cap EV, so both captain the top projected). The first run said −0.32 (−2.44 to +1.81): its old side had one illegal week (2025/26 GW5, a £104.5M squad: no bench fit the £17.0M the XI left and the script didn't check the solver's status); the app's pick now leaves more money in that case, and the re-run with the final pick reproduces the old side in every other week (the same XI, captain, vice, bench and actual points). Chip weeks with the same data (items 1–2 version): unchanged for 5558831 (Free Hit GW17, Bench Boost GW19); 54837 and 863740 have no chips; every transfer, captain and chip call on the three teams matched main.
- [x] Items 4 and 5, the entry list with minutes risk and ownership (one commit: item 4's rows already carry the start chance, FPL's flag and ownership; item 5 adds the rotation risk in words and the live sources). Use Chips' Free Hit section lists all 15 as you'd enter them in FPL (`chip_planner.free_hit_rows`): the XI in GK, DEF, MID, FWD order, then the bench (goalkeeper, then the outfield subs in autosub order), each with name, FPL's short club, price, projected points, the start chance from the projections ("Starts 85% ⓘ"), "rotation risk" in words under the app's likely-starter line (`tm.VALUE_MIN_START`, 60%), FPL's chance of playing from bootstrap (live, so news after the last data run shows; only for a Free Hit next GW, the week FPL's flag is about), FPL's selected-by % (live; display only, it doesn't change the pick), C and V, and "keep" on players already in your squad (the plan's squad that GW). Above it (`chip_planner.free_hit_summary`): the projected total with the captain and autosubs against your own XI scored the same way, with an ⓘ; cost against budget and the money left; the changes from your squad; "Prices as of the last FPL update (Xh Ym ago)" (the data run's FPL prices) and, under £0.3M left (`FH_PRICE_MARGIN`), one line that an overnight price rise could push it over. A plain-text copy (`ui_html.free_hit_copy_text`) in an expander, with Streamlit's copy button. The list is two short lines a player (`ui_html.free_hit_list_html`), no table and no fixed widths, so it reads on a 390 px phone without sideways scrolling; the old side-by-side "Free Hit XI / Your XI" tables (cut off on phones, audit I-CH-3) are gone. `tm.POS_SHORT` replaces two inline copies of the position short names. My Squad's chip caption says the Free Hit is the best squad, both sides with the captain and autosubs. Tests: `tests/test_free_hit_entry.py` (FPL's order, one C and one V, keep, short clubs; rotation under 60%, FPL's flag (100 = none), live ownership over the data's; the figures above the list and the £0.3M line; the HTML has no table or fixed width and says the risks in words; the copy text has all 15; smoke: Use Chips shows the list, the cost line, the price note, a 15-line copy, and its gain equals the Free Hit chip call's).
- [x] Item 6, why this week. Under the list, a small table of the Free Hit and Bench Boost gains for each GW left before they expire (GW17–19), ▶ on the week each is planned for (`chip_planner.chip_week_rows`, `ui_html.chip_weeks_html`), from the chip plan's values as the plan plays them: the same figures and basis as My Squad's chip plan and Home's chip card. Tests: the rows stop at the expiry and mark the planned weeks; smoke: the planned Free Hit week's figure is the gain above the list.

## Season-start updates (each summer, before the GW1 deadline)

Values that are right for one season only; check each against FPL's 2027/28 game before GW1.

- [ ] `fpl_phase2_fixtures.PROMOTED_CLUB_CODES`: the clubs promoted into the new season, as FPL club codes (`teams[].code`); 2026/27 is Coventry City (9), Hull City (88), Ipswich Town (40). `tests/test_fixture_presets.py` checks it against last season's `teams.csv` in the local analysis cache when that's present (update the test's fixed team list too).
- [ ] `fpl_phase2_fixtures._WILDCARD_SPLIT_GW` (20): the GW the second set of chips starts; check FPL's chip rules.
- [ ] Rules text that names the season: `fpl_phase7_analyst.py` (`FPL 2026/27 rules: …`), the Team ID help on the entry screen (`fpl_dashboard.py`, "Steps (2026/27 Season)") and `fpl_model_v2.py`'s scoring block ("2026/27 scoring").

## Waiting on real games

- [ ] **First tracking score, after GW16 is played and scored**: Season Tracker's Model tab and `data/model_tracking.csv` (P1.1) get their first row; check the ranking and error by position against the two-season averages.
- [ ] **4-weeks-ahead tracking, after GW19**: the first GW whose projection was saved 4 weeks before (`proj_plus4`) is scored.
- [ ] Re-test items 4 and 5 (commits 0153255 and 0887595) after GW25, when this season's replay covers more weeks. (moved from Phase 2)
- [ ] Once a month (next: mid-January, after GW21): `.venv\Scripts\python analysis\retune.py --refresh`. It refits the rescale, the mix weights and the scale per week ahead (`HORIZON_SCALE`, from a re-run of the multi-week backtest) on 2025/26 and this season pooled and writes `analysis/out/retune_report.md`. Also re-check the Free Hit ratio (`analysis/exp_fh_shrink.py`). Apply a proposal only if it passes the ranking test (no position worse) and the paired replay. (moved from the wrap-up; first after GW21)

## Later (deferred, each with what triggers it)

- [ ] Price watch (replaces the paused price model; until then price predictions stay hidden). Overnight task 5: backtested, below the 70% bar, not shown. Since Dec 18 precompute saves FPL's own fields each run (`data/price_changes.csv`, see below). Trigger: after GW25 (next line).
- [ ] After GW25: backtest Price watch on `data/price_changes.csv` (FPL's progress towards a change, in whole percent, and its likelihood for each of the next 3 nights; cost shows when a change happened; read with `groupby("player_id").ffill()`). Show it only if it reaches the 70% bar. Check the file's size after a week of runs: estimated 3–5 MB for the season.
- [ ] **Price changes in the planner**: prices stay at today's for every planned GW (a Free Hit week's money can be ~£1M less after 3 weeks, about half a point; Phase 3 finish item 4). Trigger: Price watch passing its backtest, then feed its predictions in.
- [ ] **Live player odds (plan item C)**: revisit only with a source that has historical player odds to test first (a paid The Odds API plan, or another). Trigger: such a source.
- [ ] Later: add ODDS_API_KEY as a GitHub secret, then confirm pipeline_meta.json shows odds_source as The Odds API with fixtures_with_odds above 0. Trigger: Advait adds the key (also under Left for Advait).
- [ ] **Wildcard weeks**: the planner tries the Wildcard next GW and in one later GW (the week the squad falls furthest behind); letting it pick any week made each solve 2–4× slower. Trigger: a faster model (e.g. a better formulation of the budget, which is what makes the solves slow).
- [ ] **Free chip weeks**: letting the planner place every chip in any week scored +0.48 pts/GW over the app's chip logic in the replay (−2.01 to +2.36, not clearly better) at 44–79 s a GW. Trigger: a faster model and a re-run showing a clear gain.
- [x] **Planner time on Streamlit Cloud** (measured 2026-12-19, see "Phase 3 merge and deploy check"): Transfer Planner 4.9 s when it makes the plan, 0.9 s rerun; Use Chips 4.2 s / 0.7 s. The Transfer Planner's first load is ~10 s locally (the plan ~4–5 s); measure on the live site after the merge. Trigger: the merge of `overnight-1218`.
- [ ] **Triple Captain figure before the plan exists** (from step 1.2a item 3): until the 6-GW plan is made, the Triple Captain figure for next GW counts the squad's top scorer (`chip_planner.gw_chip_values`, the schedule's rule), while Home's captain uses Cap EV; once the plan exists both use the plan's Cap EV captain. Changing the schedule's rule changes which week chip_planner picks for the Triple Captain, so it needs the paired season replay against the current rule (same starts) first; keep it only if it passes. Trigger: the next decision-logic replay session.
- [ ] **AI Analyst's "Sources & Confidence"** (from track 1 step 2): its score (`fpl_phase7_analyst.build_source_confidence`) is a keyword count over the news it fetched (the strongest injury or fitness word per source, e.g. "ruled out" 1.0, "doubt" 0.5, "fully fit" 0.9, scaled by the number of sources, +10 per high-trust and +4 per medium-trust source, capped at 95; HIGH ≥ 75, MEDIUM ≥ 50), not a measure of how right the answer is. Replace it with plain facts: how many sources, which ones, and what they say. Trigger: the AI Analyst gets a key (`GROQ_API_KEY`).
- [ ] **Likely-starter flag** (from track 1 step 2): the data's likely-starter flag counts a missing start chance as a starter (`transfer_maths`: `likely_starter = start.isna() | (start >= min_start)`). It's harmless today because every player has one. Trigger: track 1 step 8 (Players), when the value lists are rebuilt; fix it there.
- [ ] **Planner time limit under load** (from the step 2 replay check): the planner stops each solve at 20 s (`planner.TIME_LIMIT_S`) and keeps the best plan found so far. Under heavy load on Streamlit Cloud that could give a slightly worse plan, cached for everyone for that data version. Check whether the live app ever hits the limit (the planner logs "plan stopped at the 20.0 s limit"), and say so on the page when it does (the plan already records its gap: `Plan.bound`, with `Plan.seconds`). The replay check shows it can change calls: with the CPU overloaded, about half the replay's solves hit the limit and the transfers and chips changed. Trigger: the Transfers step (track 1 step 6), or sooner if the live logs show the warning.
- [ ] **Free Hit: the joint 15-man solve with a lower bench weight** (from the Free Hit squad step): picking all 15 in one solve with the bench at the planner's 0.1 weight scored −0.34 pts/GW (−2.49 to +1.81) against the XI-then-bench pick over 47 replay weeks, mostly because the bench weight moved money from the XI to the bench. Retest it with a lower bench weight on weeks it wasn't tuned on (`analysis/exp_fh_squad.py`, the joint solve is commit `b1a606a`'s `chip_planner.py`). Trigger: 2026/27 GW16 onwards finished (several weeks of them).
- [ ] **Page-only audit leftovers**: Fixture Planner fixes (rest of audit #19) and small page fixes (rest of audit #23, incl. Home's old-threshold chip fallbacks) are Phase 4 items 4.13 and 4.14. Trigger: Phase 4.

## Phase 4 (layout): theme, phone layout and Season Tracker (later, with the new layout)

Check every page at 390 and 1440 px with `jobs/run_viewport_qa.py`, with the device in both light and dark mode.

### Phase 4 objectives (agreed 19 Dec 2026)

1. **Right numbers in every state**: no wrong or broken figure, and never advice built on missing or default data.
2. **One answer everywhere**: the transfer, captain and chip calls, and any figure shown in more than one place, match across pages, with the basis labelled. Home shows the plan's move from the first visit.
3. **Answer first**: transfer, then captain, then chips, each with one line of why, visible without scrolling at 390x844 and on a laptop.
4. **Equally good on phone and laptop**:
   - no sideways scroll at 360 px
   - tap targets at least 44 px
   - body text at least 16 px, nothing under 13 px
   - no cut-off tables
   - one-tap navigation
   - laptop pages use the width
5. **Easy to move around**: every page has its own link, and reload, Back and a shared link keep the page and team.
6. **Plain and honest**:
   - plain words, with jargon explained once
   - an ⓘ for any number that could look wrong
   - no made-up precision
   - text contrast at least 4.5:1, never colour alone
   - no critical accessibility issues in our own content
7. **Show everything the engine knows**: improve and reorganise rather than cut.
   - Give each of these a home: the plan on Home, "why this number", the 8-week grid with start chances, season stats per player, return dates, alerts on Home, points and rank history, the team name, set pieces, ownership trend, alternative plans, and price watch once it passes its test.
   - Anything removed must be wrong or a duplicate, or moved with its value kept.
8. **Fast, with feedback**: page changes faster than the audit's baseline (phone median 3.4 s, laptop 1.8 s), a placeholder on every wait, and My Squad no slower than other pages.

Guardrails:
- Layout steps change no number or call unless the step says so.
- The full suite passes.
- `tools/ui_audit/capture.py` is re-run with no regressions.
- Each step is checked on staging, on phone and laptop, before main.

### Track 1 order (`docs/UI_AUDIT.md` section 6)

Agreed 19 Dec 2026 (replaces 1.2b → 1.1 → 1.3 → 1.4 → 1.5 → 1.6):

1. **Wrong data** (1.2a): done, live.
2. **Honest numbers and the new look** (`ui-2`): done, live (20 Dec 2026).
3. **Navigation and type**:
   - the structure Advait picks (5 tabs or 4 pages), with a link per page
   - a bottom bar on phones
   - Settings as a page, and the AI Analyst hidden without a key
   - one font, the type scale, and 44 px tap targets
   - **light mode back**, once every label passes 4.5:1 in both themes (until then everyone gets the dark theme: step 2's follow-up). The light colours chosen in step 2, kept in `fpl_dashboard.get_theme_tokens("light")`: background `#F2EFE9`, background alt `#EAE5DB`, surface `#FBF9F4`, surface soft `#F5F1E8`, text `#252627`, muted `#6E6966`, primary `#0A7354` (the app's teal `#27e8a7` darkened: 5.1:1 on the background, 5.8:1 under white text; the old maroon `#904E55` was the red accent), accent `#6A7480`, warning `#C38B4F`, danger `#B74D54`, lines `#D6D0C4` / `#C9C1B2`, panel `#BFB48F`, sidebar `#564E58` / `#4E4750`. To bring it back: `.streamlit/config.toml` gets `[theme.light]` and `[theme.dark]` tables (the step 2 version, commit `ca84805`), and `APP_THEME` becomes the theme Streamlit shows (`st.context.theme.type`, which can be wrong on a session's first load: Streamlit issue #11920). Labels that use fixed dark-theme colours and read faintly in light mode today: Home's chip line and My Squad's info strip (`#D5A46A`, `#BFB48F`, `#C4BCB5`), the lineup board's labels and roles, and the plotly charts' fixed colours.
4. **Home**:
   - the plan on arrival
   - the three calls, each with one line of why
   - "needs attention" built from start chances, return dates and the AI alerts
5. **Team**:
   - a pitch with one data line per player, and the bench in autosub order
   - the captain shown once, and the money card
   - tap a player for details
   - player ranges shown only after a calibration check against the tracked GWs
6. **Transfers**:
   - the call shown once
   - plan cards: use, roll, with a hit, Wildcard later
   - one horizon throughout (the plan's 6 GWs)
   - GW cards on phones
7. **Chips**: one card per chip with its per-GW strip, the Free Hit XI, and bench upgrades.
8. **Players** (may take two sessions):
   - first: search, filter chips, value per position, compare from a player, and fixtures in FPL's colours
   - then: a player page with season stats, the 8-week grid and "why this number" (the data job saves v2's per-fixture parts)
9. **Season**: points and rank first, then the transfers and captain record, then accuracy.

After track 1, consider moving to Railway with a rebuilt front end. Hosting stays on Streamlit Community Cloud until then.

- [ ] 4.1 Add `.streamlit/config.toml` with a dark base theme and the app's teal as primaryColor, so the header, tables, chat bar, expanders, buttons, sliders and the entry screen match the app. Fix the faint Team ID label on the entry screen.
- [ ] 4.2 Replace the three header cards on each page with one compact line: page, GW, bank, FT, data age. Show data freshness once.
- [ ] 4.3 Scout: fit the scatter to the screen, keep the top-picks cards in rank order on phones, and make all four tabs fit.
- [ ] 4.4 Fixture Planner: remove the cards that repeat the filters. Make the heatmap readable on phones (compact table or fewer GWs). Stop using st.metric deltas as captions.
- [ ] 4.5 Size tables to their rows, with no empty rows. On phones, show fewer columns or a scroll hint.
- [ ] 4.6 Show Bench Boost's numbers once. Fix the Transfer Planner's 4th summary card wrapping onto its own row.
- [ ] 4.7 Season Tracker: make the first chart points per GW and overall rank per GW, from entry/{id}/history/ (already fetched).
- [ ] 4.8 Season Tracker: remove the duplicate "Over 3 GWs" card. Fix the value chart's x-axis ("GW GW GW") and the legend overlap on phones.
- [x] 4.9 (done in step 1.2a item 6) Show the data age in hours and minutes, e.g. "Updated 5h 47m ago" instead of "Data Fresh (347m)", everywhere it appears (Home deadline strip `fpl_dashboard.py:3013`, top bar/sidebar label `:3625`, snapshot banner `:3396`). Keep the Stale warning over 30 h.
- [ ] 4.10 Pages (audit "keep, merge or cut"): Home is the decision hub; My Squad trimmed; Transfer Planner and Scout kept; Fixture Planner becomes a "Fixtures" tab in Scout (heatmap + Two-Team Compare only); Season Tracker keeps Season and Model; AI Analyst hidden from the menu until `GROQ_API_KEY` is set.
- [ ] 4.11 My Squad trim (audit #17 and page review): cut the Monte Carlo captain (treats the triangular mode as the mean) and "Captaincy vs Average Manager" (averages your own squad, not the field), the Captain Matrix scatter, xPts bar chart, duplicate stat cards and VC box, Formation alternatives, Sell Price Breakdown (wrong columns, duplicates the money expander); merge the injury table into Home's What Needs Attention.
- [ ] 4.12 Season Tracker (audit #18): "Last 5 vs Prior 5" is back, built on real results (step 1.2a item 4: average points, hits, points on bench and overall-rank change over your finished GWs, from `entry/{id}/history/`); still to cut: the Market tab; first load ~8 s slower than other pages because `event/{gw}/live` is fetched one GW at a time: save per-GW points in precompute or fetch in parallel.
- [ ] 4.13 Fixture Planner (audit #19): "Top 6" looks for "Tottenham" (FPL: "Spurs"); "Promoted / Budget" is last season's list (this season: Coventry City, Hull City, Ipswich Town); the position filter does nothing unless Custom teams is cleared; the default sort ignores doubles and ranks blank runs too high; "Swing" is mislabelled.
- [ ] 4.14 Small page fixes (audit #23): bench card shows a 0% player as "Full 100%"; Home's unused `projected_xi` and old-threshold chip fallbacks; the deadline strip's first-fixture label; "Data Unknown" shown in green.
- [ ] 4.15 Players page (Scout): show the best value picks per position. Points per £m always favours the cheapest starters, so the overall top five are all cheap defenders and keepers (Step 5 review, 2026-12-18).
