# Code audit (Step 4, read-only)

Written 2026-12-17, at GW15 (next deadline GW16). No code was changed.

**Must-have decisions each GW:** transfers, captain, chip timing, value picks.

**How it was done**
- Every module and both workflows were read in full, by five parallel read-only reviews:
  - model pipeline;
  - fixtures, constraints and chips;
  - optimiser, transfer maths and analyst;
  - dashboard set-up;
  - dashboard pages.
- Small functions were timed on the committed `data/` files.
- Page times were measured with Streamlit AppTest for Team 5558831.
- Findings marked ✔ were re-checked by hand for this write-up. The rest were checked by the reviewer who found them.
  - "Confirmed" means the reviewer reproduced the problem or read it unambiguously in the code.
  - "Plausible" means it was inferred.

**Tags**
- Impact on the must-haves: H / M / L.
- Effort: S (an hour or two), M (half a day to a day), L (more).
- **[P3]** / **[P4.n]**: already in `docs/PLAN.md` Phase 3 or Phase 4. These are marked where they come up, not ranked again.

---

## Ranked fix list

Ranked by impact on the must-haves against effort; urgent dates first. Phase 3/4 items are left out (see "Already covered" below).

**Status (2026-12-18, branch `step5`):**
- Items 1–8 are fixed, one commit each (see `docs/PLAN.md` Step 5).
- Item 3 also needs an outside scheduler for guaranteed runs; the setup is in "Left for Advait".
- Items 9–25 are filed under Phase 3 / Phase 4 in `docs/PLAN.md`, marked "(audit #N)".

| # | Fix | Must-have | Impact | Effort | Where |
|---|---|---|---|---|---|
| 1 | **Chip planner: hold chips in the second half.** From GW20 it spends FH/BB/TC in the next 5 weeks: holding scores 0, so any positive week wins. Hold unless a week beats a threshold (e.g. later DGW/BGW value); plan over the 8 `proj_gw` weeks, not the 5 `gw*_difficulty` columns. Add a second-half test. **Needed before the GW20 deadline (early Jan).** ✔ | chips | H | M | `chip_planner.py:234-263` |
| 2 | **App advises on last week's projections after a deadline.** Nothing compares `pipeline_meta.json` `current_gw` with the live GW. Until the next precompute run, `expected_pts` is still the GW just started, yet `transfer_maths` treats it as next GW, and the Fresh badge stays green. Show a notice and shift to `proj_gw{next}`, or hold advice until the new run. ✔ | transfers, captain, chips | H | S | `fpl_dashboard.py` `load_all_data` / `_build_runtime_from_precomputed_files`; `transfer_maths.point_columns` |
| 3 | **Precompute runs about once a day, not every 6 h.** GitHub drops most scheduled runs: bot commits 9–15 Dec were 21–28 h apart. Injury news before a deadline is missed, and the "final pre-deadline" tracking snapshot can be a day old. Add deadline-aware runs (e.g. an external cron calling `workflow_dispatch` ~2 h and ~30 min before each deadline), or an hourly cron that exits early unless something changed. ✔ | all | H | S–M | `.github/workflows/precompute.yaml` |
| 4 | **Ruled-out players can start and be captain on My Squad.** `_xpts_base` falls back to the old model's `predicted_pts` whenever `expected_pts` is 0. 175 players have 0 xPts (all injured or suspended, 0% chance) but a positive old prediction, e.g. Emegha 3.38. My Squad's XI, captain pool, bench and vice-captain use it; `transfer_maths` doesn't. Use `expected_pts` whenever it isn't NaN. ✔ | captain | H | S | `fpl_phase4_optimizer.py:179-187`, also `vc_safety_score` |
| 5 | **Value picks: one metric, on v2's projections.** Scout's Value mode is next-GW xPts ÷ price. Everything else ("Val", "Val/£M", "5GW Score", differentials, Fixture Planner targets, analyst) uses `combined_score`/`value_score`, a pre-v2 heuristic that counts fixture difficulty twice and doubles three times. Its top 15 shares only 8 players with 5-GW v2 points ÷ price. Use (expected_pts + next 4 `proj_gw`) ÷ price everywhere, leave out owned players, and stop labelling `combined_score` "5GW". | value picks | H | M | `fpl_phase2_fixtures.py:666-715`; Scout 5956/5979/6298; Fixture Planner 5219-5251; My Squad 4850; `get_differential_picks` |
| 6 | **My Squad "Best Replacements" uses the old maths.** It shows raw xPts in minus out, with no re-picked XI and no 3-per-club check, so it disagrees with the Transfer Planner's list for the same player (breaks QA A1). Use `transfer_maths` singles. ✔ | transfers | H | S | `fpl_dashboard.py:4357-4395` |
| 7 | **Transfer advice ignores the chip plan and the DGW rule order.** Home and the Planner say "USE NOW" in a week the chip plan plays Free Hit; FTs carry through FH/WC, so the transfer is wasted. A DGW ahead says "ROLL" even for a +6 move or an injured starter. Only `dgw[0]` is checked. | transfers | M–H | S | `transfer_maths.recommendation:357-376`; `fpl_dashboard.transfer_decision:3177-3188` |
| 8 | **Precompute data safety.** A failed v2 run still commits backup-model files with no `proj_gw*`/`start_gw*`, which breaks 5-GW gains, the chip plan and start chances. A failed per-player fetch drops that player's cached history, so he vanishes from the files (your squad shows 14). Don't commit degraded output over good data; keep cached rows for failed fetches; fail the run if many fetches fail. ✔ | all | M–H | S | `precompute.py:177-182`; `fpl_phase1_model.py:277-294, 755-767`; workflow commit step |
| 9 | **Speed of every page.** `build_asset_maps(bootstrap)` and `cached_differential_picks(others, bootstrap)` hash the 2 MB bootstrap on every rerun (~0.7 s each time). `entry/{id}/history/` is fetched 3 times per load. Bootstrap and fixtures are cached per team for only 5 min. Imports take ~4 s cold (shap, sklearn, xgboost, matplotlib in phase1; groq, google-genai in phase7 on every page). Build the maps uncached, fetch history once, cache bootstrap/fixtures for everyone, import lazily. | all (responsiveness) | M | S | `fpl_dashboard.py:3794, 3195, 3141`; `fpl_phase1_model.py:375` imports; `fpl_phase2_fixtures.py:464` |
| 10 | **Wildcard isn't planned.** `chip_planner` plans FH/BB/TC only. Home's Wildcard heuristic runs only once the other three are used, and nothing stops a planned chip landing in a Wildcard week. Your second Wildcard opens at GW20. | chips | H | M–L | `chip_planner.py:29`; Home 4031 |
| 11 | **Next-GW mix in blank and double weeks.** The 10% per-90 share ignores fixtures. A blanking GK/DEF/FWD still gets ~0.4 pts, and a DGW player runs ~0.3 low (the per-90 share and the rescale intercept aren't doubled). Scale `ppg90` by next GW's fixture count. Matters from the GW30 blank and the GW32 double. | captain, chips | M | S | `fpl_model_v2.py:1050, 1172` (`apply_next_gw_mix`) |
| 12 | **Transfer Planner stops at 2 moves.** FTs bank to 5, but there are no 3+ move plans, the header says "two moves cost no hit", and the multi-GW plan ignores the FT count (no −4 with 0 FT). | transfers | M | M–L | `fpl_dashboard.py:5501, 5794`; `transfer_maths.horizon_plans:324-354` |
| 13 | **Delete dead code (~5,000 lines), one XI picker.** Lines: phase3 ~1,900 (ILP/rolling/hit/horizon/WC builders, CLI), phase4 ~830 (CLI, multi-GW XI, bench-boost mode), phase2 ~550 (CLI), phase1 ~600 (component models, price model training, q10/q90/CV/SHAP/PNG, CLI, pkl write), phase7 ~500 (Understat, broken Odds, transfer memory, Reddit), dashboard ~400 (dev QA panel, config/team fallbacks to team 9179961, snapshot leftovers, unused helpers). Then replace `optimize_xi_ilp` and `chip_planner._best_xi` with `transfer_maths.lineup` plus vice/bench helpers. That also fixes the two vice-captains on My Squad. Move `tests/test_rules.py`'s budget tests from phase3 to `transfer_maths`. | indirect (fewer places to disagree) | M | M | see module sections |
| 14 | **My Squad total and range.** The strip shows "50.6 xPts · Range 14–111": Q10/Q90 summed, captain once. Season Tracker shows the same XI as "57.3, likely 36–79". Use `tm.lineup` + `tm.xi_total_range`. | captain | M | S | `fpl_dashboard.py:4144`; `fpl_phase4_optimizer.compute_score_range:650-686` |
| 15 | **DGW labels mean "a double somewhere in the next 5 GWs"** (`double_gws`), not next GW: captain "DGW upside", Home's TC fallback. | captain, chips | M | S | `fpl_dashboard.py:4569, 4611, 4005` |
| 16 | **Pending transfers not shown.** A transfer already made for the next GW isn't applied: the squad and FT count stay as before, and the FT help asks you to fix it by hand. `fetch_transfers` is already loaded; apply rows with `event == next GW`. | transfers | M | M | `fpl_dashboard.py:2261-2275` |
| 17 | **Cut misleading captain extras.** The Monte Carlo treats the triangular mode as the mean (De Cuyper 5.86 xPts ties Haaland 6.68 at 22.7%), samples the bench and sorts differently from Cap EV. "Captaincy vs Average Manager" averages *your own* squad's EVs, not the field. Remove both (ownership-aware captaincy is [P3]). | captain | M | S | `fpl_phase3_constraints.py:513-613, 1029-1112`; My Squad 4691-4724 |
| 18 | **Season Tracker fixes.** "Last 5 vs Prior 5" reads the *next* 5 GWs' difficulty columns, so it's meaningless: cut it. Cut the Market tab (risers/fallers and Sell/Buy Watch never show: [P3] price watch). First load is ~10 s slower than other pages because `event/{gw}/live` is fetched one GW at a time: save per-GW points in precompute or fetch in parallel. | none (review) | M | S–M | `fpl_dashboard.py:6346-6361, 6502-6534, 6541-6666, 6370` |
| 19 | **Fixture Planner fixes.** "Top 6" looks for "Tottenham" (FPL: "Spurs"), so it shows 5 teams. "Promoted / Budget" is the 2025/26 list (Burnley isn't in the league; this season's are Coventry City, Hull City, Ipswich Town). The position filter does nothing unless Custom teams is cleared. The default sort ignores doubles and ranks blank runs too high. "Swing" is mislabelled. Custom difficulty rates every position on the opponent's defence (GK/DEF should use attack). ✔ | transfers (fixtures) | M | S | `fpl_dashboard.py:4933-4934, 4941, 5080, 5104`; `fpl_phase2_fixtures.py:609-623` |
| 20 | **AI Analyst.** It's off (no `GROQ_API_KEY`), but the inline "Ask AI" bars on My Squad and the Transfer Planner queue a question that is never answered ✔: remove them and hide the page until a key is set. Before turning it on, fix: (a) player/compare context sends old-model numbers ("xPts" = predicted × threat, "5GW" = `combined_score`) next to the squad's `expected_pts`; (b) "Owned" reads a missing column; (c) `chance or 100` turns 0% players into fit ones (no injury alert); (d) captain news goes to the top 3 by old `predicted_pts`; (e) no chip plan or 2026/27 rules in the prompt, so DGW alerts contradict Home; (f) one slow news source times out the whole answer; (g) the odds key can reach logs. | (captain, chips once on) | L now / M with key | S (hide) / M (fix) | `fpl_dashboard.py:4882-4903, 5822-5843`; `fpl_phase7_analyst.py:579, 1285, 1311, 1512-1626, 1745-1761` |
| 21 | **Season start and January signings.** `train_models` crashes on empty history (precompute exits 1 in August). Players with no history rows are dropped before v2's priors reach the app. Fix before August 2027; January movers with no PL match are affected now. | transfers | M (seasonal) | M | `fpl_phase1_model.py:1010, 1686` |
| 22 | **Live fallback pipeline gives different numbers** (no v2, no `proj_gw*`, 40% component blend). It runs only if `data/` is unreadable. Replace it with a "data missing" message, or call `precompute.run_pipeline`. | — | L–M | S | `fpl_dashboard.py:2329-2423` |
| 23 | **Small fixes:** bench card shows a 0% player as "Full 100%" (`p_plays_full or 1.0`, 4773); "Sell Price Breakdown" asks for columns that don't exist and duplicates the money expander (4868-4879); Home `projected_xi` unused (3887); Home chip fallbacks with old thresholds (3973-4043); `free_hit_recommendation` points FH at doubles, not blanks; opponent/clean-sheet history bonuses become one-match noise after GW20; deadline strip shows the GW's first fixture; Refresh clears every user's cache; "Data Unknown" shows green; `pulp.value(x)==1.0`; phase modules configure file logging at import; `pd.Timestamp.utcnow()` deprecated. | various | L | S | as listed |
| 24 | **Reload safeguard edge cases.** Only the changed module is reloaded, not the ones that import from it. `chip_planner` and phase7 are imported after the stamp, so a deploy in that gap is missed until a reboot. `fpl_model_v2` and `tracking` are listed but never imported by the app. | — | L | S | `backend_reload.py`; `fpl_dashboard.py:145-199` |
| 25 | **Workflow hygiene:** four secrets passed to precompute that it never reads (`FPL_TEAM_ID`, `GROQ_API_KEY`, `NEWSAPI_KEY`, `API_FOOTBALL_KEY`); full `requirements.txt` in precompute (streamlit/plotly/groq/genai add ~20–30 s); `fetch-depth: 0` clones 119 MB of bot history; prior season worked out by date in bash but from bootstrap in v2; tests run twice on PR branches; no end-to-end precompute test. | — | L | S | both workflows |

### Already covered by Phase 3 / Phase 4 (not ranked again)

- **[P3] Price watch:** price-model training (phase1 1242-1354), `SHOW_PRICE_PREDICTIONS` leftovers (empty `_price_tag`s on My Squad and the Planner), Season Tracker Market risers/fallers and Sell/Buy Watch.
- **[P3] Bench order and autosub-aware advice:** phase4 `_order_bench_by_ev`, the dead phase3 `get_bench_order_recommendation`.
- **[P3] Ownership-aware captain:** the captaincy-differential expander (cut it now, #17), Transfer Planner differential pill, Scout "Top Differentials", Shield Picks.
- **[P3] / re-tune:** BPS-based bonus re-test after GW25 (v2 still weights last season's bonus rates 0.5); the Free Hit ratio check.
- **[P4.1] Theme:** ~1,470 lines of CSS (21% of the dashboard): a 379-line static block, the 908-line themed block that redefines 15 of its selectors, a 103-line dropdown block injected twice, two Google font imports, a light theme. Dropping the static block and light theme with config.toml could remove 600–900 lines.
- **[P4.2] / [P4.9] One header line and data age:** freshness is computed in 4 places with 3 helpers. It shows as "Data Fresh (347m)" (top bar `:3625`, Home strip `:3013`), "Data as of … UTC · Fresh" (sidebar `:3626`) and "{n}m ago" (dev banner `:3396`). Fold them into one `data_age()`.
- **[P4.3]** Scout layout. **[P4.4]** Fixture Planner cards repeating the filters, metric deltas. **[P4.6]** Bench Boost numbers once, the Planner's 4th card. **[P4.7] / [P4.8]** Season Tracker charts and the duplicate card.

---

## Page first-load times

Local, Streamlit AppTest, Team 5558831, `data/` files from the 2026-12-18 04:13 UTC run, live FPL API for team data.
- **First load:** a fresh process opening that page directly (cold caches and imports, i.e. after an app restart or a deploy).
- **Rerun:** the same page again (any click).
- **First visit:** in one session, after Home has loaded, switching to the page for the first time.

| Page | First load (cold) | Rerun | First visit after Home |
|---|---|---|---|
| Home | 11.2 s | 1.5 s | 10.6 s (it is the first page) |
| My Squad | 10.8 s | 1.5 s | 1.7 s |
| Fixture Planner | 10.4 s | 1.4 s | 1.5 s |
| Transfer Planner | 11.3 s | 2.0 s | 2.5 s |
| Scout | 11.3 s | 2.0 s | 2.1 s |
| Season Tracker | **17.9 s** | 1.5 s | **8.3 s** |
| AI Analyst | 10.2 s | 1.3 s | 1.3 s |

Measured on a quiet machine. A first run while other work loaded the CPU gave 14–27 s cold.

**Where the time goes**
- About 10 s of every first load is shared, before any page code:
  - importing the backend modules, ~4 s (phase1 brings shap, sklearn, xgboost, matplotlib; phase7 brings groq, google-genai);
  - six sequential FPL API calls in `load_all_data`, ~3.5 s (bootstrap 0.9, fixtures 0.7, picks, history, transfers, and history again for the chip status, ~0.5 each);
  - hashing bootstrap for `build_asset_maps`, ~0.7 s;
  - the chip plan, ~0.5 s;
  - the FT estimate, which fetches history a third time.
- Page bodies are cheap (<0.1 s each, measured), except Season Tracker: it fetches `event/{gw}/live` one GW at a time, ~10 s on the first visit, cached 24 h.
- The ~0.8 s floor on every rerun is mostly the bootstrap hashing (#9).
- The Transfer Planner's old ~70 s is gone since QA A6.
- On Streamlit Cloud the cold start is slower: a shared CPU, plus the container waking up.
- **What's cached for how long:**
  - `load_all_data`: per team, 5 min.
  - Transfer options: 3 min, so a user idle for 3 min pays them again.
  - Chip plan: 5 min.
  - FT estimate: 10 min.

---

## Modules

### `fpl_phase1_model.py` (2,146 lines)

**Does.** FPL API fetchers, the FT estimator, selling prices, the transfer scorecard, the per-player history cache, and the old XGBoost model (median/q10/q90 per position, CV, SHAP), component models and a price model.
- **App:** every page through `load_all_data` uses the fetchers, `compute_selling_prices` and `free_hit_played_in`. The sidebar uses `estimate_free_transfers`. Season Tracker uses `fetch_gw_points`, `score_transfers` and the value history.
- **Precompute:** fetchers, history, `train_models`, `build_current_features`, `compute_expected_pts`. In production the old model is only the 40% midfield share and the fallback.

**Dead / duplicate.**
- Dead:
  - `_cache_is_current` 791-795;
  - `_latest_finished_fixture_kickoff` 808-833;
  - `STATIC_COLS` 698;
  - `train_model` 1563-1569;
  - the legacy pickle branch 1633-1641;
  - unused return fields 380-394.
- CLI only: `run_pipeline` + `show_transfer_suggestions` + `__main__` (~285 lines). No v2, and it fails with the template `TEAM_ID`.
- Trained but unused in production:
  - component models (~170 lines, 2.9 s per run);
  - q10/q90 models, CV, SHAP, PNG charts (v2 replaces `pts_low`/`pts_high`);
  - price model [P3].
- `model_metrics.json` is written both here (1505-1558) and in `precompute.save_outputs`.
- `entry/{id}/history/` is fetched here (375), in phase2 (464) and in the dashboard (3141).

**Bugs / rules.**
- Failed fetch drops a player (#8).
- Season start crash and no-history players dropped (#21).
- `GOAL_PTS["Goalkeeper"]=6` (2026/27: 10), and `pts_from_components` has no defensive-contribution, goals-conceded or saves points. Only the fallback and CLIs use it; it goes with #13.
- `opponent_encoded` (MD5 mod 1000) is a meaningless numeric feature (L).
- Correct for 2026/27: `estimate_free_transfers` (cap 5, WC/FH keep the bank, no AFCON top-up) and `compute_selling_prices`.

**Slow.**
- Imports ~4.2 s cold (shap 1.4, sklearn 1.7, xgboost, matplotlib) though the app never trains.
- No `requests.Session`.
- Precompute: `train_models` 10.4 s, `build_current_features` 5.3 s (a per-player filter), components 2.9 s.

### `fpl_model_v2.py` (1,225 lines)

**Does.** The production model:
- team Poisson ratings with a 75% market-odds blend;
- minutes models, xG/xA shares;
- 2026/27 scoring: GK goal 10, defensive contribution 10/12 (GK excluded), saves, goals conceded;
- 8-week `proj_gw*`, `start_gw*`, news return ramps, the per-position next-GW mix and the week scale.

Imported only by precompute; every page uses its output through `data/`.

**Dead / duplicate.** About 250 lines are analysis-only but live in the production module:
- `load_data`, `load_vaastav_season`;
- the congestion block 356-443 and its unused features computed every run (489-525);
- the `hgb` branch, calibration switches and `last_season_sot_prior`, fitted every run though `SAVES_MODEL="xg"`;
- a dead `if … pass` (602-603).

Move them to `analysis/` (L/M; the analysis scripts import them).

**Bugs / rules.**
- Per-90 share in blank/double weeks (#11).
- Defensive contribution is counted only in 60+ minute appearances; FPL awards it at any minutes (L, a modelling choice).
- Stale comment at 895 (FWD 0.8/0.2, the code says 0.9/0.1).
- The live-only `pen_bump` (866) sits awkwardly with MODEL_CHECK's double-counting note (L).
- Last season's bonus rates use old BPS rules [P3 re-test].

**Slow.** `project_live` takes 16.9 s; 73% is `_live_rows` (832-871), a Python loop over 683 players × 8 GWs. Vectorising brings it to ~1–2 s (precompute only, L).

### `fpl_phase2_fixtures.py` (1,448 lines)

**Does.**
- Custom team difficulty (EWMA of goals conceded/xGC/CS, 60/40 with FPL FDR), team form, opponent and clean-sheet history maps.
- The fixture run table.
- Per-player `gwN_difficulty/opponent/home`, `combined_score`, `value_score`, `captain_ev`.
- Chip availability per half.

**Used by.**
- Precompute builds the fixture scores.
- The app: `build_chip_status` on every load (Home chip card, My Squad chips, Transfer Planner DGW check, analyst).
- `combined_score`/`value_score`: Fixture Planner, Scout, My Squad "5GW Score", differentials.

**Dead / duplicate.**
- CLI only (~550 lines, 895-1448): `compare_players`, `transfer_timing_recommendation`, `print_*`, `show_transfer_suggestions_phase2` (calls `input()`), `_load_or_train_models`, `run_phase2`. No v2, and it writes `fpl_model.pkl` to the working folder.
- DGW detection is built twice (477-484, 647-655).
- Logging set-up, `_load_or_train_models` and the `TEAM_ID = 9179961` fallback are repeated in phase2/3/4.

**Bugs / rules.**
- `combined_score` double counting (#5).
- Difficulty uses the opponent's defence for every position (#19).
- Opponent/CS history bonuses are one-match noise from about GW20 (#23).
- `free_hit_recommendation` targets doubles, not blanks, and `chip_info` doesn't report blanks (#23).
- Chip rules are **correct for 2026/27**: windows from bootstrap, judged at next GW, the switch to the second set at the GW19 deadline. Minor: after GW38 chips still show "available".

**Slow.** `build_chip_status` ~0.6 s (it fetches history again).

### `fpl_phase3_constraints.py` (2,353 lines)

**Does.** The old transfer engine, now mostly unused.

**Live (~300 lines).**
- `validate_squad`: the My Squad warning.
- `run_monte_carlo_captain` and `get_captaincy_differential_analysis`: My Squad expanders, both misleading (#17).
- `get_squad_value_breakdown`: My Squad.
- `get_differential_picks`: Planner, Scout, on `combined_score`.
- `track_squad_value`: Season Tracker.

Precompute doesn't use it.

**Dead (~1,900 lines)**, superseded by `transfer_maths`:
- `get_ilp_optimal_transfers` (phase4 CLI only);
- `get_horizon_transfer_plan`, `get_bench_order_recommendation`, `get_hit_transfer_analysis`, `get_double_hit_analysis`, `get_rolling_transfer_advice` (no callers);
- `double_move_hit_cost` (tests only, same as `tm.hit_cost`);
- WC/FH squad builders, the transfer log, `get_valid_transfers`, `get_valid_double_transfers`, `generate_transfer_summary`, `print_*`, `run_phase3`.
- Constants serving only dead code: `MAX_FREE_TRANSFERS`, `HORIZON_*`, `MONTE_CARLO_N`, `FPL_SEASON_GWS`; `DOUBLE_HIT_COST_PTS` has no references at all.

**Tests.** `tests/test_rules.py:145-179` tests phase3's `check_transfer_validity`, not the `transfer_maths` code that runs (#13).

### `fpl_phase4_optimizer.py` (1,412 lines)

**Does.** PuLP XI picker (1 GK, 3–5 DEF, 2–5 MID, 1–3 FWD, blanks benched), captain (top `captain_ev`), vice, bench order, formation table and score range.
- `optimize_xi_ilp` runs inside `load_all_data`: its `xi_result` feeds Home, My Squad and the analyst.
- My Squad uses `score_all_formations` and `compute_score_range`.
- `xpts_captain_score` is computed on Home and My Squad but never decides anything (both sort by `captain_ev`).

**Dead (~830 lines).**
- `get_post_transfer_xi`, `recommend_xi_multi_gw` and helpers, `print_*`, `flag_injury_risks`, `run_phase4`/`__main__` (689-1412). `run_phase4` would fail anyway: it trains the paused price model.
- `_bench_boost_mode` (326-369).
- A 62-line version-history docstring.
- Imports used only by the CLI (85-124).

**Duplicates.**
- Four XI pickers: this ILP, its brute force, `tm.lineup`, `chip_planner._best_xi`.
- Three captain scores: `xpts_captain_score`, `captain_ev`, `tm` 2×xPts.
- Two score ranges: `compute_score_range`, `tm.xi_total_range`.
- Three "xPts" accessors: `_xpts_base`, dashboard `_xpts`, phase7 `_xpts_local`.

**Bugs.**
- `_xpts_base` fallback (#4) ✔.
- Score range (#14).
- `total_predicted_pts` sums old `predicted_pts` (sent to the analyst as "Pred: 38.07").
- `pulp.value(x)==1.0` (306).
- File logging at import.

**Slow.** ILP 0.06 s, formations 0.08 s. The import cost is phase1's.

### `transfer_maths.py` (376 lines)

**Does.** The transfer engine:
- best-XI gain for every legal swap (exact over 8 formations, captain ×2), next GW and over 5 GWs;
- pairs with −4 per move beyond the FTs, hit options;
- the two-week horizon plan, USE NOW / ROLL advice, the simulated XI range.

**Used by.** Home, Transfer Planner (all tabs, Before/After XI, multi-GW plan), Season Tracker's XI range, the analyst.

**Dead.** None. Checks that passed: XI legality, captain, 3-per-club, selling-price budgets, `hit_cost`, the 5-FT cap. `expected_pts == proj_gw16` for all 683 players.

**Bugs.**
- DGW overrides any gain, and there's no chip-plan link (#7).
- `horizon_plans` takes no FT count (#12).
- `xi_total_draws` fills missing ranges by index alignment (116-117); harmless today because there are no NaNs.
- With 0 FT, hit options only look at the top 200 singles by next-GW gain.

**Slow.** Singles 0.05 s, pairs 0.32 s, horizon 0.42 s, range 0.05 s.

### `chip_planner.py` (287 lines)

**Does.** Schedules FH/BB/TC across the GWs before expiry, one chip per GW, by brute force over assignments on `proj_gw*` (difficulty scaling as fallback):
- BB = bench points;
- TC = top captain's points;
- FH = exact PuLP XI (3 per club, sell value + bank − £17m bench reserve) minus your best XI.

`cached_chip_plan` runs at module level for every page. It drives the Home chip card, `CAP_MULT` (3× on Home and My Squad), the My Squad chip table and the BB banner.

**Today's plan is correct for the first half:** TC GW16 (Haaland v Hull, +6.7), BB GW17 (+10.6), FH GW19 (+10.6).

**Bugs.**
- Second-half spending and the 5-week horizon (#1) ✔.
- No Wildcard (#10).
- The BB banner takes this week's bench from phase4 and the planned week's from `_best_xi`: two pickers in one panel (#13).
- A chip already set for the next deadline doesn't show in `entry/history` until the deadline passes (L).
- Home's fallback heuristics duplicate it with old thresholds (#23).

**Slow.** 0.4–0.5 s (four FH solves), ~1 s with a longer horizon. It's paid by whichever page loads first after the 5-min cache.

### `tracking.py` (189 lines)

**Does.** Saves next GW's projections to `data/projections/<season>/gw{N}.csv` and scores finished, data-checked GWs by position (horizon 1 and GW+4) into `data/model_tracking.csv`. It flags a position after 3 weak GWs. Precompute only; Season Tracker → Model reads the CSV.

- **Dead:** `migrate_legacy_snapshots` (49-64) and its call at `precompute.py:187-189`; the one-time move is done.
- **Bugs:**
  - `add_flags` rolls across the season boundary (L, plausible).
  - The "final pre-deadline" snapshot is only as fresh as the last run (#3).

### `fpl_phase7_analyst.py` (1,991 lines)

**Does.** Chat answers:
- keyword intent;
- a text context (squad, transfers from `transfer_maths`, player, comparison);
- parallel news fetches (FPL, NewsAPI, Google News, BBC/Sky/FFS RSS, Reddit, API-Football, odds, Understat);
- Groq/Gemini, plus proactive alerts and the deadline status.

AI Analyst page only, but imported for every page.

**Dead / dormant (~500 lines).**
- Understat 1138-1270: the package isn't installed.
- Odds 924-1137: player names never match the team-keyed odds, yet it spends quota.
- `load_transfer_memory` 514-562: the file only exists from the phase3 CLI.
- Reddit 664-725: usually blocked from cloud IPs.
- Unused intent flags, `stream=` branches, `call_gemini`.

**Duplicates.** Last-word name matching ×6, its own deadline logic, its own xPts accessor.

**Bugs.** See #20. The cache key ignores FT, bank and GW, and a cached answer shows a fake "HIGH 85%". Keys are read once at import (adding the key needs a reboot). Which players get news is random (taken from a set).

**Slow.** Import ~2.2 s on every page (google-genai 1.0, groq 0.6). Per question: up to 4 players × up to 8 s of fetches; RSS feeds re-downloaded per player.

### `backend_reload.py` (65 lines)

**Does.** Reloads stale backend modules after a deploy (file time or SHA-1), in dependency order; `force=True` after an ImportError.

**Lists.** `BACKEND_MODULES` covers every module the dashboard imports. `fpl_model_v2` and `tracking` are listed but never imported by the app (harmless).

**Edge cases (#24).**
- Dependents aren't reloaded.
- `chip_planner` and phase7 are stamped one rerun late.
- `st.cache_data` results from the old code survive until their TTL.

### `precompute.py` (358 lines)

**Does.** The GitHub Actions entry point: fetch → history → old model → v2 mix → tracking → phase2 fixture scores. It writes `data/*.csv`, `pipeline_meta.json` and `model_metrics.*`. Every page reads its files.

- **Dead:**
  - the `except TypeError` fallback (230-238);
  - the `data/fpl_model.pkl` write (305-314, gitignored, never read);
  - a stale docstring (61-72);
  - `PIPELINE_VERSION`.
- **Bugs:** degraded runs commit (#8) ✔; the season-start crash (#21).
- **Run time:** the precompute step takes ~113 s in CI and pip install ~39 s; the job takes 2–4 min.

### `fpl_dashboard.py` (7,025 lines)

**Layout.**

| Lines | What |
|---|---|
| 1–210 | Docstring (out of date: "Phase 6", "6 pages"), reload safeguard, imports, config fallback |
| 212–1606 | CSS and theme (~1,300 lines) [P4.1] |
| 1608–1987 | Sidebar, entry gate, top bar, page hero |
| 1989–2455 | Data loading, incl. the live fallback 2329-2423 |
| 2457–3216 | Formatting/render helpers and cached wrappers |
| 3219–3421 | Dropdown CSS (injected twice), freshness helpers, dev banner |
| 3424–3872 | Per-rerun set-up: session, FT pre-fill, gate, sidebar, `load_all_data`, chip plan, maps, dev QA panel |
| 3873–7023 | The 7 pages (below) |

**Dead (~400 lines outside the pages).**
- Never called: `LAST_TEAM_ID_PATH`, `logger`, `pick_reliability_col`, `get_quantile_bounds`, `render_recommendation_card`, `render_loading_skeleton` (+ CSS), `PLOTLY_LINE`, `squad_sell_value`, the first `PLOTLY_THEME`.
- Unused imports: `sys`, `FEATURE_COLS`, `VALID_FORMATIONS`, `POSITION_LIMITS`, `add_price_predictions`, `train_price_model`.
- Fake `HAS_*` flags.
- The config fallback and team fallback to someone else's team (9179961): unreachable.
- Dev-only (`FPL_DEBUG_UI=1`): QA panel, UI health snapshot, readiness table, snapshot banner (~180 lines).
- The entry gate's help branch: unreachable.

**Duplicates.**
- Freshness ×4 [P4.9].
- Team ID parsing ×5.
- "How to find your Team ID" ×2.
- xPts column choice ×3.
- History fetched ×3 (#9).
- `_snapshot_metrics_to_runtime` merges the CSV and JSON per field; the JSON alone would do.

**Bugs.** GW mismatch (#2) ✔; pending transfers (#16); Refresh clears every user's cache; a new team with no picks gets "No FPL team found"; "Data Unknown" shows green; the comment at 2100 is outdated (#23).

**Pages.** What each shows and serves; their bugs are in the ranked list.

| Page | Shows | Must-haves |
|---|---|---|
| Home | Transfer, captain and chip cards; What Needs Attention; deadline strip | transfers, captain, chips |
| My Squad | Strip; lineup board; inspector with Best Replacements; formations; Captain & Chips tab (chip table, BB banner, captain banner/podium/VC, Monte Carlo, differential, two charts); bench; injuries; full stats; Ask AI bar | captain, chips |
| Fixture Planner | Filters + repeating cards; FDR heatmap (FPL ratings); Two-Team Compare; Top Transfer Targets (`combined_score`) | transfers (fixtures), chips (blanks/doubles) |
| Transfer Planner | Focus panel; decision banner; recommended card; multi-GW plan; 1 / 2 Transfers / Take a Hit tabs with Before/After XI; Ask AI bar | transfers |
| Scout | Filters; Value/Ceiling/Safety; scatter + top picks + shortlist; Differentials; Compare; Full Table | value picks |
| Season Tracker | Season (value, scorecard, XI range, Period Comparison); Market; Model (tracking chart; dev RMSE/SHAP) | none (review) |
| AI Analyst | Alerts, chat, quick questions (off: no key) | none while off |

**Overlap.**
- The captain shows 5× on My Squad plus Home, and the two vice-captains can disagree.
- The chip plan shows on Home and My Squad.
- Attention lines, My Squad's injury table and the analyst alerts repeat each other.
- Fixture runs show on 5 pages.
- Three different "value" numbers (#5).
- Differentials show on the Planner and Scout.

## Workflows

**`precompute.yaml`**
- The cron isn't honoured (#3) ✔. Degraded runs commit (#8).
- What works:
  - pip and history caches;
  - the concurrency group;
  - `pull --rebase` before push;
  - an API outage fails the run without committing.
- Hygiene items (#25).

**`tests.yaml`**
- Fast tests on every push/PR (~1 min); bot pushes don't trigger it.
- It runs twice on a branch with a PR.
- No end-to-end precompute test.

## 2026/27 rules: where the code stands

| Rule | Status |
|---|---|
| Two chip sets, one per half, first set expires at the GW19 deadline | Correct in `compute_chip_availability` and the first-half plan. **Wrong second-half timing (#1)**, no Wildcard plan (#10), the FH heuristic targets doubles (#23), the analyst prompt has no rules (#20) |
| FTs bank to 5, kept on WC/FH | Correct in `estimate_free_transfers`, `hit_cost` and the sidebar. The Transfer Planner stops at 2 moves (#12); the transfer advice ignores FH/WC weeks (#7) |
| Defensive contributions (DEF 10 CBIT, MID/FWD 12 CBIRT, GK none) | In v2's scoring. Counted only in 60+ minute appearances (L). Missing from phase1's component formula (fallback only, goes with #13) |
| GK goal 10 pts | v2 correct; phase1 component formula says 6 (fallback only) |
| BPS changes | Bonus from rates; last season's rates use the old BPS at weight 0.5 [P3 re-test after GW25] |
| No AFCON top-up | Correct (none in the code) |
| Teams | Fixture Planner presets are the 2025/26 lists (#19) |

---

## Pages: keep, merge or cut (for the Phase 4 layout)

| Page | Verdict | Sections to cut or change | Phase 4 items |
|---|---|---|---|
| **Home** | **Keep** as the decision hub: transfer, captain, chip (incl. Wildcard) | Drop the chip fallbacks and `projected_xi`; merge My Squad's injury table into What Needs Attention | 4.2, 4.9 |
| **My Squad** | **Keep**, trimmed: XI, captain, chips, bench | Keep the lineup board, captain banner + top 3, chip table, bench cards. Cut the Captain Matrix scatter, xPts bar chart, duplicate stat cards and VC box, Formation alternatives, Monte Carlo, captaincy differential, Sell Price Breakdown, Ask AI bar. Replace Best Replacements with `transfer_maths` (#6) | 4.5, 4.6 |
| **Transfer Planner** | **Keep**: the core page | Remove the Ask AI bar; differential pill → [P3]; 3+ moves (#12) | 4.6 |
| **Scout** | **Keep** as the value-picks page | Fix the metric (#5); cut Differentials → [P3]; simplify Compare (drop the verdict and the mixed-unit bar chart) | 4.3 |
| **Fixture Planner** | **Merge into Scout as a "Fixtures" tab**, keeping only the heatmap (with corrected presets and sort, #19) and Two-Team Compare | Cut the stat/metric cards, the Fixture Decision banner and Top Transfer Targets (Scout covers value) | 4.4 |
| **Season Tracker** | **Keep** Season and Model tabs (review, not decisions) | Cut the Market tab and Period Comparison (#18); speed up the first load | 4.7, 4.8 |
| **AI Analyst** | **Hide** until `GROQ_API_KEY` is set; fix #20 before showing it | Remove the inline Ask AI bars now | — |

Result: 5 pages in the menu (Home, My Squad, Transfer Planner, Scout, Season Tracker), plus AI Analyst once it has a key.
