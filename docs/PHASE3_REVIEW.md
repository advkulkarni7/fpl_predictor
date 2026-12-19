# Phase 3 completion review (branch `overnight-1218`, 2026-12-18)

Phase 3 made the engine behind the four weekly decisions (transfers, captain, chip timing, value picks) correct, consistent across pages, fast enough and safe. All of it is on `main` and live: steps 1 and 2 earlier, the rest merged from `overnight-1218` on 2026-12-19 (`c4d4dd3`; see "Merge and live check" at the end).

**Done.** All 15 audit items in Phase 3 (9–16, 19–25; the page-only parts of #19 and #23 belong to Phase 4), plan item B (the multi-week planner) and the to-dos added during Phase 3. This round:
- **Wildcard in later weeks** (`effe262`): next GW or the later GW where the squad falls furthest behind, else kept; shown on Home's chip card and Use Chips.
- **Chip timing tested in the replay** (`c69e567`): the app's chip logic scores +0.71 pts/GW against the fixed rules (−0.80 to +2.42: not worse, not clearly better), so it stays. The first run exposed a Wildcard that expired unplayed, fixed in `3c990f6`.
- **Offline: chips placed freely** (`b575032`): +0.48 over the app's logic (−2.01 to +2.36), not clearly better, and 44–79 s of solving per GW, so not wired in.
- **Hit margin re-run on the final code** (`957c216`): 2 points kept.
- **Free Hit money** (`c17c9cc`): exact within the plan. Price changes aren't modelled (about half a point), stated in the ⓘ.
- **Python 3.10–3.13 in the Tests workflow** (`7a2d4de`).
- **Audit fixes:**
  - one captain rule (`9c0c710`);
  - no verdict and no chip played before the plan exists, so Home never gives the opposite call (`41ad066`);
  - 27 silent broad excepts made specific and logged (`ab4a16f`);
  - an out-of-memory solver stop gives no plan instead of a crash (`6eb3ee1`);
  - end-to-end scenario tests (`9f548e1`).
- **PLAN.md tidied** (`8f73ed3`).

**Closed, nothing built.** Plan item C, live inputs (`8590c95`): The Odds API's player markets can't be validated on the free plan, and nothing beats FPL's own team news.

**Deferred, each with a trigger in PLAN.md "Later" and "Waiting on real games".**

| Item | Why it waits | Trigger |
|---|---|---|
| Price watch | No history of FPL's fields yet | Backtest after GW25 on `data/price_changes.csv`; show only at 70%+ precision |
| Price changes in the planner | Not modelled | Price watch passing |
| Free chip weeks / any Wildcard week | Too slow | A faster model |
| Page-only parts of audit #19 and #23 | Page work | Phase 4 items 4.13 and 4.14 |
| Tracking scores | Need games played | After GW16 and GW19 |
| Re-test of Phase 2 items 4 and 5 | Need more weeks | After GW25 |
| Monthly re-tune | Monthly | After GW21 |

**Before the merge.** Near-ties (use and roll within 0.5 pts) now read "CLOSE CALL – either is fine" with the difference and no confidence or risk; the syntax test counts tracked files only. Full suite 359 passed.

**Timings and tests.**
- **Page loads:** in seconds, first load / rerun, interleaved before and after this round on the same machine:

  | Page | Before | After |
  |---|---|---|
  | Transfer Planner | 11.4 / 1.1 | 11.2 / 1.1 |
  | Use Chips | 11.0 / 1.0 | 11.0 / 1.0 |
  | Home (quick check) | 6.0 | 6.2 |
  | My Squad | 6.4 | 6.6 |
  | Other pages | 5.4–12.0 | 5.4–12.8 |

  Every other rerun is 0.9–1.2 s.
- **The plan for Team 5558831:** 4.4 s, settled without a re-solve.
- **Tests:** the full suite passes, 358 tests (33 of them smoke; pytest exit 0). A clean install from `requirements.txt` (with highspy 1.16.1) passes the same 358.
- **Python versions:** 3.11 and 3.12 pass the fast tests; 3.10 can't install the requirements (numpy, scipy, scikit-learn and google-genai need 3.11+), so the workflow only compiles the code there.

**What you need to do**
1. **Odds key** (optional): add `ODDS_API_KEY` as a GitHub secret. Match odds come from football-data.co.uk without it.
2. **Groq key**: add `GROQ_API_KEY` to the Streamlit app's secrets to turn the AI Analyst on.
3. **Outside scheduler**: start the precompute workflow every hour from cron-job.org with a fine-grained token, since GitHub starts few scheduled runs (none from 18:12 to 20:36 UTC today). Steps are in PLAN.md "Left for Advait".
4. **Staging app**: a second Streamlit app on branch `staging` (PLAN.md).
5. ~~Review and merge `overnight-1218`~~: done 2026-12-19 (pull request #3, merged as `c4d4dd3`).

## Every Phase 3 item

Sources: every Phase 3 line in `docs/PLAN.md` (incl. the to-dos added during Phase 3), audit items 9–16 and 19–25 (`docs/AUDIT.md`), plan items B and C ("Next model steps"), the "didn't work" and "decisions" lists of `docs/OVERNIGHT_REPORT_1218.md` and the reports since, the Phase 3 decisions, and the Phase 3 commits (`git log aa02236..HEAD` and Phase 3 step 1, `58b8b8c^1..58b8b8c^2`). Status: **done**, **deferred** (with its trigger and where it is tracked) or **blocked** (needs something outside the code).

### The plan's Phase 3 list and the audit items

| # | Item | Status | Evidence | If not done: why, trigger, tracked |
|---|---|---|---|---|
| A9 | Speed of every page (audit #9) | done | `781ad8f`; `tests/test_speed.py` | |
| A10 | Wildcard planning (audit #10), incl. later weeks | done | `7e2d8fc` (next GW), `effe262` (later week, Home card, Use Chips); `test_a_wildcard_is_planned_for_a_later_week…`, `…held_when_no_week_beats…`, `…skips_weeks_with_another_chip`, `test_team_chips_and_scheduled_weeks` | Only one later week is tried (any week: 2–4× slower solves). Later: "Wildcard weeks" |
| A11 | Blank and double weeks in the next-GW mix (audit #11) | done | `7e8bbd0`; MODEL_CHECK ranking test and replay; `test_a_blank_and_a_double_next_gw` | |
| A12 | 3+ free transfers (audit #12) | done | `7e2d8fc`; `test_planner.py` (free-transfer bank, hits); `test_free_transfers[0/1/5]` | |
| A13 | Delete dead code, one XI picker (audit #13) | done | `9c18590`, `15d8ca0`, `b35b877`, `2a06d91` | |
| A14 | My Squad XI total and range (audit #14) | done | `afb7ebb`; `test_my_squad_and_season_tracker_show_the_same_xi_total_and_range` | |
| A15 | DGW labels mean next GW (audit #15) | done | `df3ac5d` | |
| A16 | Pending transfers (audit #16) | done | `b9baedd`; `test_pending_transfers.py`, `test_a_transfer_already_made` | |
| A19 | Position-aware fixture difficulty (audit #19) | done (engine) | `3c90aca`; `test_difficulty.py`, `test_fixture_planner_rates_fixtures_by_position`; `team_difficulty.json` live since `ad5c128` | The page-only parts (Top 6, promoted list, filters, sort, "Swing") are Phase 4 item 4.13 |
| A20 | AI Analyst fixes (audit #20) | done | `8d33255`; `test_analyst.py`; Phase 3 audit: no verdict before the plan (`41ad066`) | Off until a Groq key: Left for Advait |
| A21 | Season start and January signings (audit #21) | done | `398908e`; `test_precompute_e2e.py` (pre-season, new signing) | |
| A22 | Live fallback pipeline (audit #22) | done | `89617f1`; `test_missing_projections.py` | |
| A23 | Small back-end fixes (audit #23) | done (back end) | `459b013`; `test_small_fixes.py` | Page-only parts (bench card "Full 100%", Sell Price Breakdown, Home's old chip fallbacks, deadline strip, "Data Unknown" green) are Phase 4 item 4.14 |
| A24 | Reload safeguard (audit #24) | done | `ba6660a`; `test_backend_reload.py`, `test_every_backend_module_is_stamped_in_the_first_rerun` | |
| A25 | Workflow hygiene (audit #25) | done | `4304075`, `33b7757`; `test_precompute_e2e.py` | |
| P1 | Price watch | deferred | `4967b7a` (backtest: 36% precision vs the 70% bar, not shown); `b480e44` (FPL's own fields saved each run to `data/price_changes.csv`); `test_price_watch.py`, `test_price_changes.py` | No history of FPL's fields yet. Trigger: after GW25, backtest on `data/price_changes.csv`. PLAN.md Later |
| P2 | Bench order and autosubs | done | `53912b1`, `bccb9f4`, `723fade`; `test_autosubs.py` | |
| P3 | Captain advice with ownership | done | `2c9f84a`; `test_captain_picks.py` | |
| P4 | Chip planner on v2's weekly projections | done | `00f41c0`, `9413169` (Phase 2); `test_chip_hold.py` | |
| P5 | To-do: the Wildcard in later weeks | done | = A10 | |
| P6 | To-do: the planner's chip timing in the replay | done | `c69e567` (app vs fixed +0.71, −0.80 to +2.42), `3c990f6` (the Wildcard bug it found), `b575032` (free placement offline, not clearly better); MODEL_CHECK "Chip timing" | Free chip weeks: too slow (Later) |
| P7 | To-do: backtest Price watch after GW25 | deferred | `b480e44` | Trigger: GW25. PLAN.md Later |

### Plan items B and C

| # | Item | Status | Evidence | If not done |
|---|---|---|---|---|
| B | Multi-week planner | done | `7e2d8fc`, `5b0266a`, `f73e753`, `de53e10`, `ff834dc`, `169e60e`, `effe262`, `6eb3ee1`, `9c0c710`; `test_planner.py` (32 tests incl. brute force on tiny cases); replay +0.34 pts/GW vs the one-week rule (MODEL_CHECK) | |
| C | Live inputs (player odds, team news) | done: checked, closed, nothing built | `8590c95` (PLAN.md: what was checked) | The Odds API's player markets can't be validated on the free plan; no better team news. Trigger to revisit: a source with historical player odds. PLAN.md Later |

### The overnight report's lists and the reports since

| # | Item | Status | Evidence | If not done |
|---|---|---|---|---|
| R1 | Planner speed (3 s target missed, ~4.7 s in the app) | done | Plan made only on the Transfer Planner / Use Chips (`de53e10`); fast solves first (`169e60e`): team 5558831 4.2–4.5 s; Transfer Planner first load 13.8 → 10.2 s (round 2), 11.4 → 11.2 s this round on the same machine | Home and My Squad don't make the plan (a quick check until it exists) |
| R2 | Wildcard only next GW | done | = A10 | |
| R3 | Price watch not shown | deferred | = P1 | |
| R4 | Replay tests transfer calls only, not chip timing | done | = P6 | |
| R5 | Planner captains by xPts, Home by Cap EV | done | `9c0c710`; `test_next_gws_captain_is_the_cap_ev_pick_as_on_home` | |
| R6 | Planner points exclude autosubs | done: kept by design | The plan compares plans; autosub points are on the XI totals (My Squad, Season Tracker) | A plan's points would rise ~2 for every plan alike, so no call changes |
| R7 | Confidence % from the single best move | closed: removed (19 Dec 2026) | Track 1 step 2 removes every confidence % | A hand-made formula, not the plan's own: the transfer box now gives the call's margin over the alternative from the plan itself (`docs/PLAN.md`, track 1 step 2) |
| R8 | Precision: 0.5% gap (~2 pts) vs small margins | done | `f73e753` (0.2 pts), `169e60e` (re-solve only when the bounds can't settle); 20 replay cases: call = optimal in 20/20 | |
| R9 | A hit on +1.7 pts over 6 GWs | done | `ff834dc`, `957c216`: a hit must gain 2 pts over the best plan without one; replay 0/2/4/6 → 2 kept | |
| R10 | Two answers: quick check vs plan | done | `476cb00`, `41ad066`: no verdict and no chip played before the plan; `test_home_shows_the_plan_once_the_transfer_planner_made_it`, `test_smoke_scenarios.py` | |
| R11 | Autosub ⓘ parts didn't add up | done | `723fade`; exact-sum check in the smoke test | |
| R12 | The margin replay ran on a draft | done | `957c216` (re-run on the committed planner) | |
| R13 | A 3.12-only f-string nearly reached live | done | `7a2d4de`; `tests/test_syntax.py` on 3.10–3.13 | 3.10 can't install the requirements |
| R14 | Free Hit money uses today's prices | done (exact in the model) / deferred (price changes) | `c17c9cc`; `test_the_free_hit_budget_is_unchanged_by_the_plans_earlier_transfers` | Prices aren't modelled. Trigger: Price watch passing. PLAN.md Later |
| R15 | A near-tie (use and roll 0.1 pts apart) shown as a firm USE NOW, 76%, Risk: Low | done | Follow-up before the merge: "CLOSE CALL – either is fine", the difference to one decimal, no confidence or risk (display only); `test_plans_0_1_pts_apart_are_a_close_call_either_is_fine`, `test_a_near_tie_shows_a_close_call_without_confidence_or_risk` | |
| R16 | Syntax test counted the git-ignored `config.py` (358 local vs 357 clean) | done | It lists tracked files only (`git ls-files`); `config.py` stays local and uncommitted | |
| D1–D10 | Overnight decisions (highspy, monotone transfers, chips pinned, values, replay FT rule, Free Hit money, autosub totals, captain thresholds, Price watch data, planner pages) | done (decided; each one constant or small function) | OVERNIGHT_REPORT_1218 §4; values since: Wildcard kept +8 (`chip_planner.WILDCARD_HOLD_VALUE`), free transfer left 1 pt (replay), gap 0.2 pts, hit margin 2; planner pages = Transfer Planner and Use Chips | Free chip weeks tested offline (P6) |

### Phase 3 decisions and other Phase 3 commits

| # | Item | Status | Evidence | If not done |
|---|---|---|---|---|
| X1 | Multi-week planner | done | = B | |
| X2 | Use Chips page | done | `e0795dd`, `effe262`; `test_use_chips.py`; scenario smoke tests | |
| X3 | Price watch | deferred | = P1 | |
| X4 | A faster Transfer Planner | done | = R1 | Live timing after the merge (PLAN.md Later) |
| X5 | Missing projections: one plain line (step 1) | done | `89617f1` | |
| X6 | Slim requirements (shap, matplotlib, seaborn dropped) | done | `33b7757` | |
| X7 | Solver stop PuLP can't name (out of memory) | done | `6eb3ee1`; `test_a_solver_stop_pulp_does_not_know_gives_no_plan_not_a_crash` | |
| X8 | Silent broad excepts | done | `ab4a16f`; `test_no_silent_except.py` (27 found before) | |
| X9 | Live inputs (item C) | done (closed) | = C | |
| X10 | Tests on Python 3.10–3.13 | done | = R13 | |

## End-to-end check (Team ID 5558831)

One session per situation (`tests/test_smoke_scenarios.py`, all pass), going Home → My Squad (no plan yet) → Transfer Planner (makes the plan) → Use Chips → Home → My Squad:

| Situation | Before the plan | After the plan | Result |
|---|---|---|---|
| 0 free transfers | Home: QUICK CHECK, best move only | Home's call = Transfer Planner's (not ROLL) | pass |
| 1 free transfer (today) | QUICK CHECK | the same call on Home and the Transfer Planner | pass |
| 5 free transfers | QUICK CHECK | the same call | pass |
| A transfer already made for next GW | QUICK CHECK, squad after it | the same call | pass |
| Files from before the last deadline | the app shifts to the live week and says "The GW15 deadline has passed and new projections aren't in yet…" | the same call | pass |
| Backup-model data | "CHECK AFTER UPDATE", no chip played | the same call, no chip played | pass |
| FPL updating (503) | one plain line and the projections without a team (`test_fpl_updating_shows_one_line_and_projections`) | n/a | pass |
| Synthetic blank (Man City) and double (Arsenal) next GW | QUICK CHECK | the same call; Haaland never captain | pass |

On every page in every situation: no exception and no formatting slip (no "nan", "−0.0", "x.0%", "£+", leaked HTML). The four decisions:

- **Transfers**: Home's call is the Transfer Planner's once the plan exists; before it Home gives no verdict (never the opposite call). The AI Analyst's context gets the same call from the same function (`transfer_decision`), or "no plan yet".
- **Captain**: one rule, Cap EV (`tm.pick_xi`), on Home, My Squad, the plan's next GW (Use Chips' Triple Captain table) and the AI context; Home's captain is named on My Squad in every scenario.
- **Chips**: Home's chip card, My Squad's chip plan, Use Chips and the AI context all read chip_planner's schedule as the plan plays it (`planner.chip_plan_after`); a chip Home plays is the one Use Chips plays next GW; before the plan, nothing reads "PLAY".
- **Value picks**: one metric everywhere they appear (`tm.add_value_columns`: projected points over the next 5 GWs per £M, likely starters only; `b6448cb`, Step 5); unchanged in Phase 3. The planner picks its candidates by projected points, not value, and buys within the budget.


## Timings and tests

First load and rerun, seconds, every page, Team 5558831, fresh process each, interleaved before (`4feac75`, the start of this round) and after (`b575032`), mean of 2:

| Page | Before | After |
|---|---|---|
| Home | 6.0 / 1.0 | 6.2 / 1.0 |
| My Squad | 6.4 / 1.1 | 6.6 / 1.2 |
| Fixture Planner | 5.6 / 1.0 | 5.9 / 1.1 |
| Transfer Planner | 11.4 / 1.1 | 11.2 / 1.1 |
| Use Chips | 11.0 / 1.0 | 11.0 / 1.0 |
| Scout | 5.8 / 1.1 | 6.1 / 1.2 |
| Season Tracker | 12.0 / 1.0 | 12.8 / 1.0 |
| AI Analyst | 5.4 / 0.9 | 5.4 / 1.0 |

The Transfer Planner and Use Chips are not slower (the planner for team 5558831: 4.4 s, no re-solve). Round 2 measured 10.2 / 10.3 s on a quieter machine; this pair is like for like. The other differences are within run-to-run noise (Season Tracker fetches every finished GW live). No exceptions in any of the 32 runs.

Tests: full suite 358 passed, 33 of them smoke (pytest exit 0); a clean venv from `requirements.txt` + pytest (highspy 1.16.1, PuLP 3.3.0) passes the same 358. Python: every file compiles on 3.10–3.13; 3.11 and 3.12 install the requirements and pass the fast tests (319); 3.10 can't install them.


## Merge and live check (2026-12-19)

- **Before the merge**: pull request #3 (`overnight-1218` at `84a2ccd`), Tests run `50439625961`: all 7 jobs passed (compile on 3.10, 3.11, 3.12, 3.13; fast tests on 3.11, 3.12, 3.13).
- **Merge**: origin/main had nothing new since `6641cac`, no conflicts; merged as `c4d4dd3`; full suite 359 passed (pytest exit 0); pushed. Tests run `50441506895` on `c4d4dd3`: all 7 jobs passed.
- **Live site** (after Streamlit Cloud reinstalled with highspy; no reboot needed), Team 5558831: all 8 pages, Use Chips included, without import, missing-function or other errors and without formatting slips. Home showed USE NOW once the plan existed, the Transfer Planner's call.
- **Planner on Streamlit Cloud** (in an open session): the Transfer Planner made the plan for the new data in 4.9 s and reran in 0.9 s; Use Chips made it in 4.2 s and reran in 0.7 s; pages reading the stored plan load in 0.7–0.9 s. That's faster than the ~10–11 s first load measured locally in a fresh process (which includes starting the app); "Planner time on Streamlit Cloud" is ticked in PLAN.md.
- **Precompute** (manual run `50445080638` on `c4d4dd3`, 47 s, data commit `4beec22`): status "ready", warnings [], model_v2 "ok" (weeks 16–23, 683 players); `proj_gw16`–`proj_gw23` and `start_gw16`–`start_gw23` filled in both data files (683 rows, no gaps); `data/price_changes.csv` written and committed for the first time (683 rows, 20.7 KB).
- **Off**: nothing in the app. One process note: no precompute run came in the 30 minutes after the push (GitHub's schedule started none either), so the data check waited for the next manual run; the outside hourly scheduler (Left for Advait) is still the fix.
