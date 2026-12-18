# Overnight report, 2026-12-18 (branch `overnight-1218`)

Nothing was pushed or merged; `main` is unchanged. Two local branches wait for your OK:
`phase3b` (Phase 3 step 2) and `overnight-1218` (tonight, built on top of `phase3b`).

## 1. Phase 3 step 2 results (branch `phase3b`, done before tonight's list)

Six commits plus a PLAN.md log (`a51b69e`), each with its own test:

| Item | Commit | Result |
|---|---|---|
| Pending transfers (audit #16) | `b9baedd` | transfers already made for next GW are applied first: squad, bank, selling prices, free transfers, any hit, with one line saying so |
| Season start and January signings (audit #21) | `398908e` | an empty history no longer crashes training; players without history keep v2's prior; projections otherwise identical for all 683 players |
| Per-90 share × fixtures (audit #11) | `7e8bbd0` | blank → 0, double → twice; ranking test no position worse; replay −0.035 pts/GW (−0.31 to +0.17): kept |
| DGW labels (audit #15) | `df3ac5d` | "DGW" means a double next GW everywhere it's a next-GW claim |
| Position-aware difficulty (audit #19) | `3c90aca` | GK/DEF rated on the opponent's attack, MID/FWD on its defence; `data/team_difficulty.json` appears after the next precompute run |
| Small fixes (audit #23) | `459b013` | Free Hit fallback at blanks, head-to-head bonuses dropped, per-team Refresh, no file logging at import |

Full suite 183 passed; every page fine for Team 5558831.

## 2. Done tonight

Seven task commits plus one for the review's fixes on `overnight-1218`; full suite **239 passed** (was 183).

| # | Task | Commit(s) | Key numbers |
|---|---|---|---|
| 1 | Multi-week planner | `74d1571`, `fa92599` | replay +0.48 pts/GW (95% interval −0.63 to +1.59) vs the one-week rule; planner ~4.7 s on a page's first load (3.3 s on its own), then cached |
| 2 | Use Chips page | `422b22d` | new menu page; Free Hit XI and Wildcard squad checked legal by tests |
| 3 | Bench order and autosubs | `c1f199b` | exact expected autosub points (checked against all 2^15 outcomes); team 5558831: +2.3 pts in the XI total |
| 4 | Captain picks with ownership | `26ff15a` | team 5558831: safe Haaland (78% owned); no differential close enough |
| 5 | Price watch | `13f8fc4` | best signal 36% precision on the 50 strongest calls (bar: 70%): not shown |
| 6 | AI Analyst fixes (audit #20) | `d362287` | 9 stub tests, all failing on the old code |

**1. Multi-week planner** (`planner.py`). One integer programme over the next 6 GWs: transfers
(0 = roll), hits, the free-transfer bank (+1 a week up to 5, none in a Wildcard / Free Hit week),
the four chips, selling prices + bank, 2/5/5/3 and 3 per club, the best XI with the captain each
week, hold values for chips kept and 1 point per free transfer left at the end. Checked against
brute force on tiny cases and a test per rule in the brief (`tests/test_planner.py`, 20 tests).
- Home's transfer card and the Transfer Planner show the plan's moves and both totals, e.g.
  "Use now (−4 hit): 356.7 pts over 6 GWs · Roll and make 2 next GW: 355.9 pts" (BORDERLINE when the
  two are within the solver's 0.5% tolerance, as tonight for your team). The Planner's old 2-week
  plan is replaced by a week-by-week table (moves, free transfers, hits, chips, points, captain) for
  the use, roll and Wildcard plans. The fixed thresholds stay only as the fallback.
- The chip schedule on Home, My Squad and Use Chips is chip_planner's, as the plan plays it.
- Replay (MODEL_CHECK.md): paired against the current one-week rule on honest week-ahead
  projections, chips on and off, 20 cells: **+0.48 pts/GW (−0.63 to +1.59)** with 1 point per free
  transfer left (0 points: +0.20; 2 points: −0.15). Chips on +1.33, chips off −0.38, both within
  noise. Kept.
- Runtime for team 5558831: ~3.3 s standalone, ~4.7 s inside the app (use and roll solved side by
  side), so a first load of Home, My Squad, the Transfer Planner or Use Chips is ~5 s slower; after
  that it's cached per team and data. **The 3 s target isn't met** (see section 3).

**2. Use Chips page.** Play or hold for each chip with a one-line reason; the Free Hit XI for a GW
you pick next to your own XI; the plan's captain each GW and what a Triple Captain adds; the
Wildcard squad against yours (when you have a Wildcard); the plan's bench points per GW and the best
bench upgrades before the planned Bench Boost. No chip calls on backup-model data.

**3. Bench order and autosubs.** The bench is ordered for the most expected autosub points under
FPL's rules (GK only for GK, legal formation, bench order). A player "plays" with
1 − (1 − start chance) × 0.58: in 2025/26, 58% of regulars' non-starts were 0 minutes (FPL autosubs
only on 0 minutes). My Squad and Season Tracker's XI total now includes the expected autosub points
(team 5558831: 57.3 → 59.6, with an ⓘ). A captain or vice under a 75% start chance gets a warning.

**4. Captain picks with ownership.** Safe = best scorer owned by 15%+; differential = best scorer
owned by under 10% within 80% of the best captain's points. On Home and My Squad; the ⓘ says
ownership is only a stand-in for effective ownership.

**5. Price watch.** FPL's bootstrap now has its own fields (`price_change_percent`, 3-night
`price_change_projections` with a likelihood), but the data files never saved them, so they can't be
backtested. Our estimate from the saved transfers (427 snapshots, 203 change nights) peaks at 36%
precision: not shown. The selling-price rule is now one function used by the app and the replay.

**6. AI Analyst fixes.** Context on `expected_pts` / `pts_5gw` and `selected_pct`; 0% players no
longer "fit"; captain news for the top 3 by expected points; the app's chip plan and the 2026/27
rules in the prompt; feeds with a timeout and a slow source no longer holds up the answer; API keys
redacted from logs; cache key with free transfers, bank and GW; keys read when used.

**Page timings**, Team 5558831, local, fresh process per page (first load / rerun, seconds):

| Page | Before (`phase3b`) | After | |
|---|---|---|---|
| Home | 5.1 / 0.8 | 10.1 / 0.9 | + planner |
| My Squad | 5.4 / 0.9 | 10.2 / 1.0 | + planner |
| Fixture Planner | 5.1 / 0.9 | 5.3 / 0.9 | |
| Transfer Planner | 5.6 / 1.0 | 10.5 / 1.0 | + planner |
| Use Chips (new) | — | 10.3 / 0.9 | + planner |
| Scout | 5.5 / 1.0 | 5.6 / 1.0 | |
| Season Tracker | 11.5 / 0.9 | 11.4 / 1.0 | |
| AI Analyst | 5.0 / 0.8 | 5.3 / 0.8 | planner only when a question is asked |

Reruns are 0–0.1 s slower on some pages; repeat runs of the same page vary by about 0.1 s. No
exceptions, error banners or formatting slips on any page.

**Review.** A separate strict review of the whole diff found 12 issues; the fix commit handles:
a Free Hit scheduled for next GW being dropped by the "use" plan (no "use" plan that week now); a
Wildcard expiring inside the horizon being played at any gain (it keeps its 8-pt value while it can
still be played after next GW); chips scheduled in weeks 7–8 being shown as "Hold"; Home's transfer
card text for Wildcard / Free Hit / borderline calls; the Wildcard's reasons and its "+0.0" on Home's
chip card; the solver's own errors not being caught; the Free Hit solve on Use Chips not being
cached; "(1 changes)", an empty "Out:" line, a "safe" pick nobody else owns; a duplicate lineup call.
Not changed (listed below): the planner's captain is the top xPts player, not Cap EV; the planner's
weekly points and Use Chips' "your XI" leave out autosubs; the confidence % (item 11).

## 3. What didn't work or was dropped

- **Planner speed.** The 3 s target isn't met (~4.7 s in the app). PuLP's bundled CBC hangs on this
  model from a 3-GW horizon, so it uses HiGHS. Letting the solver place every chip took 5–30 s, so
  chips are pinned to chip_planner's weeks and the Wildcard is only considered for next GW (in its
  own solve). Tighter gaps, smaller shortlists, a 4–5 GW horizon and HiGHS options gained little.
  Options if you want it faster: precompute nothing (it's per team), solve the roll plan only when
  asked, or a 5-GW horizon (~20% faster).
- **Wildcard later in the season (audit #10)** is only partly done: the planner weighs a Wildcard
  next GW against using or rolling; a Wildcard in a later week isn't planned. Second-half chips are
  planned once they're available (from GW20).
- **Price watch** isn't shown (below the 70% bar).
- **Replay scope.** The planner replay tests its transfer calls; chips in the replay follow the
  replay's fixed chip rules for both strategies, so the planner's chip timing isn't replay-tested.
  Three replays ran side by side, so some solves hit the 6 s limit, which adds a little noise.
- The first 2026/27 replay run planned for weeks after the replay's end (GW15) and lost there; the
  horizon now stops at the replay's last GW and 2026/27 was rerun.

## 4. Decisions for Advait

Each was the safest, easiest-to-undo choice; each is one constant or one small function.

1. **New dependency `highspy==1.16.1`** (requirements.txt): the solver; PuLP's CBC hangs on the
   planner's model. Without it the planner returns nothing and the old thresholds are used.
2. **Monotone transfers**: inside the 6-GW horizon a player you own is only sold and one you don't is
   only bought (no buy-and-sell-back; the Free Hit covers one-week swaps). Several times faster.
3. **Chips pinned** to chip_planner's weeks (play then or keep); the Wildcard only for next GW.
4. **Values**: Wildcard kept = 8 pts (the replay's Wildcard threshold); a free transfer left at the
   end = 1 pt (replay's best of 0/1/2); solver tolerance 0.5% (shown as BORDERLINE when the use and
   roll plans are closer than that).
5. **The replay's free-transfer rule** was corrected for both strategies: no +1 in a Wildcard / Free
   Hit week (it added one). Its baseline (58.50 pts/GW on these runs) isn't comparable with the
   earlier MODEL_CHECK numbers.
6. **Free Hit money** uses today's prices for every planned week.
7. **XI totals include autosubs** (My Squad and Season Tracker: +2.3 for your team), with the 0.58
   share of non-starts that are 0 minutes.
8. **Captain thresholds**: safe 15%+ owned, differential under 10% and within 80% of the best.
9. **Price watch**: suggest saving FPL's `price_change_percent` and the first projection's
   likelihood in the data files for a few weeks, then backtest those (not done: it changes the
   pipeline's output).
10. **Planner pages**: computed on Home, My Squad, the Transfer Planner and Use Chips (and the AI
    Analyst when a question is asked), not on Fixture Planner, Scout or Season Tracker.
11. The Transfer Planner's confidence % still comes from the best single move, not the plan.
12. The planner captains the top xPts player each week (Home and My Squad use Cap EV, which adds a
    small ceiling bonus), and its weekly points leave out autosubs (My Squad's XI total includes
    them), so Use Chips' Triple Captain table can name a different player than Home in a close call.
13. FPL's Wildcard / Free Hit free-transfer rule (kept, no +1) is taken from your brief; worth a
    check against FPL's wording, since the planner and the replay both use it.

## 5. How to review, and the merge order

1. Merge `phase3b` into `main` first (its own report: PLAN.md "Phase 3 step 2"), then
   `overnight-1218` (it starts from `phase3b`'s tip `a51b69e`, so it merges cleanly after it).
2. Per task, `git show <commit>` (table above). The design notes are in
   `docs/OVERNIGHT_PLAN_1218.md`, the replay and backtests in `docs/MODEL_CHECK.md`, the log in
   `docs/PLAN.md`.
3. Locally: `.venv\Scripts\python -m pip install highspy==1.16.1`, then
   `.venv\Scripts\python -m pytest -q` (236 tests) and `streamlit run fpl_dashboard.py` with Team
   5558831: Home's transfer card, the Transfer Planner's week-by-week table, the new Use Chips page,
   My Squad's XI total and captain lines.
4. Streamlit Cloud installs `highspy` from requirements.txt on the next deploy; nothing else changes
   in the workflows or the data files.
