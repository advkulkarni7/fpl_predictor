# Overnight report: 2026-12-17

Branch: **`overnight-1217`** (local only, not pushed, `main` untouched). Base: `cbc4dee`.

## 1. GW16 briefing (team 5558831): deadline Fri 19 Dec 11:00 UTC

Full reasoning: `docs/GW16_BRIEFING.md`.

| Decision | Suggestion | Confidence |
|---|---|---|
| Transfer 1 | **Calafiori → Gabriel** (sell £5.5m, buy £8.3m). Arsenal host Man Utd (19th, 0 clean sheets). Calafiori has 265 minutes in his last 5. The app, the corrected model and the points-per-90 baseline all agree. | Medium-high |
| Transfer 2 | **Kostoulas → Calvert-Lewin** (£5.4m → £6.4m, leaves £0.6m), starting in a 3-4-3 over Belloumi. Or roll the FT to have 2 for the festive run. | Medium |
| Captain | **Haaland** (Hull at home), vice Gross | Medium-high |
| Chips | **Triple Captain Haaland now. Not the app's Bench Boost**: your bench (Raya, Konsa, an ill Van Hecke, Belloumi) is weak. Use GW17's FT to bring in a nailed cheap defender (Mukiele, Silva or Muharemović), then play BB and FH in GW17–19. First-half chips expire at the **GW19 deadline, 1 Jan 18:30 UTC**. | Low-medium |

The app's own advice: Calafiori → Gabriel and Kostoulas → Calvert-Lewin, Haaland captain, Bench Boost now, then FH GW17 and TC GW18. Its "+4.9 xPts" gains are measured against bench players who score nothing anyway; the real gain is about +2 to +3 each.

Check before the deadline: Van Hecke (illness, 75%) and the 18–19 Dec press conferences. The injury data dates from the morning of 17 Dec.

## 2. What's done

| Task | Result | Commit |
|---|---|---|
| T1 Tests | `tests/`: 7-page AppTest smoke test for team 5558831, plus 32 rule and feature tests (chips per half, FT estimate, budget maths, chip planner, inference-feature parity). Run with `.venv\Scripts\python -m pytest -q`; details in `docs/TESTING.md`. The fast tests pass. The smoke tests passed, but the Transfer Planner test once failed under heavy API load (see section 3). | `f4b2ea4`, `82393bc` |
| Bugs found by the tests | (1) **Budget:** an exact-fit transfer was rejected because 8.3 − 8.0 = 0.30000000000000071 > 0.3. Fixed by rounding to £0.1m. (2) **Chip planner:** best-XI could return more than 11 players when index labels were duplicated. Fixed. | `f4b2ea4` |
| T2 Season report (Step 2) | `docs/SEASON_REPORT.md`, with sources. `analysis/players_gw15.csv` covers 683 players, 54 columns. Key facts: Brighton are the FPL engine (best GD, 9 clean sheets, top MID and top two DEF); Hull are 6th and the in-form side; there are no blanks or doubles before mid-March; and DC specialists (Silva, Hill, Muharemović) hit the threshold in 10–11 of 15 matches. | `e85bb62`, `b46a437` |
| T3 Model check (Step 3) | `docs/MODEL_CHECK.md`: walk-forward over GW4–15 with no look-ahead, against three baselines. Main finding below. | `8522f47` |
| T4 GW16 briefing | `docs/GW16_BRIEFING.md` | `e257f1d` |
| T5 (partial) Model fix | **Off-by-one fixed:** next-GW features now include the latest match. Production used to ignore the most recent gameweek. **Opponent-strength fix:** the lookup used `str(id)` against int keys, so prediction always got 1.0. | `82393bc` |

**The key numbers from the model check.** These are within-position rank correlations for active players; higher is better.

| | Production as-is | With the off-by-one fix | Points per 90 (baseline) |
|---|---|---|---|
| All positions | 0.31 | 0.38 | 0.40 |
| GK | 0.16 | 0.16 | 0.33 |
| DEF | 0.28 | 0.37 | 0.37 |
| MID | 0.41 | 0.50 | 0.44 |
| FWD | 0.40 | 0.50 | 0.47 |
| Captain base pts (your squad, GW4–15) | 3.5 | 5.2 | 3.8 (your own picks: 6.7) |
| Recommended transfer, actual gain next GW | +1.6 | +3.0 | +2.6 |

In plain terms:
- **The fix is clearly worth merging:** it is better on every position and every measure.
- **Even fixed, the XGBoost model only ties a one-line baseline overall.** It's better for MID and FWD and much worse for goalkeepers.
- **Single-week points are mostly noise:** every method found only 11–15% of each week's top 20.
- **The q10–q90 intervals are too narrow** for regular starters: 64% coverage for goalkeepers against a target of 80%.

## 3. What didn't work or didn't get done

- **The machine slept from about 05:15 to 12:20 EST.**
  - Two background jobs hung and I stopped them: a local `precompute.py` run that was checking the fix end to end, and the Transfer Planner profiler.
  - `data/` was not modified, so nothing needed restoring.
  - This cost most of Tier 2 and all of Tier 3.
- **The fix isn't verified end to end.** It is checked by parity tests (the inference features equal the training formulas) and by the walk-forward "fixed" column, but no full precompute run has finished with it. After merging, the GitHub workflow will regenerate the predictions. Compare the Home page before and after.
- **T5, the rest of the model work, was not done:** extra history (vaastav dataset), xG/xA/DC features, a minutes model, and replacing the goalkeeper model with points per 90.
- **T6, the 8-GW per-fixture projections, was not started.**
- **T7, speed, has no results.** `analysis/profile_transfer_planner.py` times each backend function without Streamlit. It was still running after 10 minutes when the machine slept. That suggests one of the functions (the horizon plan or the double-transfer search, both pandas `iterrows` loops over about 680 players) is very slow on its own. I'm leaving the script uncommitted as unfinished work.
- **Tier 3 was not done:** selling prices (T8) and the audit (T9). Along the way, though, I confirmed **the app overstates your budget**. It values players at current prices, but FPL pays only half of any price rise: De Cuyper sells for £5.2m, not £5.7m. Across your squad that's about £1.5–2m.
- **A flaky test run:** the first full suite took 50 minutes and Transfer Planner failed once while my 683-player download was hitting the same API. Run alone, it passes in 117 s.
- **Research gaps:** see `docs/SEASON_REPORT.md` "Gaps". The main ones are injuries after 17 Dec, players one booking from a ban, League Cup quarter-final results, and Spurs' manager.

## 4. Decisions for you

1. **Merge the off-by-one fix (`82393bc`)?** I recommend yes. GW16 projections will change once the workflow re-runs.
2. **Goalkeepers:** replace the GK model with points per 90? It ranks goalkeepers twice as well in the walk-forward.
3. **Chip order this week:** my TC-now suggestion or the app's BB-now. Either works as long as all three chips are used by GW19.
4. **Next priority:**
   - Selling prices: a real budget bug of about £1.5–2m.
   - Speed: Transfer Planner takes about 70 s.
   - More model work.
   - 8-GW projections.

   My suggested order is selling prices, then speed, then the GK swap, then 8-GW projections.
5. **Step 4 must-haves:** I assumed transfers, captain, chip timing and value picks, as you said. Confirm, or edit `docs/PLAN.md`.
6. **Refresh Data:** it currently resets a manually entered free-transfer number to the estimate. Keep that, or preserve manual values?

## 5. How to review the branch and what to merge first

```powershell
git log --oneline main..overnight-1217
```

```powershell
git diff --stat main...overnight-1217
```

Merge order, safest and most valuable first:

1. **`f4b2ea4` tests plus the budget rounding and chip fixes.** Small code changes, all covered by tests.
2. **`82393bc` off-by-one fix.** It changes predictions; check Home after the next workflow run.
3. **Docs and analysis** (`e85bb62`, `b46a437`, `8522f47`, `e257f1d`, `cd8e64e`, this report). They don't touch the app.

The branch has no `data/` changes, so merging into a `main` that has newer bot data commits should be clean. To try it locally first:

```powershell
git switch main
```

```powershell
git merge --no-ff overnight-1217
```

```powershell
.venv\Scripts\python -m pytest -q
```

Then push when you're happy. I haven't pushed anything.
