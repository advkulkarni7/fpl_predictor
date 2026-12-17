# Overnight plan (2026-12-17, branch `overnight-1217`)

Rules: local branch only, never push or touch `main`, commit each finished task, never commit
`data/`, `config.py` or keys, restore `data/` after any local pipeline run, run tests after
every code change, time-box each task to ~90 min, cache API calls in `analysis/cache/`.
The Use Chips plan is kept aside.

Branch base: `cbc4dee` (Step 1b already committed and pushed, so no extra first commit needed).

| # | Task | Est. | Depends on | Status |
|---|------|------|------------|--------|
| 0 | Branch, plan, gitignore `analysis/cache/` | 10 min | – | [ ] |
| 1 | `tests/`: AppTest smoke over 7 pages; rule tests (chips per half, FT estimate, budget maths); `docs/TESTING.md` | 60–90 min | 0 | [ ] |
| 2a | `analysis/fpl_cache.py` (cached, throttled, retrying client) + pull bootstrap, fixtures, all element-summaries | 30–45 min | 0 | [ ] |
| 2b | `analysis/players_gw15.csv` per-player table | 30 min | 2a | [ ] |
| 2c | Web research: 2026/27 rules, injuries, manager changes, summer and January transfers, set pieces | 45 min (parallel) | – | [ ] |
| 2d | `docs/SEASON_REPORT.md` (Step 2) | 60–90 min | 2b, 2c | [ ] |
| 3 | Walk-forward model check, no look-ahead, baselines; `docs/MODEL_CHECK.md` (Step 3) | 90–120 min | 2a | [ ] |
| 4 | GW16 briefing for team 5558831 | 30–45 min | 1, 3 | [ ] |
| 5 | Tier 2: more training history + new features + GK fix, keep only if better | 90 min | 3 | [ ] |
| 6 | Tier 2: 8-GW per-fixture projections in `precompute.py`; chip planner and Transfer Planner use them; back-compatible with today's files | 90 min | 1 | [ ] |
| 7 | Tier 2: profile Transfer Planner (~70 s) and Home first load (~14 s), aim < 10 s | 60–90 min | 1 | [ ] |
| 8 | Tier 3: selling prices from transfers + history | 60 min | 1 | [ ] |
| 9 | Tier 3: read-only audit `docs/AUDIT.md` | 60–90 min | 3 | [ ] |
| 10 | `docs/OVERNIGHT_REPORT.md` | 30 min | all | [ ] |

Order of work: 0 → 1 → 2a (start 2c in parallel) → 2b → 3 → 2d → 4 → 7 → 6 → 5 → 8/9 → 10.
Tier 2 order chosen by risk: speed (7) and projections (6) are code-contained and testable;
the model change (5) depends on 3's harness and has the most ways to go wrong.

## Log

