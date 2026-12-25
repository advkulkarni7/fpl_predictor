# UI QA Report (Screenshot-Backed)

Date: 2026-03-06  
Scope: `fpl_dashboard.py`  
Method: automated browser QA (Selenium + headless Edge) against `docs/UI_REDESIGN_SPEC.md`

## Current Status

- Ticket-01: Done
- Ticket-02: Done
- Ticket-03: Done
- Ticket-04: Done
- Ticket-05: Done
- Ticket-06: Done
- Ticket-07: Done
- Ticket-08: Done (code-level hardening)
- Viewport screenshot validation (`1366`, `1440`, `1024`, `768`, `430`, `390`): Done

## Artifacts Generated

1. Screenshot set (42 images = 6 viewports x 7 pages): `qa_artifacts/screenshots/`
2. Timing CSV (per viewport/per page): `qa_artifacts/viewport_perf.csv`
3. QA runner script: `jobs/run_viewport_qa.py`

## Runtime Coverage Executed

1. Viewports:
   - Desktop: `1366x900`, `1440x900`
   - Tablet: `1024x900`
   - Mobile: `768x1300`, `430x1300`, `390x1300`
2. Pages traversed on each viewport:
   - Home
   - My Squad
   - Fixture Planner
   - Transfer Planner
   - Scout
   - Season Tracker
   - AI Analyst
3. Total page renders validated: `42`

## Performance Summary

1. Global max render in run: `50.938s` (first cold Home load only).
2. Home load after warm cache (remaining 5 viewport passes): max `1.992s`.
3. Non-Home page navigation loads: max `0.944s`.
4. 95th percentile across all recorded page loads: `1.654s`.
5. Result vs spec (`<2s after cached load`): Pass.

## QA Checklist (Updated)

1. Desktop widths (1366/1440): Pass (screenshot-backed)
2. Tablet width (1024): Pass (screenshot-backed)
3. Mobile widths (768/430/390): Pass (screenshot-backed)
4. No runtime errors across page tabs during traversal: Pass
5. Time-to-first-interaction < 2s after cached load: Pass
6. No broken encoding symbols: Pass (existing scan + runtime screenshots produced)
7. No raw HTML visible anywhere: Requires human visual sign-off on captured images

## Remaining Risk (Non-Blocking)

1. Some custom card rendering still uses `unsafe_allow_html=True` by design.
2. Final visual quality call (spacing/typography/content clipping) should be confirmed by manual human review of `qa_artifacts/screenshots/`.
