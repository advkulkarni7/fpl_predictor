# Testing

Install the dev requirements once (includes pytest):

```powershell
.venv\Scripts\pip install -r requirements-dev.txt
```

Run everything (about 2–3 minutes; the smoke tests call the live FPL API):

```powershell
.venv\Scripts\python -m pytest -q
```

Only the fast rule tests (no network, a few seconds):

```powershell
.venv\Scripts\python -m pytest -q -m "not smoke"
```

## What is covered

- `tests/test_smoke_pages.py` (`smoke` marker): opens each of the 7 pages (Home, My Squad,
  Fixture Planner, Transfer Planner, Scout, Season Tracker, AI Analyst) with Streamlit AppTest
  for Team ID 5558831. Fails on any uncaught exception, on a fatal error banner (backend import,
  data load, schema), or if the page never gets past the entry gate. Projections come from the
  committed `data/` files; team data comes live from the FPL API.
- `tests/test_rules.py`:
  - Chips per half (`compute_chip_availability`): all four chips per half, windows from
    bootstrap (Wildcard/Free Hit from GW2), GW19/20 split fallback, played-chip parsing, GW38 cap.
  - Free-transfer estimate (`estimate_free_transfers`): team 5558831's real history → 2 FT,
    bank cap of 5, hits reset the bank, Wildcard/Free Hit keep it, late joiners, empty history.
  - Budget maths: an exact-fit transfer is allowed (float rounding), over-budget rejected,
    3-per-club limit, position match, two-move hit cost by free transfers.
  - Chip planner: best XI respects budget/formation/club cap; one chip per GW, none after expiry.

## Notes

- The smoke tests need network access. If the FPL API is down they fail at data load, not
  because of a code bug: check the error banner text in the failure message.
- Transfer Planner is the slow page (~70 s); the other pages take 1–15 s.
