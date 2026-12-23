# Testing

Use the repo's `.venv`. `-n auto` needs pytest-xdist, which `requirements-dev.txt` doesn't list:

```powershell
.venv\Scripts\pip install -r requirements-dev.txt pytest-xdist
```

Run everything (about 6 minutes on 12 cores, 22 Dec; the smoke tests call FPL's API):

```powershell
.venv\Scripts\python -m pytest -n auto
```

Only what CI runs (no smoke tests):

```powershell
.venv\Scripts\python -m pytest -n auto -m "not smoke"
```

## What there is

- About 990 tests in `tests/` (993 on 23 Dec: 137 smoke, 856 others), one file per area or
  fix batch.
- CI (`.github/workflows/tests.yaml`, on pushes to main and pull requests): every file compiles
  on Python 3.10-3.13 (`tests/test_syntax.py`), then `pytest -q -m "not smoke"` on 3.11-3.13.
  CI never opens a page: the smoke tests run only locally.
- Smoke tests (`smoke` marker): open the app's pages with Streamlit's AppTest for team 5558831
  (`conftest.TEAM_ID`). Projections come from the committed `data/` files (some tests point
  `FPL_DATA_DIR` at copies); team data comes live from FPL's API unless a test stubs it.
- The pages: Home, Transfers, Chips, Players (its Players, Fixtures and News views, and a
  player's page) and, under More, Season, Settings and the AI Analyst (only with a Groq key):
  `app_nav.SECTIONS`. Tests still open them by their old names: `conftest.goto(at, page)` looks
  the name up in `app_nav.WHERE` ("Transfer Planner" = Transfers, "Use Chips" = Chips,
  "Scout" = Players, "Fixture Planner" = Fixtures, "Season Tracker" = Season, "My Squad" =
  Home's "More about my team").
- `tests/test_smoke_pages.py` opens each page and fails on an uncaught exception, a fatal error
  banner, a page that never gets past the entry screen, or HTML that would show as text.
- `tests/test_rules.py`: chips per half; the free-transfer estimate (a fixed copy of team
  5558831's history to GW15 → 1 FT, the cap of 5, hits, Wildcard and Free Hit weeks, late
  joiners); the Free Hit squad's budget, formation and club cap; one chip a GW; FPL's selling
  prices.

## Notes

- If FPL's API is down, the smoke tests fail at data load, not on a code bug: read the error
  banner in the failure.
- Some tests skip on a day's data or the clock; `pytest -rs` lists each skip and why.
