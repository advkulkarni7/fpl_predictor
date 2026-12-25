# FPL Analytics

![Tests](https://github.com/advkulkarni7/fpl_predictor/actions/workflows/tests.yaml/badge.svg)

A Fantasy Premier League (FPL) planner. Enter your FPL Team ID, and it tells you which transfers to make, who to captain and when to play each chip.

**Live app: [fplanalytics.streamlit.app](https://fplanalytics.streamlit.app)**

It has three parts:
- a model that projects every player's points for the next 8 gameweeks (GWs);
- an optimiser that plans your transfers and chips over the next 6;
- a Streamlit app that shows the calls.

A scheduled GitHub Actions job keeps the data fresh.

## What the app shows

| Section | What you get |
|---|---|
| Home | This week's calls for your team: the transfer (or roll the free transfer), the captain, the chip plan |
| Transfers | A week-by-week plan for the next 6 GWs: which transfers, when to roll, and when a −4 hit pays |
| Chips | Which week to play each chip, with the Free Hit squad and the Bench Boost bench |
| Players | Every player's projected points, with search, filters and a fixture grid |
| More | Your season so far, how accurate the projections have been, settings, and an AI Analyst that answers questions from the app's own figures and the latest news |

## How it works

```
FPL's public API ─┐
Bookmakers' odds ─┼─> data job (GitHub Actions) ──> data/ (committed) ──> Streamlit app
Football news ────┘   precompute.py                                       fpl_dashboard.py
                                                                           + your team, live from FPL
```

- **Projections** (`fpl_model_v2.py`) model each fixture the way FPL scores it:
  - team strength from goals and expected goals (xG: the chance each shot had of going in), blended with bookmakers' odds;
  - each player's chance of starting and of playing 60 minutes, from logistic models;
  - each player's share of the team's chances, then goals, assists, clean sheets, saves, defensive contributions, bonus and cards.

  The next GW's number blends this model with an older XGBoost model (for midfielders) and with points per 90 minutes (for the other positions). The blend weights were chosen per position by testing.
- **Transfer plan** (`planner.py`): one integer programme (PuLP with the HiGHS solver) plans transfers, free-transfer rolls, hits and chips over the next 6 GWs together.
- **Chip plan** (`chip_planner.py`) plays at most one chip a week. A chip about to expire goes in the week where it adds the most points. Otherwise it holds a chip unless a week beats what that chip typically gains later in the half.
- **Data job** (`.github/workflows/precompute.yaml`): it checks every hour whether a run is due. It redoes the projections when a deadline passes, when something they use changes (prices, injuries, results), or when a deadline is near, and commits the results to `data/`.
- **Accuracy tracking** (`tracking.py`) saves each week's projections before the deadline, scores them once the GW is played, and shows the result in the app.

## How well it works

Every test predicts past weeks using only the data available before each deadline, on 2025/26 and 2026/27 so far. Full results are in [docs/MODEL_CHECK.md](docs/MODEL_CHECK.md).

- **Ranking players.** The test is rank correlation within each position: 1 means players finished exactly in the predicted order, 0 means no better than random. Two-season averages:

  | Forwards | Midfielders | Defenders | Goalkeepers |
  |---|---|---|---|
  | 0.57 | 0.54 | 0.45 | 0.36 |

- **Whole-season replays.** Each replay starts a fresh £100M squad and applies the same rules every week. In the test of 17 Dec 2026, on 2025/26, the app scored 60.1 points a GW against:
  - 55.6 picking by points per 90;
  - 50.0 chasing form;
  - 54.8 never transferring.
- **Weak spots:**
  - clean-sheet chances are only slightly better than the league average rate;
  - goalkeepers are the hardest to rank;
  - team news only reaches the app through FPL's own injury flags.

## Repository layout

| Path | What it is |
|---|---|
| `fpl_dashboard.py` | The Streamlit app |
| `app_nav.py`, `floodlit.py`, `ui_html.py` | The app's sections and URLs, its look, and the helpers that build page text |
| `team_view.py`, `transfer_view.py`, `captain_view.py`, `player_view.py`, `player_search.py`, `shirts.py`, `photos.py` | What each page shows, as plain functions the pages call |
| `season_record.py` | The Season page's records from FPL's history |
| `backend_reload.py` | Reloads changed modules after a deploy |
| `precompute.py` | The data job: fetches FPL's data, runs the models, writes `data/` |
| `fpl_model_v2.py` | The projection model |
| `fpl_phase1_model.py` | FPL API access, the player history cache and the older XGBoost model |
| `fpl_phase2_fixtures.py` | Fixture difficulty, blanks and doubles |
| `fpl_phase3_constraints.py` | Squad checks and team value per GW |
| `all_comps.py` | Cup and European fixture dates (for rotation) |
| `transfer_maths.py` | Transfers scored as the change in the best XI's points, plus FPL's rules |
| `planner.py`, `chip_planner.py` | The 6-GW transfer plan and the chip plan |
| `tracking.py` | Weekly scoring of the live projections |
| `projection_inputs.py`, `fpl_season.py` | What decides whether a data run is due; which season and fixtures count |
| `news.py`, `ai_client.py`, `fpl_phase7_analyst.py` | The news facts and the AI Analyst (Groq) |
| `top1k.py` | What the top 1,000 managers own and captain |
| `jobs/` | Steps of the data job (is a run due, news, top 1,000) and a browser QA script |
| `data/` | The data job's output, read by the app (committed by the job, not by hand) |
| `analysis/` | Backtests and experiments behind every model change, with their results in `analysis/out/` |
| `tests/` | The test suite (over 1,000 tests; GitHub runs it on every pull request and push to `main`) |
| `tools/ui_audit/` | Layout checks of every page at phone and laptop sizes (Playwright) |
| `docs/` | The plan and progress log, the model checks, audits and reports |
| `.github/workflows/` | The data job and the tests |
| `.streamlit/`, `.devcontainer/` | Streamlit's settings and a ready-made dev container |
| `config.example.py` | Template for `config.py`, which holds API keys and is never committed |
| `requirements*.txt` | The app's, the data job's and the tests' packages |
| `CLAUDE.md` | Working rules for the AI coding assistant used on this project |

## Run it locally

Python 3.11 or later.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; on macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run fpl_dashboard.py
```

The app reads the committed `data/` folder, so it works straight away. The AI Analyst is optional: to use it, copy `config.example.py` to `config.py` and add a free [Groq](https://console.groq.com) key.

To refresh the data yourself, or to run the tests:

```bash
pip install -r requirements-precompute.txt && python precompute.py
pip install -r requirements-dev.txt && pytest
```

## Documents

- [docs/PLAN.md](docs/PLAN.md): the plan, the progress log and the list of open items
- [docs/MODEL_CHECK.md](docs/MODEL_CHECK.md): every model test, with results and decisions
- [docs/AUDIT_2026-12-22.md](docs/AUDIT_2026-12-22.md): the latest full audit of the code
- [docs/TESTING.md](docs/TESTING.md): how the app is tested
- [docs/UI_REDESIGN_SPEC.md](docs/UI_REDESIGN_SPEC.md), [docs/UI_QA_REPORT.md](docs/UI_QA_REPORT.md): the March 2026 redesign spec and its QA report (historical)

Not affiliated with the Premier League or Fantasy Premier League. The data comes from FPL's public API.
