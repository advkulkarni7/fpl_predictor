# Working rules

- App: `fpl_dashboard.py` on Streamlit Cloud, deployed from `main`. `precompute.py` runs in GitHub Actions and commits data files to `data/`. No database (we're removing it).
- Work one step at a time, and read the code before changing it.
- Never commit or push without my OK.
- After each change, run the app (Team ID 5558831) and check the affected pages.
- Prefer removing or simplifying code over adding to it. Keep the app working after every step.
- Log findings, decisions and progress in `docs/`, so a new session can pick up where the last one stopped.

The step-by-step plan and its progress live in `docs/PLAN.md`.
