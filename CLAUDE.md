# Working rules

- App: `fpl_dashboard.py` on Streamlit Cloud, deployed from `main`. `precompute.py` runs in GitHub Actions and commits data files to `data/`. No database.
- Work one step at a time, and read the code before changing it.
- Never commit or push without my OK.
- Never add Co-Authored-By or "Generated with Claude Code" lines to commits or pull requests.
- After each change, run the app (Team ID 5558831) and check the affected pages.
- Prefer removing or simplifying code over adding to it. Keep the app working after every step.
- Log findings, decisions and progress in `docs/`, so a new session can pick up where the last one stopped.

The step-by-step plan and its progress live in `docs/PLAN.md`.

# Text rules

For every word a user sees:
- Plain words, with jargon explained once.
- FPL short names (`web_name`).
- Money as "+£1.9M", percentages as "75%", never "-0.0".
- An ⓘ for any number that could look wrong.
