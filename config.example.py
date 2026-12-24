# ─────────────────────────────────────────
# FPL Analytics — Configuration Template
# ─────────────────────────────────────────
# INSTRUCTIONS:
#   1. Copy this file and rename it to config.py
#   2. Fill in your actual values below
#   3. Never commit config.py to git (it's in .gitignore)
#
# config.py is your local file with real keys.
# config.example.py is this template — safe to commit to GitHub.
# Keys only: every other setting lives in the code, the same on every copy (audit A14-11).

# ── AI Analyst and news facts ─────────────────────────────────────
# Groq: https://console.groq.com (free). The app's AI Analyst reads it from here locally or from
# Streamlit secrets; the data job's news facts read it from GitHub Actions secrets.
# Optional: GEMINI_API_KEY with ANALYST_PROVIDER = "gemini".
# The data job's other keys live only in GitHub Actions secrets: ODDS_API_KEY (The Odds API, free plan)
# and, optionally, REDDIT_CLIENT_ID / REDDIT_CLIENT_SECRET.
GROQ_API_KEY     = "your_groq_api_key_here"
