"""QA part B: small fixes that are easy to break again."""
import sys
import types

import fpl_phase7_analyst as analyst


# ── B1: AI Analyst ──────────────────────────────────────────────────────────

def test_analyst_keys_read_from_streamlit_secrets(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    fake = types.SimpleNamespace(secrets={"GROQ_API_KEY": "gsk_test"})
    monkeypatch.setitem(sys.modules, "streamlit", fake)
    assert analyst._cfg_or_env("GROQ_API_KEY") == "gsk_test"
    monkeypatch.setenv("GROQ_API_KEY", "from_env")
    assert analyst._cfg_or_env("GROQ_API_KEY") == "from_env"
    # template placeholders count as no key
    monkeypatch.setenv("GROQ_API_KEY", "your_groq_api_key_here")
    fake.secrets = {}
    monkeypatch.setattr(analyst, "_cfg_mod", None)
    assert analyst._cfg_or_env("GROQ_API_KEY") == ""


def test_no_price_or_unconditional_dgw_quick_question():
    assert not any("price" in q.lower() for q in analyst.QUICK_QUESTIONS)
    assert "llm_ready" in analyst.analyst_status()
