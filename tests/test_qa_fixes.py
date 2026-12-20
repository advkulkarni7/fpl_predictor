"""QA part B: small fixes that are easy to break again."""
import sys
import types

import fpl_phase7_analyst as analyst
import transfer_maths as tm
from test_transfer_maths import base_squad, make_players


# ── B1: AI Analyst ──────────────────────────────────────────────────────────

def test_analyst_gets_the_transfer_planner_numbers():
    sq = base_squad()
    pool = make_players(100, {"Midfielder": [5.5], "Forward": [6.0]})
    singles = tm.single_moves(sq, pool, bank=2.0)
    nxt, five = tm.best_singles(singles)
    pairs = tm.pair_moves(sq, pool, bank=2.0, free_transfers=1)
    hits = tm.hit_options(singles, pairs, 1)["options"]
    txt = analyst.build_transfer_context({
        "recommendation": "USE NOW", "reasons": ["Strong gain"], "free_transfers": 1,
        "best_next": nxt, "best_horizon": five, "best_pair": pairs.iloc[0].to_dict(),
        "hits": hits.to_dict("records"),
    })
    assert "best-XI points" in txt
    assert f"OUT {nxt['out_name']} → IN {nxt['in_name']} | Next GW {nxt['gain_next']:+.2f} pts" in txt
    assert "after a -4 hit" in txt
    assert "Advice: USE NOW (1 free transfers)" in txt


def test_analyst_transfer_context_with_nothing_found():
    assert "TRANSFER ANALYSIS" in analyst.build_transfer_context(None)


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
