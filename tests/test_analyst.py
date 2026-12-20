"""AI Analyst fixes (audit #20), with a stub instead of a real AI key or network."""
import logging
import time

import pandas as pd
import pytest

import fpl_phase7_analyst as an


def squad():
    rows = [(1, "Haaland", "Forward", 6.7, 30.0, 78.2), (2, "Salah", "Midfielder", 6.1, 28.0, 40.0),
            (3, "Saka", "Midfielder", 5.0, 26.0, 30.0), (4, "Gabriel", "Defender", 5.5, 20.0, 35.0),
            (5, "Pope", "Goalkeeper", 4.0, 18.0, 12.0)]
    df = pd.DataFrame(rows, columns=["player_id", "player_name", "position", "expected_pts", "pts_horizon", "selected_pct"])
    # the old model ranks them the other way round: the analyst must not use it
    df["predicted_pts"] = [1.0, 2.0, 3.0, 9.0, 4.0]
    df["price"], df["team_name"] = 6.0, "Club"
    return df


@pytest.fixture
def no_network(monkeypatch):
    """Stub every outside call: no odds, no news, no AI; capture what the AI would be sent."""
    sent = {}
    monkeypatch.setattr(an, "fetch_odds_batch", lambda *a, **k: {})
    monkeypatch.setattr(an, "load_transfer_memory", lambda gw: "")
    fetched = []
    monkeypatch.setattr(an, "fetch_all_sources", lambda name, *a, **k: fetched.append(name) or [])

    def fake_groq(question, context, chat_history=None, stream=False):
        sent["context"] = context
        return "Captain Haaland."
    monkeypatch.setattr(an, "call_groq", fake_groq)
    monkeypatch.setattr(an, "_provider", lambda: "groq")
    an._response_cache.clear()
    return sent, fetched


def ask(question, ft=1, bank=0.5, gw=15, chip_plan="TC GW16 · BB GW17"):
    sq = squad()
    xi = {"starting_xi": sq, "captain": sq.iloc[0], "vice_captain": sq.iloc[1], "bench": sq.head(0),
          "formation": "4-4-2", "total_xpts": 50.0}
    return an.run_analyst(question, sq, sq.head(0), sq, xi, bank, ft, ["Bench Boost"], gw, {}, {},
                          bootstrap={}, chip_plan=chip_plan)


def test_captain_news_for_the_top_3_by_expected_points(no_network):
    _, fetched = no_network
    ask("Who should I captain?")
    assert fetched[:3] == ["Haaland", "Salah", "Gabriel"]       # by expected_pts, in order


def test_prompt_has_the_chip_plan_and_this_seasons_rules(no_network):
    sent, _ = no_network
    ask("Should I bench boost?")
    assert "App's chip plan: TC GW16 · BB GW17" in sent["context"]
    assert "GW19 deadline" in sent["context"] and "up to 5" in sent["context"]


def test_cache_key_includes_free_transfers_bank_and_gw(no_network):
    sent, _ = no_network
    first = ask("Roll or use?", ft=1)
    assert not first["cached"]
    assert ask("Roll or use?", ft=1)["cached"]                    # same question, same state
    assert ask("Roll or use?", ft=1)["confidence"] == first["confidence"]   # not a made-up HIGH 85%
    for kw in ({"ft": 2}, {"bank": 1.5}, {"gw": 16}):
        assert not ask("Roll or use?", **kw)["cached"]


def test_player_context_uses_expected_points_and_ownership():
    text = an.build_player_context("Haaland", squad(), [], 15)
    assert "GW16 xPts: 6.70" in text and "Next 6 GWs: 30.0 pts" in text and "Owned: 78.2%" in text
    comp = an.build_comparison_context(["Haaland", "Salah"], squad(), 15)
    assert "6.70" in comp and "Haaland leads on points over the next 6 GWs (30.0)" in comp


def test_a_zero_percent_player_is_not_treated_as_fit():
    sq = squad()
    alerts = an.generate_proactive_alerts(sq, {}, {}, {1: 0, 2: None}, {}, {}, 15)
    titles = " ".join(a["title"] for a in alerts)
    assert "Haaland at risk" in titles and "Salah" not in titles
    assert an._chance({1: 0, 2: None}, 1) == 0 and an._chance({1: 0, 2: None}, 2) == 100


def test_a_slow_news_source_does_not_hold_up_the_answer(monkeypatch):
    monkeypatch.setattr(an, "FETCH_TIMEOUT", 0.1)                 # as_completed waits FETCH_TIMEOUT + 2
    quick = lambda *a, **k: {"source": "quick", "trust": "LOW", "content": "", "available": True}
    def slow(*a, **k):
        time.sleep(5)
        return quick()
    for name in ("fetch_api_football_lineup", "fetch_api_football_injuries", "fetch_newsapi_articles",
                 "fetch_reddit_sentiment", "fetch_understat_xg", "fetch_rss_news"):
        monkeypatch.setattr(an, name, quick)
    monkeypatch.setattr(an, "fetch_google_news", slow)
    t = time.time()
    out = an.fetch_all_sources("Saka", 3, "Arsenal", 15, {}, {3: 50}, "2026", force_full=True)
    assert time.time() - t < 3.5
    assert any(r["content"] == "Fetch timed out." for r in out)


def test_feeds_are_fetched_with_a_timeout(monkeypatch):
    seen = {}

    class Resp:
        content = b"<rss></rss>"
        def raise_for_status(self):
            pass

    def fake_get(url, timeout=None, headers=None):
        seen["timeout"] = timeout
        return Resp()
    monkeypatch.setattr(an.requests, "get", fake_get)
    an.fetch_rss_news("Saka", "BBC", "https://example.invalid/rss")
    assert seen["timeout"] == an.FETCH_TIMEOUT


def test_the_odds_key_stays_out_of_the_logs(monkeypatch, caplog):
    monkeypatch.setenv("ODDS_API_KEY", "SECRET123ODDS")
    monkeypatch.setattr(an, "_odds_quota_ok", lambda: True)
    monkeypatch.setattr(an, "_load_odds_cache", lambda: {})

    def boom(url, params=None, timeout=None):
        raise an.requests.ConnectionError(f"failed: {url}?apiKey={params['apiKey']}&regions=uk")
    monkeypatch.setattr(an.requests, "get", boom)
    with caplog.at_level(logging.WARNING):
        an.fetch_odds_batch(["Saka"], {})
    assert "SECRET123ODDS" not in caplog.text and "apiKey=***" in caplog.text


def test_keys_are_read_when_used(monkeypatch):
    monkeypatch.setattr(an, "_cfg_mod", None)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(an, "_provider", lambda: "groq")
    assert not an.analyst_status()["llm_ready"]
    monkeypatch.setenv("GROQ_API_KEY", "gsk_live_key_added_later")     # no re-import
    assert an.analyst_status()["llm_ready"] == an.GROQ_OK
