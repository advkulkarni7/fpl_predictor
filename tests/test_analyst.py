"""The AI Analyst (item 4): it answers from the app's figures, FPL's news and the collected news facts, names a
source and time for each, caches answers per question, team and data version, and shows one plain line on a
rate limit or timeout. A stand-in for the AI; no network."""
import re
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

import ai_client
import fpl_phase7_analyst as an
import news

NOW = datetime.now(timezone.utc)


def squad():
    rows = [(1, "Haaland", "Forward", 6.7, 30.0, 78.2, 13), (2, "Salah", "Midfielder", 6.1, 28.0, 40.0, 14),
            (3, "Saka", "Midfielder", 5.0, 26.0, 30.0, 1), (4, "Gabriel", "Defender", 5.5, 20.0, 35.0, 1),
            (5, "Pope", "Goalkeeper", 4.0, 18.0, 12.0, 17)]
    df = pd.DataFrame(rows, columns=["player_id", "player_name", "position", "expected_pts", "pts_horizon",
                                     "selected_pct", "team_id"])
    df["predicted_pts"] = [1.0, 2.0, 3.0, 9.0, 4.0]       # the old model: the analyst must not use it
    df["price"], df["team_name"] = 6.0, "Club"
    df["start_gw16"], df["start_gw17"], df["start_gw18"] = [0.9, 0.8, 0.85, 0.7, 1.0], 0.8, 0.8
    df["start_horizon"] = 0.8                              # Players' "Starts" (transfer_maths.add_value_columns)
    df["proj_gw16"], df["proj_gw17"] = df["expected_pts"], 5.0
    return df


def bootstrap():
    el = lambda i, web, first, second, team, **kw: {"id": i, "web_name": web, "first_name": first, "second_name": second,
                                                    "known_name": "", "team": team, "news": "", "news_added": None,
                                                    "chance_of_playing_next_round": None, **kw}
    return {"teams": [{"id": 1, "name": "Arsenal"}, {"id": 13, "name": "Man City"}, {"id": 14, "name": "Liverpool"}],
            "events": [], "elements": [
                el(1, "Haaland", "Erling", "Haaland", 13), el(2, "Salah", "Mohamed", "Salah", 14),
                el(3, "Saka", "Bukayo", "Saka", 1, news="Hamstring injury - 75% chance of playing",
                   chance_of_playing_next_round=75, news_added=news.iso(NOW - timedelta(hours=3))),
                el(4, "Gabriel", "Gabriel", "dos Santos Magalhães", 1), el(5, "Pope", "Nick", "Pope", 17)]}


NEWS = {**news.empty(), "items": [
    {"id": "a", "feed": "bbc", "source": "BBC", "headline": "Saka ruled out for three weeks with hamstring injury",
     "link": "https://x", "player_id": 3, "team_id": 1,
     "published": news.iso(NOW - timedelta(hours=2)), "type": "injury", "status": "out", "expected_return": None,
     "fact": "Saka: hamstring injury, out for three weeks", "state": "fact"}]}


@pytest.fixture
def ai(monkeypatch):
    """A stand-in for Groq: records what it's sent, answers citing the BBC."""
    sent = []

    def fake(question, context, chat_history=None):
        sent.append({"question": question, "context": context, "history": chat_history})
        return ai_client.Reply("Saka is out for three weeks (BBC, 2h ago). **Captain Haaland.**", 2000, 500,
                               "stop", 80)
    monkeypatch.setattr(an, "call_groq", fake)
    monkeypatch.setattr(an, "_provider", lambda: "groq")
    an._response_cache.clear()
    an._usage.clear()
    an._requests_left[0] = None
    return sent


def ask(question, ft=1, bank=0.5, version="v1", team=5558831, chip_plan="FH GW17 +7.1 pts · BB GW19 +4.9 pts"):
    sq = squad()
    xi = {"starting_xi": sq, "captain": sq.iloc[0], "vice_captain": sq.iloc[1], "bench": sq.head(0),
          "formation": "4-4-2", "total_xpts": 50.0}
    calls = {"transfer": "ROLL", "move": "No moves in GW16 (roll)", "why": "Beats using it by 1.5 pts over 6 GWs",
             "move_ids": [], "captain": "Haaland (6.70 xPts, captain score 13.6)", "vice": "Salah"}
    return an.run_analyst(question, sq, sq, xi, bank, ft, ["Free Hit", "Bench Boost"], 15, {3: 75},
                          bootstrap=bootstrap(), chip_plan=chip_plan, calls=calls, news_data=NEWS, team_id=team,
                          data_version=version, data_time="20 Dec 12:53 UTC")


def test_the_context_has_the_apps_calls_chips_and_rules(ai):
    ask("Should I play a chip?")
    ctx = ai[0]["context"]
    assert "Transfer: ROLL | No moves in GW16 (roll) | why: Beats using it by 1.5 pts over 6 GWs" in ctx
    assert "Captain: Haaland (6.70 xPts, captain score 13.6) | vice: Salah" in ctx
    assert "Chips: FH GW17 +7.1 pts · BB GW19 +4.9 pts" in ctx
    assert "GW19 deadline" in ctx and "up to 5" in ctx and "Data: 20 Dec 12:53 UTC" in ctx


def test_a_player_asked_about_comes_with_projections_start_chances_and_dated_news(ai):
    ask("Is Saka fit?")
    ctx = ai[0]["context"]
    assert "=== PLAYER: Saka (in your squad, Club, Midfielder" in ctx
    # the Players page's figures (pts_horizon from transfer_maths), never a sum of the weeks made here
    assert ("App projections: GW16 5.0 pts, next 6 GWs (GW16\u201321) 26.0 pts | chance of starting GW16: 85% (his "
            "details) | starts over the next 6 GWs (GW16\u201321): 80% (Players)") in ctx      # batch 2: spans named
    assert "FPL news: Hamstring injury - 75% chance of playing (75% chance of playing) (FPL, 3h ago)" in ctx
    assert "News: Saka: hamstring injury, out for three weeks (BBC, 2h ago)" in ctx


def test_an_unconfirmed_fact_on_its_own_isnt_sent_to_the_analyst():
    """Only the News view shows an unconfirmed fact (Reddit) that FPL or a direct source doesn't back."""
    row = squad().iloc[0]
    item = {**NEWS["items"][0], "id": "g", "feed": "reddit", "source": "r/FantasyPL", "player_id": 1,
            "fact": "Haaland: knee injury, out", "headline": "Haaland out with knee injury"}
    text, sources = an.build_player_context(row, None, {**news.empty(), "items": [item]}, 15, NOW, in_squad=True)
    assert "knee injury" not in text and "No confirmed news on Haaland; there are unconfirmed" in text and sources == []
    backed = {**item, "id": "b", "feed": "bbc", "source": "BBC", "fact": "Haaland: knee, out"}
    text, _ = an.build_player_context(row, None, {**news.empty(), "items": [item, backed]}, 15, NOW, in_squad=True)
    assert "News: Haaland: knee injury, out (r/FantasyPL, 2h ago)" in text


def test_a_fact_whose_headline_backs_no_status_isnt_sent_to_the_analyst():
    row = squad().iloc[0]
    item = {**NEWS["items"][0], "id": "s", "player_id": 1, "type": "rotation", "status": None,
            "headline": "Man City team news: Haaland starts", "fact": "Haaland: starts"}
    text, sources = an.build_player_context(row, None, {**news.empty(), "items": [item]}, 15, NOW, in_squad=True)
    assert "Haaland: starts" not in text and "No confirmed news on Haaland; there are unconfirmed" in text and sources == []


def test_a_player_with_only_unconfirmed_reports_gets_a_pointer_to_the_news_view_not_the_reports(ai):
    """An 'injury, out' from Reddit only: the analyst says there are unconfirmed reports in the News view and
    never what they say; asked about the squad's injuries, he's included."""
    gk = {**NEWS["items"][0], "id": "u", "feed": "reddit", "source": "r/FantasyPL", "player_id": 5, "team_id": 17,
          "headline": "Newcastle lose Pope to injury", "fact": "Pope: injury, out", "status": None}
    data = {**news.empty(), "items": [gk]}
    text, sources = an.build_player_context(squad().iloc[4], None, data, 15, NOW, in_squad=True)
    assert "No confirmed news on Pope; there are unconfirmed reports in the News view." in text
    assert "injury, out" not in text and "FantasyPL" not in text and sources == []
    assert news.unconfirmed_only(data, 5, NOW) and not news.unconfirmed_only(news.empty(), 5, NOW)
    assert "start what you say about him with that sentence word for word" in an.SYSTEM_PROMPT
    assert "never say what the reports might say" in an.SYSTEM_PROMPT
    sq = squad()
    xi = {"starting_xi": sq, "captain": sq.iloc[0], "vice_captain": sq.iloc[1], "bench": sq.head(0),
          "formation": "4-4-2", "total_xpts": 50.0}
    an.run_analyst("Any injury news on my players?", sq, sq, xi, 0.5, 1, [], 15, {}, bootstrap=bootstrap(),
                   chip_plan="", calls={}, news_data=data, team_id=5558831, data_version="v9")
    ctx = ai[-1]["context"]
    assert "=== PLAYER: Pope" in ctx and "unconfirmed reports in the News view" in ctx and "FantasyPL" not in ctx


def test_the_transfer_part_quotes_the_transfers_pages_plan_cards():
    """The same cards as the Transfers page (transfer_view.plan_cards), with its figures and words."""
    import transfer_view as tv
    import ui_html
    cards = [tv.PlanCard("use", "Use now", "GW17: Isak \u2192 Calvert-Lewin", 321.3, 0.0, True, ""),
             tv.PlanCard("roll", "Roll", "Roll the free transfer", 321.2, -0.1, False, ""),
             tv.PlanCard("hit", "With a \u22124 hit", "GW17: Isak \u2192 Thiago, Hill \u2192 Gabriel", 322.0, 0.7, False,
                         "Under the 2 pts a hit must gain")]
    assert an.build_transfer_context(cards).splitlines() == [
        "=== TRANSFERS PAGE (app): the plans over the next 6 GWs, hits taken off ===",
        "Use now: 321.3 pts over 6 GWs (Chosen) | next GW: GW17: Isak \u2192 Calvert-Lewin",
        f"Roll: 321.2 pts over 6 GWs ({ui_html.plan_gap_text(-0.1)}) | next GW: Roll the free transfer",
        f"With a \u22124 hit: 322.0 pts over 6 GWs ({ui_html.plan_gap_text(0.7)}) | next GW: GW17: Isak \u2192 Thiago, "
        "Hill \u2192 Gabriel | why not chosen: Under the 2 pts a hit must gain"]
    for card in cards[1:]:                    # the page's card says the same words
        assert ui_html.plan_gap_text(card.gap) in ui_html.plan_card_html(card.title, card.first_line, card.total,
                                                                         card.gap, card.chosen, card.note)
    assert an.build_transfer_context(None) == "" and an.build_transfer_context([]) == ""


FH_ROWS = [  # chip_planner.free_hit_rows' shape
    {"player_id": 9, "name": "Tzolakis", "club": "HUL", "pos": "GK", "price": 4.7, "pts": 4.3, "role": "", "keep": True,
     "slot": "XI"},
    {"player_id": 1, "name": "Haaland", "club": "MCI", "pos": "FWD", "price": 15.9, "pts": 5.9, "role": "C",
     "keep": True, "slot": "XI"},
    {"player_id": 8, "name": "Jacquet", "club": "LIV", "pos": "DEF", "price": 5.3, "pts": 4.0, "role": "", "keep": False,
     "slot": "XI"},
    {"player_id": 7, "name": "Kinsky", "club": "TOT", "pos": "GK", "price": 4.5, "pts": 3.5, "role": "", "keep": False,
     "slot": "Bench GK"}]


def test_in_a_free_hit_week_the_free_hit_part_is_the_chips_pages_list():
    """The answer said Wirtz was in the Free Hit squad (he wasn't): the analyst now gets Use Chips' list, early in
    the context, and may call only those players part of it."""
    fh = {"gw": 17, "summary": {"total": 52.6, "own_total": 46.6, "gain": 6.0}, "rows": FH_ROWS}
    assert an.build_free_hit_context(fh).splitlines() == [     # batch 2: each figure in its player's brackets
        "=== FREE HIT SQUAD, GW17 (app, the Chips page's list: the only players in the Free Hit squad) ===",
        "This week (GW17 only): Free Hit XI 52.6 pts vs 46.6 for your XI (+6.0)",
        "Starting XI: GK Tzolakis (HUL, \u00a34.7M, 4.3 pts, also in your squad); "
        "FWD Haaland (MCI, \u00a315.9M, 5.9 pts, captain, also in your squad); DEF Jacquet (LIV, \u00a35.3M, 4.0 pts)",
        "Bench, in autosub order: Bench GK: GK Kinsky (TOT, \u00a34.5M, 3.5 pts)"]
    assert an.build_free_hit_context(None) == "" and an.build_free_hit_context({"rows": []}) == ""
    sq = squad()
    xi = {"starting_xi": sq, "captain": sq.iloc[0], "vice_captain": sq.iloc[1], "bench": sq.head(0),
          "formation": "4-4-2", "total_xpts": 50.0}
    ctx, _ = an.assemble_context("Wirtz or Rogers?", sq, sq, xi, 0.5, 1, [], 15, {}, an.get_deadline_status({}, 15),
                                 free_hit=fh)
    assert ctx.index("=== FREE HIT SQUAD, GW17") < ctx.index("=== MY SQUAD")
    assert "=== FREE HIT SQUAD" not in an.assemble_context("Wirtz or Rogers?", sq, sq, xi, 0.5, 1, [], 15, {},
                                                           an.get_deadline_status({}, 15))[0]
    assert "call a player part of the Free Hit squad only if the FREE HIT SQUAD list names him" in an.SYSTEM_PROMPT


def test_a_player_outside_the_squad_is_marked_so():
    row = squad().iloc[0]
    text, _ = an.build_player_context(row, None, news.empty(), 15, NOW, in_squad=False)
    assert text.startswith("=== PLAYER: Haaland (not in your squad, ")


def test_no_recent_news_on_a_player_is_said(ai):
    ask("What about Haaland?")
    assert "No news on Haaland in the last 7 days." in ai[0]["context"]


def test_two_players_are_compared_with_the_scout_compares_rows(ai):
    ask("Haaland or Salah?")
    ctx = ai[0]["context"]
    assert "=== COMPARISON (app): Haaland vs Salah ===" in ctx
    assert "Haaland: 2.0 more points over 6 GWs (GW16\u201321)." in ctx       # batch 2: every span says its GWs


def test_the_old_model_is_never_the_figure(ai):
    ask("Who should I captain?")
    assert "Haaland Forward £6.0 xPts 6.70" in ai[0]["context"]


def test_the_sources_used_each_have_their_time(ai):
    out = ask("Is Saka fit?")
    assert out["sources"] == [{"name": "The app's figures", "when": "20 Dec 12:53 UTC"},
                              {"name": "BBC", "when": "2h ago"}]          # the answer cites the BBC, not FPL
    # an answer that cites no news lists the app's figures alone, never a source it didn't use
    assert an.sources_used("No citations here.", out["sources"]) == [out["sources"][0]]


def test_a_part_cut_for_length_takes_its_sources_with_it(ai, monkeypatch):
    monkeypatch.setattr(an, "CONTEXT_MAX_CHARS", 1000)         # room for the calls, squad and rules, not Saka
    out = ask("Is Saka fit?")
    assert "=== PLAYER: Saka" not in ai[0]["context"]
    assert out["sources"] == [{"name": "The app's figures", "when": "20 Dec 12:53 UTC"}]


def test_an_answer_is_cached_per_question_team_and_data_version(ai):
    first = ask("Roll or use?")
    assert not first["cached"] and first["tokens"] == 2500
    again = ask("roll or use? ")
    assert again["cached"] and again["answer"] == first["answer"] and len(ai) == 1
    for kw in ({"version": "v2"}, {"team": 54837}, {"ft": 2}, {"bank": 1.5}):
        assert not ask("Roll or use?", **kw)["cached"]


@pytest.mark.parametrize("err", [ai_client.AIBusy("rate limit", 12), ai_client.AIBusy("timeout")])
def test_a_rate_limit_or_timeout_shows_one_plain_line_and_is_not_cached(monkeypatch, ai, err):
    def busy(*a, **k):
        raise err
    monkeypatch.setattr(an, "call_groq", busy)
    out = ask("Captain?")
    # batch 2 (audit A7-08): Groq's wait when it gives one (12 s -> 15 seconds), else a minute
    want = "try again in 15 seconds" if err.retry_after else "try again in a minute"
    assert out["answer"] == f"The AI is busy right now \u2013 {want}" and out["busy"]
    assert not an._response_cache and not an._usage


def test_a_429_from_groq_itself_reaches_the_page_as_the_busy_line(monkeypatch):
    """The real call_groq on a 429 from the client: no exception, the busy line."""
    def urlopen(req, timeout=None):
        raise ai_client.urllib.error.HTTPError("u", 429, "Too Many Requests", {"retry-after": "20"}, None)
    monkeypatch.setattr(ai_client.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(an, "_key", lambda name: "gsk_test")
    monkeypatch.setattr(an, "_provider", lambda: "groq")
    an._response_cache.clear()
    assert ask("Who should I captain?")["answer"] == an.busy_text(20) == \
        "The AI is busy right now \u2013 try again in 20 seconds"


def test_any_other_failure_shows_a_plain_line(monkeypatch, ai):
    def broken(*a, **k):
        raise ai_client.AIError("HTTP 401: invalid key")
    monkeypatch.setattr(an, "call_groq", broken)
    assert ask("Captain?")["answer"] == an.FAILED


def test_questions_per_session_fit_whats_left_of_the_day():
    assert an.questions_left(0, 0, None) == an.SESSION_QUESTIONS == 10
    assert an.questions_left(4, 0, None) == 6
    assert an.questions_left(0, ai_client.GROQ_DAY_TOKENS - 2 * an.TOKENS_PER_QUESTION, None) == 2
    assert an.questions_left(0, 0, 3) == 3                    # Groq says 3 requests left today
    assert an.questions_left(12, 0, None) == 0 and an.questions_left(0, 10**9, None) == 0
    assert ai_client.GROQ_DAY_TOKENS // an.TOKENS_PER_QUESTION == 80   # the day holds about 80 answers


def test_answers_count_against_the_day_for_every_session(ai):
    ask("Captain?")
    assert an.session_questions_left(0) == min(10, (ai_client.GROQ_DAY_TOKENS - 2500) // an.TOKENS_PER_QUESTION, 80)
    assert an._requests_left[0] == 80


def test_alerts_treat_zero_percent_as_out():
    sq = squad()
    alerts = an.generate_proactive_alerts(sq, {}, {}, {1: 0, 2: None}, {}, {}, 15)
    titles = " ".join(a["title"] for a in alerts)
    assert "Haaland at risk" in titles and "Salah" not in titles
    assert an._chance({1: 0, 2: None}, 1) == 0 and an._chance({1: 0, 2: None}, 2) == 100


def test_only_the_apps_figures_and_the_collected_news_are_sent():
    import inspect
    src = inspect.getsource(an).replace(an.__doc__, "")     # the code, not the docstring saying what went
    for gone in ("requests.get", "newsapi", "rapidapi", "understat", "reddit", "the-odds-api", "feedparser"):
        assert gone not in src.lower(), gone
    assert not hasattr(an, "build_source_confidence") and not hasattr(an, "fetch_all_sources")


def test_the_models_are_current():
    assert ai_client.ANALYST_MODEL == "openai/gpt-oss-120b" and an.GEMINI_MODEL == "gemini-3.8-flash"


def test_keys_are_read_when_used(monkeypatch):
    monkeypatch.setattr(an, "_cfg_mod", None)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(an, "_provider", lambda: "groq")
    assert not an.analyst_status()["llm_ready"]
    monkeypatch.setenv("GROQ_API_KEY", "gsk_live_key_added_later")     # no re-import
    assert an.analyst_status()["llm_ready"]


def test_the_page_helpers():
    import ui_html
    s = ui_html.sources_html([{"name": "The app's figures", "when": "20 Dec 12:53 UTC"}, {"name": "BBC", "when": "2h ago"}])
    assert s == ("<div class='fl-small'>Sources used: The app&#39;s figures (20 Dec 12:53 UTC) &middot; BBC (2h ago)</div>")
    assert "3 questions left on this visit" in ui_html.questions_left_html(3, 10)
    assert "No questions left" in ui_html.questions_left_html(0, 10) and "up to 10 questions" in ui_html.questions_left_html(0, 10)
    a = ui_html.alerts_html([{"level": "critical", "title": "Saka at risk", "message": "25% chance of playing."}])
    assert "<b>Saka at risk</b>: 25% chance of playing." in a and "fl-dot" in a and "\n" not in a


# ── the page ──

def _page(monkeypatch, call):
    import html as _html
    from streamlit.testing.v1 import AppTest
    from conftest import ROOT, TEAM_ID, goto
    monkeypatch.setattr(an, "analyst_status", lambda: {"llm_ready": True, "provider": "groq"})
    monkeypatch.setattr(an, "_provider", lambda: "groq")
    monkeypatch.setattr(an, "call_groq", call)
    an._response_cache.clear()
    at = AppTest.from_file(str(ROOT / "fpl_dashboard.py"), default_timeout=600)
    at.session_state["cfg_team_id"] = TEAM_ID
    at.session_state["entry_gate_done"] = True
    at.session_state["_pending_ai_question"] = "Who should I captain this week?"
    goto(at, "AI Analyst")
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at, _html.unescape(" ".join(str(m.value) for m in at.markdown))


@pytest.mark.smoke
def test_in_a_free_hit_week_the_page_sends_the_same_15_as_use_chips(monkeypatch):
    """dashboard.free_hit_squad gives Use Chips its list and the analyst its Free Hit part: the same 15 names."""
    import html as _html
    import re as _re
    from conftest import goto
    seen = []

    def answer(question, context, chat_history=None):
        seen.append(context)
        return ai_client.Reply("ok (app). **ok**", 100, 10, "stop", 90)
    at, _ = _page(monkeypatch, answer)
    part = next((p for p in seen[0].split("\n\n") if p.startswith("=== FREE HIT SQUAD")), None)
    if part is None:   # batch 4 (audit A1-01): since batch 2 the list goes for any planned week, not next GW's only
        pytest.skip("no Free Hit in the test team's chip plan with today's data (used, or the plan doesn't play it)")
    entries = [e for line in part.splitlines()[2:] for e in line.split(": ", 1)[1].split("; ")]
    # batch 2: each player's club, price and points in his brackets ("GK Trafford (LEE, £5.2M, 4.5 pts)")
    names = [_re.match(r"(?:Bench GK: |Sub \d: )?(?:GK|DEF|MID|FWD) (.+?) \([A-Z]{3}, \u00a3", e).group(1)
             for e in entries]
    goto(at, "Use Chips")
    at.run()
    chips = _html.unescape(" ".join(str(m.value) for m in at.markdown))
    fh_list = _re.sub(r"<[^>]+>", " ", chips[chips.index("<div class='fh-list'"):])
    assert len(names) == 15 and all(n in fh_list for n in names), names


@pytest.mark.smoke
def test_the_page_shows_the_busy_line_on_a_429(monkeypatch):
    def busy(*a, **k):
        raise ai_client.AIBusy("rate limit", 20)
    at, text = _page(monkeypatch, busy)
    assert "The AI is busy right now \u2013 try again in 20 seconds" in text     # Groq's wait (batch 2, A7-08)
    assert "10 questions left on this visit" in text            # a busy answer doesn't count
    assert not any("Sources & Confidence" in str(e.label) for e in at.expander)


@pytest.mark.smoke
def test_the_page_shows_an_answer_with_its_sources_and_the_questions_left(monkeypatch):
    seen = []

    def answer(question, context, chat_history=None):
        seen.append(context)
        return ai_client.Reply("Captain Haaland (app). **Haaland.**", 1800, 400, "stop", 90)
    at, text = _page(monkeypatch, answer)
    assert "Captain Haaland (app)." in text and "Sources used: The app's figures (" in text
    assert "9 questions left on this visit" in text
    # in a Free Hit or Wildcard week the captain line names the squad that plays (batch 1)
    assert "=== THE APP'S CALLS FOR GW" in seen[0] and "Transfer: " in seen[0]
    assert re.search(r"\nCaptain( \((Free Hit|Wildcard) squad, the squad that plays GW\d+\))?: ", seen[0])
