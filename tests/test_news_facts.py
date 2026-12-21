"""News facts (item 2): the AI's strict JSON is checked before a fact is kept, the data job keeps to half of
Groq's daily limit, and a missing key or a Groq failure never stops the run. Fixed AI answers; no network."""
import json
from datetime import timedelta

import pytest

import ai_client
import news
from test_news_collect import NOW, bootstrap, cn, fake_fetch, files, no_pause  # noqa: F401  (fixtures)


def item(headline, i=1, hours_ago=1):
    return {"id": f"id{i}", "feed": "bbc", "source": "BBC", "headline": headline, "link": f"https://x/{i}",
            "published": news.iso(NOW - timedelta(hours=hours_ago)), "player_id": None, "team_id": None,
            "type": None, "status": None, "expected_return": None, "fact": None, "state": "pending"}


def entry(**kw):
    base = {"i": 1, "about": "player", "player": "Saka", "club": None, "type": "injury", "status": "out",
            "expected_return": "three weeks", "fact": "Saka: hamstring injury, out for three weeks"}
    return {**base, **kw}


IDX = news.name_index(bootstrap())
SAKA = item("Saka ruled out for three weeks with hamstring injury")


def test_a_good_answer_becomes_a_fact_about_the_player():
    out = news.check_answer(entry(), SAKA, IDX)
    assert out["state"] == "fact" and out["player_id"] == 1 and out["team_id"] == 1
    assert (out["type"], out["status"], out["expected_return"]) == ("injury", "out", "three weeks")


def test_a_fact_naming_someone_not_in_the_headline_is_dropped():
    for bad in (entry(fact="Saka: out for three weeks, Martinelli to start"),        # a player
                entry(fact="Saka: Arsenal lose him for three weeks"),                # a club
                entry(fact="Saka: out for three weeks, a blow for man city"),        # a club in lower case
                entry(player="Martinelli", fact="Martinelli: out for three weeks")):  # the wrong player
        out = news.check_answer(bad, SAKA, IDX)
        assert out["state"] == "no_fact" and out["fact"] is None, bad


def test_a_club_the_ai_adds_from_its_own_knowledge_is_ignored_not_used():
    out = news.check_answer(entry(club="Chelsea"), SAKA, IDX)     # Chelsea isn't in the headline
    assert out["state"] == "fact" and (out["player_id"], out["team_id"]) == (1, 1)


def test_an_opponents_club_never_gets_the_fact():
    head = item("McFarlane on Palmer's fitness as he returns v Crystal Palace")
    out = news.check_answer(entry(player="Palmer", club="Crystal Palace", status="fit", expected_return=None,
                                  fact="Palmer: returns v Crystal Palace"), head, IDX)
    assert (out["player_id"], out["team_id"]) == (7, 8)           # Kaine Palmer is the Palace one
    head = item("McFarlane on Palmer's fitness as he returns v Arsenal")
    out = news.check_answer(entry(player="Palmer", club="Arsenal", status="fit", expected_return=None,
                                  fact="Palmer: returns v Arsenal"), head, IDX)
    assert out["state"] == "no_fact"                              # two Palmers, neither at Arsenal: no guess


def test_a_full_name_fpl_spells_differently_matches_on_the_surname():
    assert news.match_player("Bukayo Saka", None, IDX) == (1, 1)
    assert news.match_player("Buk Saka", None, IDX) == (1, 1)
    assert news.match_player("Somebody Palmer", 8, IDX) == (7, 8)


def test_an_expected_return_without_a_time_is_cleared():
    head = item("When Saka is expected to return after hamstring injury")
    out = news.check_answer(entry(status=None, expected_return="When Saka is expected to return",
                                  fact="Saka: hamstring injury, return timeline"), head, IDX)
    assert out["state"] == "fact" and out["expected_return"] is None


def test_a_status_the_headline_doesnt_say_is_cleared():
    head = item("Worrying injury to Saka after Palace draw")
    out = news.check_answer(entry(status="out", expected_return=None, fact="Saka: worrying injury"), head, IDX)
    assert out["state"] == "fact" and out["status"] is None        # "worrying injury" isn't "out"
    head = item("Saka a doubt for Boxing Day with hamstring fear")
    out = news.check_answer(entry(status="doubtful", expected_return=None, fact="Saka: hamstring fear, a doubt"),
                            head, IDX)
    assert out["status"] == "doubtful"


def test_a_status_word_the_headline_doesnt_use_drops_the_fact():
    """Before, only the status was cleared and 'Raya: injury, out' kept its 'out' (the branch run, 21 Dec)."""
    lost = item("Arsenal held by Newcastle rally and lose Saka to injury")
    for fact, status in (("Saka: injury, out", "out"), ("Saka: injury, doubtful", "doubtful"),
                         ("Saka: fit", "fit"), ("Saka: back in training", "back in training"),
                         ("Saka: injury, out", None)):
        why = []
        news.read_answer(json.dumps({"items": [entry(status=status, expected_return=None, fact=fact)]}),
                         [lost], IDX, why)
        assert news.check_answer(entry(status=status, expected_return=None, fact=fact), lost, IDX)["state"] == \
            "no_fact" and why and "the headline doesn't" in why[0], fact
    fitness = item("Saka fitness update after weekend win")              # 'fitness' doesn't say 'fit'
    assert news.check_answer(entry(status="fit", expected_return=None, fact="Saka: fit"), fitness, IDX)["state"] \
        == "no_fact"
    kept = news.check_answer(entry(status="fit", expected_return=None, fact="Saka: fitness update"), fitness, IDX)
    assert kept["state"] == "fact" and kept["status"] is None
    limps = item("Saka limps out of the Emirates with knock")
    out = news.check_answer(entry(status="doubtful", expected_return=None, fact="Saka: limps out"), limps, IDX)
    assert out["state"] == "fact" and out["fact"] == "Saka: limps out"
    back = item("Saka back in training ahead of Boxing Day")
    assert news.check_answer(entry(status="back in training", expected_return=None,
                                   fact="Saka: back in training"), back, IDX)["status"] == "back in training"


@pytest.mark.parametrize("headline, status, fact", [
    ("Saka head injury not a 'big concern' - Arsenal boss", "doubtful", "Saka: head injury, not a big concern"),
    ("Arteta: Saka hamstring no concern ahead of Boxing Day", "doubtful", "Saka: hamstring, no concern"),
    ("No injury fears for Saka after early substitution", "doubtful", "Saka: no injury fears"),
    ("Saka not out of Boxing Day clash despite knock", "out", "Saka: knock, not out of Boxing Day clash"),
    ("Saka not ruled out of Boxing Day clash", "out", "Saka: not ruled out of Boxing Day clash"),
    ("Arteta says Saka isn't fit for Boxing Day", "fit", "Saka: not fit for Boxing Day"),
    ("Saka no injury worry for Arsenal", "doubtful", "Saka: no injury worry"),
])
def test_a_negated_status_word_doesnt_count(headline, status, fact):
    """ESPN's 'Alex Scott head injury not a 'big concern'' came back doubtful (the forced run, 21 Dec)."""
    out = news.check_answer(entry(status=status, expected_return=None, fact=fact), item(headline), IDX)
    assert out["state"] == "fact" and out["status"] is None, out


def test_a_negated_headline_doesnt_back_the_word_in_a_fact():
    for headline, fact in (("Saka not ruled out of Boxing Day clash", "Saka: ruled out of Boxing Day clash"),
                           ("Arteta says Saka isn't fit for Boxing Day", "Saka: fit for Boxing Day")):
        assert news.check_answer(entry(status=None, expected_return=None, fact=fact), item(headline),
                                 IDX)["state"] == "no_fact", fact


def test_the_same_words_without_a_negation_still_count():
    for headline, status in (("Concern for Saka ahead of Boxing Day", "doubtful"),
                             ("Saka a doubt for Boxing Day with hamstring fear", "doubtful"),
                             ("Saka ruled out for three weeks", "out"),
                             ("No Saka as Arsenal fear the worst over hamstring", "doubtful"),   # 'no' isn't on 'fear'
                             ("Saka fit for Boxing Day, says Arteta", "fit")):
        out = news.check_answer(entry(status=status, expected_return=None, fact="Saka: update"), item(headline), IDX)
        assert out["status"] == status, headline
    assert news.says("saka not a big concern", "concern") is False and news.says("big concern", "concern")


def test_the_direct_sources_headlines_go_to_the_ai_before_google_news():
    google = [{**item(f"Saka google {k}", 10 + k, hours_ago=k / 10), "feed": "google_news"} for k in (1, 2, 3)]
    direct = [{**item(f"Saka {f} news", 20 + k, hours_ago=5 + k), "feed": f} for k, f in enumerate(("espn", "bbc"))]
    order = [it["headline"] for it in news.to_send(google + direct, NOW)]
    assert order == ["Saka espn news", "Saka bbc news", "Saka google 1", "Saka google 2", "Saka google 3"]
    assert "out, fit, doubtful or back in training only if the headline uses them" in news.FACTS_PROMPT


def test_a_fact_about_someone_else_is_not_filed_under_the_player():
    head = item("Saka, Martinelli & Gabriel injury updates after Brentford draw")
    out = news.check_answer(entry(player="Martinelli", status=None, expected_return=None,
                                  fact="Saka: injury updates on Martinelli & Gabriel"), head, IDX)
    assert out["state"] == "no_fact"


def test_the_log_says_why_a_fact_was_dropped():
    why = []
    news.read_answer(json.dumps({"items": [entry(fact="Saka: out, Martinelli starts")]}), [SAKA], IDX, why)
    assert why == ["'Saka ruled out for three weeks with hamstring injury': fact names 'Martinelli'"]


def test_a_date_or_number_the_headline_doesnt_give_is_never_kept():
    for bad in (entry(expected_return="27 Dec"), entry(expected_return="2-3 weeks"),
                entry(fact="Saka: out until 2 January"), entry(fact="Saka: out for three weeks, back on Boxing Day")):
        assert news.check_answer(bad, SAKA, IDX)["state"] == "no_fact", bad
    dated = item("Haaland expected back 27 Dec after knee knock")
    ok = news.check_answer(entry(player="Haaland", expected_return="27 Dec", status="out",
                                 fact="Haaland: knee knock, expected back 27 Dec"), dated, IDX)
    assert ok["state"] == "fact" and ok["expected_return"] == "27 Dec" and ok["player_id"] == 5


def test_bad_json_or_a_missing_entry_keeps_the_headline_without_a_fact():
    batch = [SAKA, item("Haaland doubtful with knee knock", 2)]
    assert [a["state"] for a in news.read_answer("{not json", batch, IDX)] == ["no_fact", "no_fact"]
    one = json.dumps({"items": [entry()]})                       # nothing for headline 2
    assert [a["state"] for a in news.read_answer(one, batch, IDX)] == ["fact", "no_fact"]
    wrong = json.dumps({"items": [entry(type="hamstring"), entry(i=2, status="probably out")]})
    assert [a["state"] for a in news.read_answer(wrong, batch, IDX)] == ["no_fact", "no_fact"]


def test_an_ambiguous_name_attaches_the_fact_to_the_club():
    gab = item("Gabriel injury blow for Arsenal ahead of Brentford trip")
    out = news.check_answer(entry(player="Gabriel", club="Arsenal", status=None, expected_return=None,
                                  fact="Gabriel: injury blow for Arsenal"), gab, IDX)
    assert out["state"] == "fact" and out["player_id"] is None and out["team_id"] == 1


def test_nothing_about_a_player_or_club_is_irrelevant():
    out = news.check_answer(entry(about="none", player=None, fact=None), item("Saka scores twice"), IDX)
    assert out["state"] == "irrelevant" and out["fact"] is None


def test_only_headlines_are_sent():
    msgs = news.facts_messages([SAKA, item("Haaland doubtful", 2)])
    assert msgs[1]["content"] == "1. Saka ruled out for three weeks with hamstring injury\n2. Haaland doubtful"
    assert "never work out a date" in msgs[0]["content"].lower()


# ── the data job ──

class FakeAI:
    """Groq stand-in: answers every headline as a fact about Saka-style news, counting calls and tokens."""

    def __init__(self, fail=None, tokens=1500):
        self.calls, self.fail, self.tokens = [], fail, tokens

    def __call__(self, key, model, messages, max_tokens, json_schema=None, reasoning_effort=None):
        self.calls.append({"model": model, "schema": json_schema, "lines": messages[1]["content"].split("\n")})
        if self.fail:
            raise self.fail
        heads = [ln.split(". ", 1)[1] for ln in messages[1]["content"].split("\n")]
        ans = [entry(i=k, player=h.split()[0], fact=f"{h.split()[0]}: injury update", expected_return=None)
               for k, h in enumerate(heads, 1)]
        return ai_client.Reply(json.dumps({"items": ans}), self.tokens // 3, self.tokens - self.tokens // 3,
                               "stop", 90)


def pending(n):
    return [item(f"Saka injury update number {k}", k, hours_ago=k / 100) for k in range(1, n + 1)]


def test_new_items_are_sent_in_batches_with_the_strict_schema_on_the_facts_model():
    ai = FakeAI()
    items, info, usage = cn.add_facts(pending(25), IDX, "key", {}, NOW, ai, lambda s: None)
    assert [len(c["lines"]) for c in ai.calls] == [cn.BATCH_ITEMS, 5]
    assert all(c["model"] == ai_client.FACTS_MODEL and c["schema"] == news.FACTS_SCHEMA for c in ai.calls)
    assert info["status"] == "ok" and info["sent"] == 25 and info["facts"] == 25 and info["tokens"] == 3000
    assert usage["runs"] == [[news.iso(NOW), 3000, 2]]
    assert all(it["state"] == "fact" for it in items)


def test_a_run_makes_at_most_two_calls_and_the_rest_wait():
    ai = FakeAI()
    items, info, _ = cn.add_facts(pending(70), IDX, "key", {}, NOW, ai, lambda s: None)
    assert len(ai.calls) == cn.MAX_CALLS_PER_RUN and info["pending"] == 70 - 2 * cn.BATCH_ITEMS


def test_the_data_job_keeps_to_half_of_groqs_daily_limit():
    assert cn.FACTS_BUDGET_TOKENS * 2 == ai_client.GROQ_DAY_TOKENS == 200_000
    assert cn.FACTS_BUDGET_REQUESTS * 2 == ai_client.GROQ_DAY_REQUESTS == 100
    assert cn.MAX_CALLS_PER_RUN * 24 <= cn.FACTS_BUDGET_REQUESTS          # hourly runs can't pass the requests
    near = {"runs": [[news.iso(NOW - timedelta(hours=2)), cn.FACTS_BUDGET_TOKENS - 4000, 10],
                     [news.iso(NOW - timedelta(hours=30)), 90_000, 30]]}    # over a day ago: doesn't count
    ai = FakeAI()
    _, info, _ = cn.add_facts(pending(5), IDX, "key", near, NOW, ai, lambda s: None)
    assert not ai.calls and info["status"].startswith("ok (daily budget reached")
    _, info, usage = cn.add_facts(pending(5), IDX, "key", {"runs": near["runs"][1:]}, NOW, ai, lambda s: None)
    assert len(ai.calls) == 1 and len(usage["runs"]) == 1                 # the 30-hour-old run is dropped


def test_without_a_key_or_when_groq_fails_the_items_wait_and_facts_say_skipped():
    items, info, _ = cn.add_facts(pending(3), IDX, "", {}, NOW, FakeAI(), lambda s: None)
    assert info["status"] == "skipped (no GROQ_API_KEY)" and all(it["state"] == "pending" for it in items)
    for err in (ai_client.AIBusy("rate limit"), ai_client.AIBusy("timeout"), ai_client.AIError("HTTP 401")):
        items, info, _ = cn.add_facts(pending(3), IDX, "key", {}, NOW, FakeAI(fail=err), lambda s: None)
        assert info["status"].startswith("skipped (Groq") and all(it["state"] == "pending" for it in items)


def test_a_short_rate_limit_wait_is_retried_once():
    waits = []
    ai = FakeAI(fail=ai_client.AIBusy("rate limit", retry_after=7))
    cn.add_facts(pending(1), IDX, "key", {}, NOW, ai, waits.append)
    assert waits == [7] and len(ai.calls) == 2


def test_an_item_waiting_two_days_is_kept_without_a_fact():
    old = item("Saka injury update", hours_ago=news.PENDING_MAX_HOURS + 1)
    items, info, _ = cn.add_facts([old], IDX, "key", {}, NOW, FakeAI(), lambda s: None)
    assert info is None and items[0]["state"] == "no_fact"


def test_a_whole_run_with_facts_records_them_in_pipeline_meta(files):
    path, meta = files
    ai = FakeAI()
    cn.run(NOW, False, {"GROQ_API_KEY": "key"}, fake_fetch(), path, meta, ai, lambda s: None)
    m = json.loads(meta.read_text(encoding="utf-8"))
    assert m["news_facts"]["status"] == "ok" and m["news_facts"]["model"] == ai_client.FACTS_MODEL
    assert m["news_facts"]["tokens"] == 1500 * len(ai.calls) and m["status"] == "ready" and m["warnings"] == []
    data = news.load(path)
    assert any(it["state"] == "fact" and it["feed"] != "fpl" for it in data["items"])


def test_a_run_without_a_key_still_finishes(files):
    path, meta = files
    out = cn.run(NOW, False, {}, fake_fetch(), path, meta)
    assert out["written"]
    assert json.loads(meta.read_text(encoding="utf-8"))["news_facts"]["status"] == "skipped (no GROQ_API_KEY)"


# ── the client ──

class Resp:
    def __init__(self, body, headers=None):
        self.body, self.headers = body, headers or {}

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_the_client_reads_the_answer_tokens_and_the_requests_left(monkeypatch):
    body = json.dumps({"choices": [{"message": {"content": " ok "}, "finish_reason": "stop"}],
                       "usage": {"prompt_tokens": 10, "completion_tokens": 5}}).encode()
    seen = {}

    def urlopen(req, timeout=None):
        seen["auth"], seen["body"] = req.headers.get("Authorization"), json.loads(req.data)
        return Resp(body, {"x-ratelimit-remaining-requests": "97"})
    monkeypatch.setattr(ai_client.urllib.request, "urlopen", urlopen)
    r = ai_client.chat("k", "m", [{"role": "user", "content": "hi"}], 50, json_schema={"type": "object"})
    assert (r.text, r.tokens, r.requests_left_today, r.finish) == ("ok", 15, 97, "stop")
    assert seen["auth"] == "Bearer k" and seen["body"]["response_format"]["json_schema"]["strict"] is True


@pytest.mark.parametrize("raised,busy", [
    (ai_client.urllib.error.HTTPError("u", 429, "Too Many", {"retry-after": "12"}, None), True),
    (TimeoutError(), True),
    (ai_client.urllib.error.URLError(TimeoutError()), True),
    (ai_client.urllib.error.URLError("no route"), False),
])
def test_a_rate_limit_or_timeout_is_busy_anything_else_an_error(monkeypatch, raised, busy):
    def urlopen(req, timeout=None):
        if isinstance(raised, ai_client.urllib.error.HTTPError):
            raised.fp = None
        raise raised
    monkeypatch.setattr(ai_client.urllib.request, "urlopen", urlopen)
    with pytest.raises(ai_client.AIBusy if busy else ai_client.AIError) as info:
        ai_client.chat("SECRETKEY", "m", [], 10)
    assert "SECRETKEY" not in str(info.value)
    if busy and isinstance(raised, ai_client.urllib.error.HTTPError):
        assert info.value.retry_after == 12
