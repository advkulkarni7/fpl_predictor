"""
FPL Analytics: the AI Analyst (rebuilt Dec 2026, branch ai-news).

It answers from the app's own figures (the plan's transfer call, the captain, the chip gains, and the
projections and start chances of the players asked about), FPL's news and the news facts the data job
collected in the last 7 days (data/news.json), naming a source and time for every fact. Nothing else is
sent: public FPL data, the app's figures and the collected news. The live per-question fetchers it used
before (NewsAPI, API-Football, Reddit, Understat, RSS, The Odds API) and the keyword "confidence" score are
gone.

Groq's free tier (ai_client) is small: answers are cached per question, team and data version, kept short,
and each session gets a number of questions that fits what's left of the day's allowance. A rate limit or
a timeout shows one plain line; nothing here raises to the page.

Keys (environment, Streamlit secrets or config.py): GROQ_API_KEY, or GEMINI_API_KEY with
ANALYST_PROVIDER = "gemini".
"""

import hashlib
import logging
import os
import re
import time
from datetime import datetime, timezone

import pandas as pd

import ai_client
import news
import planner
import transfer_maths as tm
import ui_html

try:
    import config as _cfg_mod
except ImportError:
    _cfg_mod = None

log = logging.getLogger(__name__)


def _is_set(val) -> bool:
    """A real value: not empty and not a template placeholder ('your_key_here', 'gsk_...')."""
    txt = str(val or "").strip()
    return bool(txt) and not (txt.lower().startswith("your_") or txt.endswith("...") or "_here" in txt.lower())


def _cfg_or_env(name: str, default: str = "") -> str:
    """A setting from the environment, Streamlit secrets (Streamlit Cloud) or config.py, in that order."""
    env_val = os.getenv(name)
    if _is_set(env_val):
        return str(env_val).strip()
    try:
        import streamlit as _st
        sec_val = _st.secrets.get(name)
        if _is_set(sec_val):
            return str(sec_val).strip()
    except (ImportError, OSError, AttributeError, KeyError):   # no secrets file: OSError
        pass
    if _cfg_mod is not None:
        try:
            cfg_val = getattr(_cfg_mod, name, None)
            if _is_set(cfg_val):
                return str(cfg_val).strip()
        except (AttributeError, TypeError) as exc:
            log.debug("config.py %s unreadable: %s", name, exc)
    return default


KEY_NAMES = ("GROQ_API_KEY", "GEMINI_API_KEY")


def _key(name: str) -> str:
    """An API key, read when it's used: a key added in the app's secrets works without a restart."""
    return _cfg_or_env(name, "")


def _provider() -> str:
    """The AI provider ('groq' or 'gemini'), read when it's used."""
    return (_cfg_or_env("ANALYST_PROVIDER", "groq") or "groq").lower().strip()


def _redact(text) -> str:
    """Text safe for logs: any API key in it replaced by ***."""
    out = re.sub(r"(apiKey|api_key|key)=[^&\s'\"]+", r"\1=***", str(text))
    for name in KEY_NAMES:
        val = _key(name)
        if val:
            out = out.replace(val, "***")
    return out


# ─────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────

GEMINI_MODEL = "gemini-3.8-flash"   # Google's current stable Flash, free tier (gemini-2.5-flash shut down 1 Dec 2026)
ANSWER_MAX_TOKENS = 1600            # the answer's cap, the model's reasoning included (~120 words + reasoning)
REASONING = "medium"                # gpt-oss reasons first; "low" misread a Free Hit week in the 5-question check
TEMPERATURE = 0.2                   # steady answers from the same figures
HISTORY_MESSAGES = 4                # the last 2 questions and answers go with a new question
CONTEXT_MAX_CHARS = 7000            # ~1,800 tokens of context at most
MAX_PLAYERS_IN_CONTEXT = 5
FACTS_PER_PLAYER = 3                # a player's latest 3 news facts
SQUAD_NEWS_MAX = 6                  # an injury question: up to 6 squad players with a flag or news
# A player with only News-view facts (news.unconfirmed_only): the analyst points there and never repeats them
UNCONFIRMED = "No confirmed news on {name}; there are unconfirmed reports in the News view."
STALE_NEWS_HOURS = 48               # news older than this is called out as older
DEADLINE_URGENT_HOURS = 3           # hours before deadline = urgent mode
DEADLINE_CAUTION_HOURS = 24         # hours before deadline = caution mode
CACHE_TTL_SECONDS = 6 * 3600        # an answer is kept for 6 h (the data version is in its key)
CACHE_MAX = 200                     # answers kept, oldest dropped
# Each session's questions: a fair share of the day's allowance on the analyst's model (ai_client: 200,000
# tokens and 100 requests a day). TOKENS_PER_QUESTION: 5 real questions for team 5558831 (20 Dec 2026,
# medium reasoning) took 1,201-1,779 tokens each; with up to 2 earlier questions and answers sent along,
# 2,500 covers the largest. So the day holds 200,000 / 2,500 = 80 answers (and 100 requests).
TOKENS_PER_QUESTION = 2500
SESSION_QUESTIONS = 10              # at most 10 a session, fewer when the day's allowance runs low
DAY_SECONDS = 24 * 3600

BUSY = "The AI is busy right now \u2013 try again in a minute"


def busy_text(retry_after: float | None) -> str:
    """The busy line with Groq's wait when it gives one ('try again in 20 seconds'), else BUSY (audit A7-08: the
    free tier's 8,000 tokens a minute is about 5 questions a minute for the whole app)."""
    if retry_after is None or retry_after <= 0 or retry_after > 120:
        return BUSY
    secs = max(5, int(-(-float(retry_after) // 5) * 5))         # rounded up to 5 s
    return f"The AI is busy right now \u2013 try again in {secs} seconds"
FAILED = "The AI couldn't answer just now \u2013 try again in a minute"
DAY_USED = "The AI has used today's free allowance \u2013 try again tomorrow"

SYSTEM_PROMPT = """You are the FPL analyst inside this app. Answer only from the context: the app's own figures, FPL's news and the news facts collected in the last 7 days.
Rules:
- Under 120 words, plain words, FPL short names.
- Match odds in the context are the bookmakers' chances for the next GW; cite them like news, e.g. (bookmakers via football-data, 3h ago).
- Every news fact you use names its source and time in brackets as the context gives them, e.g. (BBC, 2h ago) or (FPL, 3h ago). The app's figures are (app).
- If the context has no recent news on a player you discuss, say "No news on <name> in the last 7 days."
- If the context says "No confirmed news on <name>; there are unconfirmed reports in the News view.", start what you say about him with that sentence word for word, then answer from the app's figures and FPL's news for him as if there were no reports; never say what the reports might say or that they make him uncertain.
- In a Free Hit week, call a player part of the Free Hit squad only if the FREE HIT SQUAD list names him; your other players sit that week out and come back after it.
- Never say a chip has expired, or has been used, before that happens: a chip the plan doesn't play is still yours until the GW its line says it expires after.
- A chip can't be kept past the GW it expires after (the calls say when). Never advise keeping or saving a chip for later than that; say what the app's plan does with each chip (its week, or that it lets it expire, with the plan's reason).
- When a week's moves are more than its free transfers, say the hit with them, as the calls give it.
- Quote every figure with the span the context gives it: "this week (GW18 only)" or "over 6 GWs (GW17–22)". Never give a one-week figure as a figure over several GWs, or the other way round.
- A Bench Boost's bench is the one the calls' Chips line gives for that week (the plan's squad then), never today's bench.
- Mention a blank or double gameweek only if BLANK AND DOUBLE GWS lists it. Give a chip's week only the reasons the context gives; never guess one.
- Each odds figure is one named club's chance (its line says which club and whether it plays at home or away); quote it for that club only.
- Call something "the app's call" only if THE APP'S CALLS lists it; anything else is your own view, and say so.
- The app's calls (transfer, captain, chips) are for the next deadline and come first, each with its figure as the calls give it (the captain's gain over the next best, a chip's gain over the plan first). If you would do something else, show both: the app's call with its reason, then yours and why. Never silently contradict the app's figures; your bottom line follows the app's call unless you have shown both.
- Never invent a figure, a fact, a player, a club or a date that isn't in the context: name a player as the context does, adding nothing it doesn't give.
- End with one bold bottom line."""

# FPL's rules this season, for the prompt (so the answer doesn't contradict the app's chip plan)
RULES_2026_27 = (
    "FPL 2026/27 rules: two sets of chips, one per half of the season (GW1-19 and GW20-38); the "
    "first set expires at the GW19 deadline and can't be carried over. One chip per GW. Free "
    "transfers bank up to 5; a Wildcard or Free Hit week keeps them but doesn't add one. Each extra "
    "transfer costs -4. Selling price = purchase price + half of any rise (rounded down)."
)


# ─────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────

def _chance(chance_map: dict, player_id) -> int:
    """FPL's chance of playing (100 when FPL gives none); 0% stays 0."""
    v = (chance_map or {}).get(int(player_id))
    return 100 if v is None else int(v)


def _xpts(row) -> float:
    """Next-GW expected points (the app's number), else the old model's prediction."""
    for col in ("expected_pts", "predicted_pts"):
        v = row.get(col) if hasattr(row, "get") else None
        if v is not None and not pd.isna(v):
            return float(v)
    return 0.0


def _pct(v) -> str:
    """A 0-1 chance as '85%'; '—' when missing."""
    x = pd.to_numeric(v, errors="coerce")
    return "\u2014" if pd.isna(x) else f"{round(float(x) * 100):.0f}%"


def get_deadline_status(bootstrap: dict, current_gw: int) -> dict:
    """How close the next deadline is: hours_remaining, urgency and advice_mode."""
    events = (bootstrap or {}).get("events", []) or []
    nxt = next((e for e in events if e.get("id") == current_gw + 1), None)
    unknown = {"hours_remaining": None, "urgency": "UNKNOWN", "advice_mode": "standard", "deadline_str": "Unknown"}
    if not nxt or not nxt.get("deadline_time"):
        return unknown
    try:
        deadline = datetime.fromisoformat(str(nxt["deadline_time"]).replace("Z", "+00:00"))
    except ValueError as exc:
        log.warning("Deadline unreadable: %s", exc)
        return unknown
    hours = (deadline - datetime.now(timezone.utc)).total_seconds() / 3600
    if hours < 0:
        urgency, mode = "PASSED", "post_deadline"
    elif hours <= DEADLINE_URGENT_HOURS:
        urgency, mode = "URGENT", "urgent"
    elif hours <= DEADLINE_CAUTION_HOURS:
        urgency, mode = "CAUTION", "caution"
    else:
        urgency, mode = "COMFORTABLE", "standard"
    return {"hours_remaining": round(hours, 1), "urgency": urgency, "advice_mode": mode,
            "deadline_str": str(nxt["deadline_time"])[:16]}


def deadline_context_text(deadline_status: dict) -> str:
    """The deadline in one line for the prompt."""
    urgency = deadline_status.get("urgency", "UNKNOWN")
    hours = deadline_status.get("hours_remaining")
    if urgency == "PASSED":
        return "Deadline passed: transfers are locked; captain and line-up advice only."
    if urgency in ("URGENT", "CAUTION") and hours is not None:
        return f"Deadline in {hours:.1f} hours: late team news matters."
    return f"Deadline {deadline_status.get('deadline_str', '?')} UTC" + (f" ({hours:.0f} hours away)." if hours else ".")


# ─────────────────────────────────────────
# PROACTIVE ALERTS (shown before any question)
# ─────────────────────────────────────────

def generate_proactive_alerts(my_team: pd.DataFrame, xi_result: dict, news_map: dict, chance_map: dict,
                              chip_info: dict, deadline_status: dict, current_gw: int) -> list[dict]:
    """Alerts for the squad before a question: FPL flags, a captain without a game, the deadline, a double
    gameweek with a chip left. Each: level (critical / warning / info), title, message."""
    alerts = []
    for _, row in my_team.iterrows():
        chance = _chance(chance_map, row["player_id"])
        txt = news_map.get(int(row["player_id"]), "") or ""
        if chance < 75:
            alerts.append({"level": "critical", "title": f"{row['player_name']} at risk",
                           "message": f"{chance}% chance of playing. {txt[:100] or 'Check FPL.'}"})
        elif chance < 100:
            alerts.append({"level": "warning", "title": f"{row['player_name']}: keep an eye on him",
                           "message": f"{chance}% chance of playing. {txt[:80]}".strip()})
    cap = (xi_result or {}).get("captain")
    if cap is not None and bool(cap.get("is_blank_next_gw", False) or False):
        alerts.append({"level": "critical", "title": f"Captain {cap.get('player_name', '')} has no game",
                       "message": "Change the captain before the deadline."})
    urgency, hours = deadline_status.get("urgency"), deadline_status.get("hours_remaining")
    if urgency == "URGENT" and hours is not None:
        alerts.append({"level": "critical", "title": f"Deadline in {hours:.1f} hours",
                       "message": "Confirm transfers and captain before the deadline."})
    elif urgency == "CAUTION" and hours is not None:
        alerts.append({"level": "warning", "title": f"Deadline in {hours:.0f} hours",
                       "message": "Watch for late injury news before confirming your team."})
    dgw = (chip_info or {}).get("dgw_gws") or []
    chips = (chip_info or {}).get("available_chips") or []
    if dgw and dgw[0].get("gw") in (current_gw + 1, current_gw + 2):
        for chip in ("Bench Boost", "Free Hit"):
            if chip in chips:
                alerts.append({"level": "info", "title": f"Double GW{dgw[0]['gw']}: {chip} left",
                               "message": f"{dgw[0].get('dgw_teams', 0)} teams play twice."})
    return alerts


# ─────────────────────────────────────────
# CONTEXT (the app's figures and the news, each fact with its source and time)
# ─────────────────────────────────────────

def build_squad_context(my_team: pd.DataFrame, xi_result: dict, bank_balance: float, free_transfers: int,
                        available_chips: list, current_gw: int, playing: str = "") -> str:
    """The squad as the app picks it: bank, free transfers, chips, the XI with projections and start chances,
    the captain and vice, the bench. playing: the squad that plays next GW instead ('Free Hit squad'), whose
    captain the calls give: then no captain from this squad."""
    lines = [f"=== MY SQUAD, GW{current_gw + 1} (app) ===",
             f"Bank: £{bank_balance:.1f}M | Free transfers: {int(free_transfers)} | "
             f"Chips: {', '.join(available_chips) if available_chips else 'None'}"]
    if xi_result:
        cap = xi_result.get("captain")
        vc = xi_result.get("vice_captain")
        cap = cap if cap is not None else {}
        vc = vc if vc is not None else {}
        # the captain's gain over the next best is in the calls (Home's line); no captain score, which isn't points
        nxt = current_gw + 1
        armband = (f"Captain and vice: the {playing}'s (in the calls), as it plays GW{nxt}" if playing else
                   f"Captain: {cap.get('player_name', '?')} ({_xpts(cap):.2f} xPts in GW{nxt}) | "
                   f"Vice: {vc.get('player_name', '?')} ({_xpts(vc):.2f} xPts in GW{nxt})")
        lines.append(f"Today's XI {xi_result.get('formation', '?')}, this week (GW{nxt} only): "
                     f"{xi_result.get('total_xpts', 0)} xPts (top scorer doubled) | " + armband)
        xi = xi_result.get("starting_xi", pd.DataFrame())
        if xi is not None and not xi.empty:
            lines.append(f"Today's starting XI, xPts this week (GW{nxt} only):")
            for _, row in xi.assign(_x=xi.apply(_xpts, axis=1)).sort_values("_x", ascending=False).iterrows():
                tags = (" [no game]" if row.get("is_blank_next_gw") else "") + (" [double]" if row.get("double_gws", 0) > 0 else "")
                lines.append(f"  {row['player_name']} {row['position']} £{row['price']:.1f} xPts {_xpts(row):.2f} "
                             f"starts {_pct(row.get(f'start_gw{current_gw + 1}'))}{tags}")
        bench = xi_result.get("bench", pd.DataFrame())
        if bench is not None and not bench.empty:
            lines.append(f"Today's bench (GW{nxt}; a Bench Boost week's bench is in the calls): "
                         + " | ".join(f"{r['player_name']} ({r['position']}, {_xpts(r):.1f} xPts)"
                                                for _, r in bench.iterrows()))
    return "\n".join(lines)


FREE_HIT_CALL = "FREE HIT WEEK"     # the transfer call when the plan plays the Free Hit next GW (planner)


def build_calls_context(calls: dict | None, chip_plan: str, next_gw: int) -> str:
    """The app's three calls for the next deadline, as Home shows them: the plan's transfer call with its move
    and reason (and the card's note on the backup model), the captain and vice, the chips with their gains."""
    c = calls or {}
    lines = [f"=== THE APP'S CALLS FOR GW{next_gw}, THE NEXT DEADLINE (app) ==="]
    if c.get("transfer"):
        lines.append(f"Transfer: {c['transfer']}" + (f" | {c['move']}" if c.get("move") else "")
                     + (f" | why: {c['why']}" if c.get("why") else "") + (f" | {c['note']}" if c.get("note") else ""))
    if c.get("transfer") == FREE_HIT_CALL:
        lines.append(f"In GW{next_gw} the app plays the Free Hit: no transfer is made that week, the free transfers "
                     f"carry over to GW{next_gw + 1}, and the squad comes back after GW{next_gw}.")
    if c.get("captain"):
        # in a Free Hit or Wildcard week, that squad's captain (it, not today's squad, plays the week)
        who = f"Captain ({c['captain_squad']}, the squad that plays GW{next_gw})" if c.get("captain_squad") else "Captain"
        lines.append(f"{who}: {c['captain']}" + (f" | vice: {c['vice']}" if c.get("vice") else ""))
    lines.append(f"Chips: {chip_plan}" if chip_plan else "Chips: no chip plan")
    return "\n".join(lines)


def build_free_hit_context(free_hit: dict | None) -> str:
    """In a Free Hit week, the Free Hit squad as Use Chips lists it (chip_planner.free_hit_rows and
    free_hit_summary, the same figures): the only players the answer may call part of it."""
    fh = free_hit or {}
    rows, summ = fh.get("rows") or [], fh.get("summary") or {}
    if not rows:
        return ""
    gw = fh.get("gw", "?")

    def one(r):
        # club, price and points inside the player's brackets: a bare club code after a name read as a player
        # ("GK Trafford (keep) LEE" became a defender "Lee", batch 2)
        tags = [t for t in ({"C": "captain", "V": "vice"}.get(r.get("role"), ""),
                            "also in your squad" if r.get("keep") else "") if t]
        slot = "" if r.get("slot") == "XI" else f"{r['slot']}: "
        return (f"{slot}{r['pos']} {r['name']} ({r['club']}, £{float(r['price']):.1f}M, {float(r['pts']):.1f} pts"
                + "".join(f", {t}" for t in tags) + ")")
    lines = [f"=== FREE HIT SQUAD, GW{gw} (app, the Chips page's list: the only players in the Free Hit squad) ==="]
    if summ:
        lines.append(f"This week (GW{gw} only): Free Hit XI {float(summ['total']):.1f} pts vs "
                     f"{float(summ['own_total']):.1f} for your XI "
                     f"({ui_html.signed(summ['gain'])})")
    lines.append("Starting XI: " + "; ".join(one(r) for r in rows if r.get("slot") == "XI"))
    lines.append("Bench, in autosub order: " + "; ".join(one(r) for r in rows if r.get("slot") != "XI"))
    return "\n".join(lines)


def build_transfer_context(cards: list | None, weeks: int = tm.HORIZON_GWS) -> str:
    """The plans on the Transfers page (transfer_view.plan_cards: the same cards, the same figures and words):
    each plan's total over the plan's weeks with hits taken off, Chosen or its gap to the chosen plan, and what
    it does next GW."""
    if not cards:
        return ""
    lines = [f"=== TRANSFERS PAGE (app): the plans over the next {weeks} GWs, hits taken off ==="]
    for c in cards:
        lines.append(f"{c.title}: {c.total:.1f} pts over {weeks} GWs "
                     f"({'Chosen' if c.chosen else ui_html.plan_gap_text(c.gap)})"
                     f" | next GW: {c.first_line}" + (f" | why not chosen: {c.note}" if c.note else ""))
    return "\n".join(lines)


def _fpl_news_line(e: dict | None, now: datetime) -> tuple[str, dict | None]:
    """FPL's flag for a player as a context line, and its source (FPL, how long ago) when FPL has news."""
    if not e:
        return "FPL: no data", None
    text = " ".join(str(e.get("news") or "").split())
    chance = e.get("chance_of_playing_next_round")
    ago = news.ago_text(e.get("news_added"), now)
    if not text:
        return "FPL: no flag (available)", None
    flag = f" ({round(float(chance)):.0f}% chance of playing)" if news.fpl_flags(chance) else ""
    return f"FPL news: {text}{flag} (FPL, {ago})", {"name": "FPL", "when": ago}


def build_player_context(row: pd.Series, element: dict | None, news_data: dict, current_gw: int,
                         now: datetime, in_squad: bool = False, odds: str = "",
                         odds_src: dict | None = None, weeks: int = tm.HORIZON_GWS) -> tuple[str, list[dict]]:
    """One player for the prompt: in the squad or not, club, position, price, ownership; the app's projections
    and start chances; FPL's flag; his latest news facts, each with its source and time (or that there are
    none); his next fixtures, and his club's chance to win next GW (odds: club_odds_text, its source odds_src).
    Returns the text and the sources it used."""
    name = row.get("player_name", "?")
    nxt = current_gw + 1
    lines = [f"=== PLAYER: {name} ({'in your squad' if in_squad else 'not in your squad'}, "
             f"{row.get('team_name', '?')}, {row.get('position', '?')}, "
             f"£{float(row.get('price', 0) or 0):.1f}M, owned {row.get('selected_pct', '?')}%) ==="]
    pts = pd.to_numeric(row.get("pts_horizon"), errors="coerce")          # transfer_maths.add_value_columns
    # each figure as a page shows it: a squad player's details give his start chance next GW; Players' "Starts"
    # is the average over the plan's weeks (transfer_maths.add_value_columns), for every player
    lines.append(f"App projections: GW{nxt} {_xpts(row):.1f} pts"
                 + (f", next {weeks} GWs {float(pts):.1f} pts" if not pd.isna(pts) else "")
                 + (f" | chance of starting GW{nxt}: {_pct(row.get(f'start_gw{nxt}'))} (his details)" if in_squad else "")
                 + f" | starts over the next {weeks} GWs: {_pct(row.get('start_horizon'))} (Players)")
    fpl_line, fpl_src = _fpl_news_line(element, now)
    lines.append(fpl_line)
    sources = [fpl_src] if fpl_src else []
    facts = news.player_news(news_data, int(row["player_id"]), now,
                             (element or {}).get("chance_of_playing_next_round"), FACTS_PER_PLAYER)
    if facts:
        for f in facts:
            lines.append(f"News: {f['fact']} ({f['source']}, {f['ago']})" + (f" [{f['flag']}]" if f["flag"] else ""))
            sources.append({"name": f["source"], "when": f["ago"]})
    elif news.unconfirmed_only(news_data, int(row["player_id"]), now):
        lines.append(UNCONFIRMED.format(name=name))      # never what they say: they're unconfirmed
    else:
        lines.append(f"No news on {name} in the last {news.KEEP_DAYS} days.")
    fx = [f"GW{g}: {row.get(f'gw{g}_opponent', '?')} ({'H' if row.get(f'gw{g}_home', 0) else 'A'})"
          for g in range(nxt, nxt + 3) if f"gw{g}_opponent" in row.index]
    if fx:
        lines.append("Next fixtures: " + " | ".join(fx))
    if odds:
        lines.append(f"Bookmakers, GW{nxt}: {odds}")
        sources += [odds_src] if odds_src else []
    return "\n".join(lines), sources


def build_odds_context(odds_data: dict | None, team_ids: set, team_names: dict,
                       now: datetime) -> tuple[str, dict | None]:
    """The bookmakers' match-result chances for the next GW's fixtures of the given clubs (data/odds.json,
    from the data job), and its source with how long ago; ('', None) when there are none."""
    fixtures = [f for f in (odds_data or {}).get("fixtures", []) or []
                if f.get("team_h") in team_ids or f.get("team_a") in team_ids]
    if not fixtures:
        return "", None
    ago = news.ago_text((odds_data or {}).get("fetched_at"), now)
    src = " + ".join(sorted({f.get("source", "") for f in fixtures}))
    lines = [f"=== MATCH ODDS, GW{odds_data.get('next_gw', '?')} (bookmakers via {src}, {ago}) ==="]
    lines += [odds_line(f, team_names) for f in fixtures]
    return "\n".join(lines), {"name": f"Bookmaker odds ({src})", "when": ago, "cite": "bookmaker"}


def odds_line(f: dict, team_names: dict) -> str:
    """'Aston Villa (home) to win: 42% · draw: 28% · Leeds (away) to win: 30%': each chance next to its club and
    venue, so none can be paired with the other club (audit A7-03: 'Villa 30%' was Leeds')."""
    name = lambda t: team_names.get(t, t)   # noqa: E731
    return (f"{name(f['team_h'])} (home) to win: {round(f['p_home'] * 100)}% \u00b7 draw: {round(f['p_draw'] * 100)}% "
            f"\u00b7 {name(f['team_a'])} (away) to win: {round(f['p_away'] * 100)}%")


def club_odds_text(odds_data: dict | None, team_id, team_names: dict) -> str:
    """A player's line: 'his team's chance to win: 30% (Leeds, away at Aston Villa; draw 28%)' from the next GW's odds
    (the MATCH ODDS figures), '' when his club has none."""
    for f in (odds_data or {}).get("fixtures", []) or []:
        for side, other, p, venue in (("team_h", "team_a", "p_home", "home to"), ("team_a", "team_h", "p_away", "away at")):
            if f.get(side) == team_id:
                return (f"his team's chance to win: {round(f[p] * 100)}% ({team_names.get(team_id, team_id)}, {venue} "
                        f"{team_names.get(f[other], f[other])}; draw {round(f['p_draw'] * 100)}%)")
    return ""


def build_comparison_context(rows: list[pd.Series], weeks: int = tm.HORIZON_GWS) -> str:
    """Two players side by side with the Scout compare's rows and facts (transfer_maths.compare_players)."""
    if len(rows) < 2:
        return ""
    a, b = rows[0], rows[1]
    cmp_rows, facts = tm.compare_players(a, b, weeks)
    lines = [f"=== COMPARISON (app): {a['player_name']} vs {b['player_name']} ==="]
    lines += [f"{r['label']}: {r['a']} vs {r['b']}" for r in cmp_rows]
    lines += facts
    return "\n".join(lines)


def detect_question_intent(question: str) -> dict:
    """What the question is about, by its words."""
    q = question.lower()
    has = lambda words: any(re.search(rf"\b{re.escape(w)}\b", q) for w in words)   # noqa: E731
    return {
        "about_captain": has(["captain", "armband", "cap", "vc", "vice"]),
        "about_transfer": has(["transfer", "buy", "sell", "bring in", "move", "swap", "replace", "upgrade",
                               "downgrade", "roll", "hit", "-4", "\u22124"]),
        "about_injury": has(["injury", "injured", "injuries", "fit", "fitness", "doubt", "miss", "available",
                             "concern", "knock", "news", "status", "out", "back"]),
        "about_chip": has(["chip", "chips", "wildcard", "free hit", "bench boost", "triple captain", "tc",
                           "bb", "fh", "wc", "boost"]),
    }


def players_asked_about(question: str, index: news.NameIndex) -> list[int]:
    """Players the question names (web name, surname or full name), in the order named; a name several
    players share brings each of them."""
    q = news.norm(question)
    found = []
    for p in index.players:
        hits = [k for k in p.keys if news.has_phrase(q, k)]
        if hits:
            found.append((q.find(max(hits, key=len)), p.id))
    return [pid for _, pid in sorted(found)]


def build_chips_context(plan: dict | None, weeks: int, clubs: dict | None = None) -> str:
    """The calls' chips line from the chip plan as the plan plays it (planner.chip_plan_after: the figures Chips and
    Home show), each figure with what it covers: '+13.8 pts this week (GW19 only)' or '+1.6 over 6 GWs' (labelled
    with its GWs by label_spans); the Bench Boost week's bench, each with his club (clubs: {name: club}, so none is
    guessed), and the Triple Captain week's captain from the squad the plan has that week (the restated values'
    detail); chips let expire or held with the plan's reason. weeks: the plan's GWs. '' without a plan; Home's line when
    the backup model holds the chip calls back."""
    if not plan or not plan.get("plan"):
        return ""
    if plan.get("backup"):
        return f"no chip call. {ui_html.BACKUP_CHIPS_TEXT}"
    named = lambda detail: ", ".join(f"{n} ({clubs[n]})" if (clubs or {}).get(n) else n   # noqa: E731
                                     for n in str(detail).split(", ")) if detail else "unknown"
    whose = "the plan's squad that week" if plan.get("basis") == "plan" else "today's squad"
    one = lambda r: f"{ui_html.signed(r.get('gain', 0.0))} pts this week (GW{r['gw']} only)"   # noqa: E731
    parts = []
    for r in plan["plan"]:
        c, over = r["chip"], planner.plan_gain_text(r["plan_gain"]) if r.get("plan_gain") else ""
        if r.get("gw") and c == "Wildcard":
            parts.append(f"Wildcard GW{r['gw']}: " + (f"{over} against not playing it" if over else
                         f"{ui_html.signed(r.get('gain', 0.0))} pts over {weeks} GWs against the plan without it"))
        elif r.get("gw") and c == "Bench Boost":
            parts.append(f"Bench Boost GW{r['gw']}: {one(r)}; the bench in the Bench Boost week (GW{r['gw']}, from "
                         f"{whose}): {named(r.get('detail'))}")
        elif r.get("gw") and c == "Triple Captain":
            parts.append(f"Triple Captain GW{r['gw']}: {one(r)}; the captain that week: {r.get('detail') or 'unknown'}")
        elif r.get("gw"):
            parts.append(f"{c} GW{r['gw']}: {one(r)} ({r.get('detail') or 'its XI against your best XI'})"
                         + (f"; {over} against the best plan without it" if over else ""))
        elif r.get("hold_value"):
            parts.append(f"{c}: hold (no week beats what it typically gains later in the half)")
        elif r.get("let_expire") or r.get("no_gain") or plan.get("must_use"):
            # not played but not gone: the words Chips gives (planner.not_played_text), never "let it expire"
            # alone, which the AI told 6624040 as "the Free Hit has already expired" (batch 3)
            parts.append(f"{c}: {planner.not_played_text(r, plan['plan'], r.get('expires_gw') or plan.get('expires_gw'))}")
        else:
            parts.append(f"{c}: hold for a better week")
    exp = plan.get("expires_gw")
    return (f"(they expire after GW{exp} and can't be carried over) " if exp else "") + " \u00b7 ".join(parts)


def build_week_context(rows: list[dict] | None) -> str:
    """The plan week by week as the Transfers page's table has it (planner.week_rows): each GW's chip, moves, free
    transfers before them, hit, points and captain (audit A7-06: the AI guessed the free transfers)."""
    if not rows:
        return ""
    lines = ["=== THE PLAN WEEK BY WEEK (app, the Transfers page's table) ==="]
    for r in rows:
        moves = r["Moves"]
        if r["Chip"] == "Wildcard":
            moves = f"{moves.count(chr(0x2192))} changes"
        lines.append(f"GW{r['GW']}{' ' + r['Chip'] if r['Chip'] else ''}: {moves} | free transfers before the moves: "
                     f"{r['Free transfers']} | hit: {r['Hit'] or 'none'} | {r['Points']:.1f} pts this week "
                     f"(GW{r['GW']} only) | captain: {r['Captain'] or '-'}")
    return "\n".join(lines)


def build_blank_double_context(squads: list[tuple[int, pd.DataFrame]] | None) -> str:
    """Blank and double GWs for the squad that plays each GW (the plan's squad, the Free Hit list in its week): its
    players with no game ('BLANK') or two ('&') in the fixture columns the pages use (gw{N}_opponent), over the GWs
    those columns cover; 'none' when there are none (audit A7-02: the AI invented a blank)."""
    covered, lines = [], []
    for gw, sq in squads or []:
        col = f"gw{gw}_opponent"
        if sq is None or sq.empty or col not in sq.columns:
            continue
        covered.append(int(gw))
        opp = sq[col].fillna("").astype(str)
        blank = sq.loc[opp.str.upper() == "BLANK", "player_name"].astype(str).tolist()
        double = sq.loc[opp.str.contains("&"), "player_name"].astype(str).tolist()
        if blank or double:
            lines.append(f"GW{gw}: " + "; ".join(p for p in (f"no game: {', '.join(blank)}" if blank else "",
                                                             f"two games: {', '.join(double)}" if double else "") if p))
    if not covered:
        return ""
    span = f"GW{min(covered)}\u2013{max(covered)}"
    head = f"=== BLANK AND DOUBLE GWS (app), the squad that plays each GW, {span} ==="
    return "\n".join([head] + (lines or [f"None in {span}: every player of the squad that plays has one game a GW."]))


def label_spans(text: str, next_gw: int, weeks: int = tm.HORIZON_GWS) -> str:
    """Every 'over 6 GWs' / 'next 6 GWs' says which GWs: 'over 6 GWs (GW17–22)' (audit A7-02: a one-week figure
    was quoted as a 6-GW one). The plan's and Players' 6 GWs both start next GW."""
    span = f"GW{int(next_gw)}\u2013{int(next_gw) + weeks - 1}"
    return re.sub(rf"\b(over|next) {weeks} GWs\b(?! \(GW)", rf"\1 {weeks} GWs ({span})", text)


def assemble_context(question: str, my_team: pd.DataFrame, enriched_df: pd.DataFrame, xi_result: dict,
                     bank_balance: float, free_transfers: int, available_chips: list, current_gw: int,
                     chance_map: dict, deadline_status: dict, bootstrap: dict | None = None,
                     plan_cards: list | None = None, chip_plan: str = "", calls: dict | None = None,
                     news_data: dict | None = None, data_time: str = "", odds_data: dict | None = None,
                     now: datetime | None = None, free_hit: dict | None = None, plan_weeks: list | None = None,
                     playing: list | None = None) -> tuple[str, list[dict]]:
    """(the prompt's context, the sources it holds with their times). The app's figures first (the calls, the Free
    Hit list in whichever week the plan plays it, the squad, the rules, the plan week by week (plan_weeks:
    planner.week_rows) and the blank and double GWs of the squad that plays each GW (playing: [(GW, squad)])), then
    the players the question is about, each with FPL's news, the collected facts and his club's odds. Every
    'over 6 GWs' says its GWs (label_spans)."""
    now = now or datetime.now(timezone.utc)
    weeks = len(plan_weeks or []) or tm.HORIZON_GWS     # the weeks the pages' figures cover (5 on the backup model)
    news_data = news_data or news.empty()
    elements = {int(e["id"]): e for e in (bootstrap or {}).get("elements", []) or []}
    intent = detect_question_intent(question)
    app = [{"name": "The app's figures", "when": data_time or "the latest data"}]
    # (text, the sources it holds): a part cut for length takes its sources with it
    parts = [(f"[{deadline_context_text(deadline_status)} Data: {data_time or 'unknown'}]\n"
              + build_calls_context(calls, chip_plan, current_gw + 1), app),
             (build_squad_context(my_team, xi_result, bank_balance, free_transfers, available_chips, current_gw,
                                  (calls or {}).get("captain_squad", "")), []),
             ("=== RULES ===\n" + RULES_2026_27, []),
             (build_week_context(plan_weeks), []),
             (build_blank_double_context(playing), [])]
    if free_hit:                    # the planned Free Hit's squad (any week): the Chips page's list, before anything cut
        parts.insert(1, (build_free_hit_context(free_hit), []))
    if intent["about_transfer"] or intent["about_captain"]:
        parts.append((build_transfer_context(plan_cards, weeks), []))

    rows = enriched_df.drop_duplicates("player_id").set_index(enriched_df.drop_duplicates("player_id")["player_id"].astype(int))
    wanted: list[int] = []
    named = players_asked_about(question, news.name_index(bootstrap or {}))
    wanted += named
    if intent["about_captain"] and xi_result:
        for k in ("captain", "vice_captain"):
            r = xi_result.get(k)
            if r is not None:
                wanted.append(int(r["player_id"]))
    if intent["about_transfer"]:
        wanted += [int(x) for x in (calls or {}).get("move_ids", [])]
    if intent["about_injury"]:
        flagged = [int(r["player_id"]) for _, r in my_team.iterrows()
                   if _chance(chance_map, r["player_id"]) < 100
                   or news.player_news(news_data, int(r["player_id"]), now)
                   or news.unconfirmed_only(news_data, int(r["player_id"]), now)]
        wanted += flagged[:SQUAD_NEWS_MAX]
    wanted = [p for p in dict.fromkeys(wanted) if p in rows.index][:MAX_PLAYERS_IN_CONTEXT]
    squad = set(my_team["player_id"].astype(int))
    if intent["about_injury"] and not any(p in squad for p in wanted):
        parts.append((f"No squad player has an FPL flag or news in the last {news.KEEP_DAYS} days.", []))
    clubs = {int(e.get("team") or 0) for p, e in elements.items() if p in wanted}
    team_names = {int(t["id"]): t.get("name", "") for t in (bootstrap or {}).get("teams", [])}
    odds_text, odds_src = build_odds_context(odds_data, clubs, team_names, now)
    for pid in wanted:        # each with his club's chance to win, from the same odds (audit A7-03)
        club = int((elements.get(pid) or {}).get("team") or 0)
        parts.append(build_player_context(rows.loc[pid], elements.get(pid), news_data, current_gw, now, pid in squad,
                                          club_odds_text(odds_data, club, team_names), odds_src, weeks))
    named_rows = [rows.loc[p] for p in named if p in rows.index]
    if len(named_rows) >= 2:
        parts.append((build_comparison_context(named_rows[:2], weeks), []))
    if odds_text:
        parts.append((odds_text, [odds_src]))

    context, sources = "", []
    for part, used in parts:                 # the app's figures first; later parts are cut if too long
        if not part:
            continue
        part = label_spans(part, current_gw + 1, weeks)
        if len(context) + len(part) + 2 > CONTEXT_MAX_CHARS:
            break
        context = f"{context}\n\n{part}" if context else part
        sources += used
    seen, unique = set(), []
    for s in sources:
        key = (s["name"], s["when"])
        if key not in seen:
            seen.add(key)
            unique.append(s)
    return context, unique


def sources_used(answer: str, sources: list[dict]) -> list[dict]:
    """The sources the answer cites (by name, or a source's "cite" word) and the app's figures always (alone
    when it cites none: a source the answer didn't use is never listed). Each as {name, when}."""
    text = (answer or "").lower()
    return [{"name": s["name"], "when": s["when"]} for s in sources
            if s["name"] == "The app's figures" or s.get("cite", s["name"]).lower() in text]


# ─────────────────────────────────────────
# THE AI CALL
# ─────────────────────────────────────────

def _messages(question: str, context: str, chat_history: list[dict] | None) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for m in (chat_history or [])[-HISTORY_MESSAGES:]:
        msgs.append({"role": m["role"], "content": str(m["content"])[:1500]})
    msgs.append({"role": "user", "content": f"CONTEXT:\n{context}\n\n---\n\nQUESTION: {question}"})
    return msgs


def call_groq(question: str, context: str, chat_history: list[dict] | None = None) -> ai_client.Reply:
    """Groq's answer (ai_client: raises AIBusy on a rate limit or timeout, AIError otherwise)."""
    return ai_client.chat(_key("GROQ_API_KEY"), ai_client.ANALYST_MODEL, _messages(question, context, chat_history),
                          ANSWER_MAX_TOKENS, reasoning_effort=REASONING, temperature=TEMPERATURE)


def call_gemini(question: str, context: str, chat_history: list[dict] | None = None) -> ai_client.Reply:
    """Gemini's answer, in ai_client's Reply (a 429 or timeout raises AIBusy)."""
    try:
        from google import genai
    except ImportError as exc:
        raise ai_client.AIError("google-genai not installed") from exc
    msgs = _messages(question, context, chat_history)
    prompt = "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in msgs)
    try:
        resp = genai.Client(api_key=_key("GEMINI_API_KEY")).models.generate_content(
            model=_cfg_or_env("GEMINI_MODEL", GEMINI_MODEL), contents=prompt)
    except Exception as exc:     # the SDK's own error types; a 429 is busy, anything else an error
        if getattr(exc, "code", None) == 429 or "timeout" in type(exc).__name__.lower():
            raise ai_client.AIBusy(type(exc).__name__) from None
        raise ai_client.AIError(_redact(exc)) from None
    usage = getattr(resp, "usage_metadata", None)
    return ai_client.Reply(str(getattr(resp, "text", "") or "").strip(),
                           int(getattr(usage, "prompt_token_count", 0) or 0),
                           int(getattr(usage, "candidates_token_count", 0) or 0), "stop", None)


# ─────────────────────────────────────────
# CACHE AND THE DAY'S ALLOWANCE (shared by every session on this server)
# ─────────────────────────────────────────

_response_cache: dict[str, tuple[dict, float]] = {}   # key -> (result, time)
_usage: list[tuple[float, int]] = []                 # (time, tokens) of each answer, last 24 h
_requests_left: list = [None]                        # Groq's requests left today, after the last answer


def cache_key(question: str, team_id: int, data_version: str, squad_ids, free_transfers: int, bank: float) -> str:
    """One answer per question, team and data version (and the team's squad, free transfers and bank)."""
    raw = (f"{' '.join(question.lower().split())}|{int(team_id)}|{data_version}|"
           f"{'_'.join(str(i) for i in sorted(squad_ids))}|ft{int(free_transfers)}|bank{float(bank):.1f}")
    return hashlib.sha1(raw.encode()).hexdigest()


def _get_cached(key: str, now: float) -> dict | None:
    hit = _response_cache.get(key)
    if hit and now - hit[1] < CACHE_TTL_SECONDS:
        return hit[0]
    _response_cache.pop(key, None)
    return None


def _set_cached(key: str, result: dict, now: float) -> None:
    _response_cache[key] = (result, now)
    while len(_response_cache) > CACHE_MAX:
        _response_cache.pop(next(iter(_response_cache)))


def questions_left(asked: int, tokens_24h: int, requests_left: int | None) -> int:
    """Questions this session may still ask: SESSION_QUESTIONS less those asked, and never more than the
    day's allowance has left (tokens at TOKENS_PER_QUESTION each, and Groq's requests left)."""
    by_tokens = max(0, (ai_client.GROQ_DAY_TOKENS - int(tokens_24h)) // TOKENS_PER_QUESTION)
    by_requests = ai_client.GROQ_DAY_REQUESTS if requests_left is None else max(0, int(requests_left))
    return max(0, min(SESSION_QUESTIONS - int(asked), by_tokens, by_requests))


def session_questions_left(asked: int, now: float | None = None) -> int:
    """questions_left with this server's last 24 hours of answers."""
    now = time.time() if now is None else now
    _usage[:] = [(t, n) for t, n in _usage if now - t < DAY_SECONDS]
    return questions_left(asked, sum(n for _, n in _usage), _requests_left[0])


# ─────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────

def run_analyst(question: str, my_team: pd.DataFrame, enriched_df: pd.DataFrame, xi_result: dict,
                bank_balance: float, free_transfers: int, available_chips: list, current_gw: int,
                chance_map: dict, bootstrap: dict | None = None, chat_history: list | None = None,
                plan_cards: list | None = None, chip_plan: str = "", calls: dict | None = None,
                news_data: dict | None = None, team_id: int = 0, data_version: str = "",
                data_time: str = "", odds_data: dict | None = None, free_hit: dict | None = None,
                plan_weeks: list | None = None, playing: list | None = None) -> dict:
    """An answer: {"answer", "sources": [{"name", "when"}], "busy", "cached", "tokens"}. A rate limit or a
    timeout gives the one busy line, with how long to wait when Groq says (never an exception); answers are cached
    per question, team and data version."""
    now = time.time()
    squad_ids = tuple(int(x) for x in my_team["player_id"]) if "player_id" in my_team.columns else ()
    key = cache_key(question, team_id, data_version, squad_ids, free_transfers, bank_balance)
    cached = _get_cached(key, now)
    if cached:
        return {**cached, "cached": True, "tokens": 0}
    deadline_status = get_deadline_status(bootstrap or {}, current_gw)
    context, sources = assemble_context(question, my_team, enriched_df, xi_result, bank_balance, free_transfers,
                                        available_chips, current_gw, chance_map, deadline_status, bootstrap,
                                        plan_cards, chip_plan, calls, news_data, data_time, odds_data,
                                        free_hit=free_hit, plan_weeks=plan_weeks, playing=playing)
    try:
        reply = (call_gemini if _provider() == "gemini" else call_groq)(question, context, chat_history)
    except ai_client.AIBusy as exc:
        log.warning("Analyst busy: %s", _redact(exc))
        return {"answer": busy_text(exc.retry_after), "sources": [], "busy": True, "cached": False, "tokens": 0}
    except ai_client.AIError as exc:
        log.error("Analyst failed: %s", _redact(exc))
        return {"answer": FAILED, "sources": [], "busy": True, "cached": False, "tokens": 0}
    _usage.append((now, reply.tokens))
    if reply.requests_left_today is not None:
        _requests_left[0] = reply.requests_left_today
    if not reply.text:          # the cap cut it off while it was still reasoning
        log.warning("Analyst answer empty (finish %s, %d tokens)", reply.finish, reply.tokens)
        return {"answer": FAILED, "sources": [], "busy": True, "cached": False, "tokens": reply.tokens}
    result = {"answer": reply.text, "sources": sources_used(reply.text, sources), "busy": False,
              "context_used": context}
    _set_cached(key, result, now)
    return {**result, "cached": False, "tokens": reply.tokens}


def analyst_status() -> dict:
    """What the analyst can use right now (keys read now, so a newly added key counts)."""
    provider = _provider()
    return {"llm_ready": bool(_key("GEMINI_API_KEY") if provider == "gemini" else _key("GROQ_API_KEY")),
            "provider": provider}


QUICK_QUESTIONS = [
    "Who should I captain this week?",
    "Any injury concerns in my squad?",
    "Should I use my free transfer or roll it?",
    "Is it worth taking a \u22124 hit this week?",
    "Explain the top transfer recommendation",
    "Should I play a chip this week?",
]
