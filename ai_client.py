"""Groq's chat API in a few lines of standard library (Dec 2026): the data job's news facts and the AI Analyst
both call chat(). A rate limit (HTTP 429) or a timeout is AIBusy, anything else AIError: callers show one
plain line and carry on. The key goes only in the Authorization header, never in a message or a log.

Groq's free tier (console.groq.com/docs/rate-limits, checked 20 Dec 2026; the x-ratelimit-limit-requests and
x-ratelimit-limit-tokens headers agree): per model, for the whole account, 100 requests and 200,000 tokens a
day and 8,000 tokens a minute. llama-3.3-70b-versatile, which the analyst used, is no longer offered.
"""
from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
TIMEOUT_S = 45                 # a whole answer; longer counts as busy
USER_AGENT = "fpl-assistant/1.0"
ANALYST_MODEL = "openai/gpt-oss-120b"   # the analyst: Groq's largest free model (Dec 2026)
FACTS_MODEL = "openai/gpt-oss-20b"      # the data job: its own model, so its daily limits are separate
GROQ_DAY_TOKENS = 200_000      # free tier, per model per day
GROQ_DAY_REQUESTS = 100        # free tier, per model per day
GROQ_MINUTE_TOKENS = 8_000     # free tier, per model per minute


class AIBusy(Exception):
    """Groq's rate limit (429) or a timeout: try again in a minute."""

    def __init__(self, why: str, retry_after: float | None = None):
        super().__init__(why)
        self.retry_after = retry_after


class AIError(Exception):
    """Any other failure: a bad key, a bad request, an unreadable answer."""


@dataclass(frozen=True)
class Reply:
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish: str                     # "stop", or "length" when max_tokens cut it off
    requests_left_today: int | None  # Groq's x-ratelimit-remaining-requests (per day)

    @property
    def tokens(self) -> int:
        """Every token the call counted against the limits."""
        return self.prompt_tokens + self.completion_tokens


def _number(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def chat(key: str, model: str, messages: list[dict], max_tokens: int, json_schema: dict | None = None,
         reasoning_effort: str | None = None, temperature: float | None = None,
         timeout: float = TIMEOUT_S) -> Reply:
    """One chat completion. json_schema makes the answer strict JSON (Groq's structured outputs)."""
    body: dict = {"model": model, "messages": messages, "max_completion_tokens": int(max_tokens)}
    if json_schema is not None:
        body["response_format"] = {"type": "json_schema",
                                   "json_schema": {"name": "answer", "strict": True, "schema": json_schema}}
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    if temperature is not None:
        body["temperature"] = temperature
    req = urllib.request.Request(GROQ_URL, data=json.dumps(body).encode("utf-8"), method="POST",
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                          "User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            headers, raw = resp.headers, resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            raise AIBusy("rate limit", _number(exc.headers.get("retry-after"))) from None
        detail = exc.read()[:300].decode("utf-8", errors="replace")
        raise AIError(f"HTTP {exc.code}: {detail}") from None
    except (TimeoutError, socket.timeout):
        raise AIBusy("timeout") from None
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            raise AIBusy("timeout") from None
        raise AIError(f"no connection: {exc.reason}") from None
    try:
        data = json.loads(raw)
        choice = data["choices"][0]
        usage = data.get("usage") or {}
        left = _number(headers.get("x-ratelimit-remaining-requests"))
        return Reply(str(choice["message"].get("content") or "").strip(), int(usage.get("prompt_tokens", 0)),
                     int(usage.get("completion_tokens", 0)), str(choice.get("finish_reason") or ""),
                     int(left) if left is not None else None)
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise AIError(f"unreadable answer: {type(exc).__name__}") from None
