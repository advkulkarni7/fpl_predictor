"""Which FPL season a bootstrap belongs to, and the one before it (standard library only, so the
precompute workflow's "Is a run due?" step can use it before installing anything).

A season is named by its first GW's deadline year: 2026/27's GW1 deadline is in August 2026, so its
prior season is "2025-26". fpl_model_v2 (prior-season data for v2) and the workflow's cache key for
those files both use prior_season().
"""
from __future__ import annotations

from datetime import datetime


def prior_season(first_deadline: str) -> str:
    """'2025-26' for a season whose GW1 deadline is in 2026."""
    y = datetime.fromisoformat(str(first_deadline).replace("Z", "+00:00")).year
    return f"{y - 1}-{str(y)[2:]}"


def prior_season_of(events: list) -> str:
    """prior_season() from bootstrap-static's events (FPL lists GW1 first)."""
    return prior_season(events[0]["deadline_time"])


def season_name(first_deadline: str) -> str:
    """'2026-27' for a season whose GW1 deadline is in 2026."""
    y = datetime.fromisoformat(str(first_deadline).replace("Z", "+00:00")).year
    return f"{y}-{str(y + 1)[2:]}"


def season_of(events: list) -> str:
    """season_name() from bootstrap-static's events (FPL lists GW1 first): the season they belong to."""
    return season_name(events[0]["deadline_time"])
