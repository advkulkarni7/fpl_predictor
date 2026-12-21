"""Which FPL season a bootstrap belongs to, the one before it, and which of its fixtures count as played
(standard library only, so the precompute workflow's "Is a run due?" step can use it before installing
anything).

A season is named by its first GW's deadline year: 2026/27's GW1 deadline is in August 2026, so its
prior season is "2025-26". fpl_model_v2 (prior-season data for v2) and the workflow's cache key for
those files both use prior_season().
"""
from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:   # for the annotation only: this module stays standard library when it runs
    import pandas as pd


def _yes(v) -> bool:
    """A true flag (Python or numpy bool); None, NaN and False are not."""
    return v is not None and bool(v == True)  # noqa: E712  (numpy bools and NaN compare, they don't 'is')


def _present(v) -> bool:
    """A value that's there: not None or NaN, and not an empty string or list ("[]" in a CSV)."""
    if v is None or (isinstance(v, float) and v != v):
        return False
    return not (isinstance(v, (str, list, tuple)) and (len(v) == 0 or v == "[]"))


def counted_fixture_ids(fixtures: pd.DataFrame | Iterable[dict] | None) -> set[int]:
    """The fixtures whose matches count, the same everywhere (model v2's team table and player rows, the data
    job's history refresh): FPL has marked them finished_provisional or finished, and their score and stats
    are present. A match still in play, or one without its stats, counts nowhere. fixtures: FPL's fixture
    records (dicts) or a DataFrame of them (FPL's records always carry the score and stats fields, empty until
    the match is played; a record without those fields is judged by its flags alone)."""
    rows = fixtures.to_dict("records") if hasattr(fixtures, "to_dict") else fixtures
    return {int(f["id"]) for f in rows or []
            if (_yes(f.get("finished")) or _yes(f.get("finished_provisional")))
            and all(k not in f or _present(f.get(k)) for k in ("team_h_score", "team_a_score", "stats"))}


def finished_fixture_ids(fixtures: pd.DataFrame | Iterable[dict] | None) -> set[int]:
    """The fixtures FPL has marked finished (its figures processed), not just finished_provisional: the data
    job fetches a club's history once more when one of its counted fixtures gets there."""
    rows = fixtures.to_dict("records") if hasattr(fixtures, "to_dict") else fixtures
    return {int(f["id"]) for f in rows or [] if _yes(f.get("finished"))}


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
