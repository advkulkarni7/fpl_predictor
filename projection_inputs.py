"""What the projections are made from that FPL changes between data-job runs, kept as a small fingerprint in
pipeline_meta.json (standard library only: the workflow's "Is a run due?" step reads it before installing anything).
The projections' run records the fingerprint of what it used (precompute.py); each later run compares FPL's latest
with it and redoes the projections when something that matters changed (jobs/precompute_due.py).

  fingerprint(elements, fixtures)   player prices; player status and chance of playing; the fixtures counted as played
  changes(old, new)                 what differs, in plain words ([] when nothing that matters changed)
"""
from __future__ import annotations

import hashlib
import json

import fpl_season

INPUTS_META_KEY = "inputs_fingerprint"   # pipeline_meta.json: the fingerprint of the last projections' inputs
CHECK_META_KEY = "projections_check"     # pipeline_meta.json: this run's decision on the projections, and why
DIGEST_CHARS = 16       # each part is a sha256 cut to 16 hex characters: small in the file, and no two inputs share one
PARTS = ("prices", "status", "played")


def _digest(rows: list) -> str:
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()[:DIGEST_CHARS]


def fingerprint(elements: list[dict], fixtures) -> dict:
    """The fingerprint of what the projections depend on: every player's price (now_cost), his status and chance of
    playing next round (bootstrap-static's elements), and the fixtures counted as played by the rule the projections
    use (fpl_season.counted_fixture_ids; fixtures: FPL's records or a DataFrame of them). {"prices", "status",
    "played": digests, "played_count": how many fixtures count}."""
    players = sorted(elements, key=lambda e: int(e["id"]))
    played = sorted(fpl_season.counted_fixture_ids(fixtures))
    return {"prices": _digest([[int(e["id"]), e.get("now_cost")] for e in players]),
            "status": _digest([[int(e["id"]), e.get("status"), e.get("chance_of_playing_next_round")] for e in players]),
            "played": _digest(played), "played_count": len(played), "player_count": len(players)}


def changes(old: dict, new: dict) -> list[str]:
    """What FPL's latest fingerprint (new) has that the last projections' (old) didn't, in plain words: 'player prices
    changed', 'player status or chance of playing changed', '2 more fixtures counted as played'; [] when nothing that
    matters changed. Raises ValueError when old isn't a whole fingerprint (its run couldn't record one)."""
    if not isinstance(old, dict) or any(not isinstance(old.get(k), str) for k in PARTS):
        raise ValueError(f"the last projections recorded no fingerprint ({old!r:.80})")
    out = []
    added = int(new.get("player_count") or 0) - int(old.get("player_count") or new.get("player_count") or 0)
    if added > 0:     # every player's ID is in the prices' digest too: a new one always counts (audit A8-01)
        out.append(f"{added} new player{'' if added == 1 else 's'} in FPL")
    if old["prices"] != new["prices"]:
        out.append("player prices changed")
    if old["status"] != new["status"]:
        out.append("player status or chance of playing changed")
    if old["played"] != new["played"]:
        more = int(new.get("played_count", 0)) - int(old.get("played_count", 0))
        out.append(f"{more} more fixture{'' if more == 1 else 's'} counted as played" if more > 0
                   else "the fixtures counted as played changed")
    return out
