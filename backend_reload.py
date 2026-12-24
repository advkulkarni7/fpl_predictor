"""Reload backend modules that went stale after a deploy.

Streamlit reruns the dashboard script on every interaction but keeps imported modules in memory.
After a push, Streamlit Cloud pulls the new files and reruns the new dashboard with the OLD phase
modules, so new imports fail ("cannot import name ...") until a manual reboot. fpl_dashboard.py
calls reload_stale() before its imports, reload_stale(force=True) after an ImportError, and
reload_stale() again after all its backend imports to stamp them in the same rerun. A reloaded
module's dependents (modules in the list that import it) are reloaded too, so they don't keep names
from the old version.
Keep this module small and stable: it is the one piece that cannot reload itself.
"""
from __future__ import annotations

import hashlib
import importlib
import logging
import os
import re
import sys
import time

log = logging.getLogger(__name__)

# Every local module the dashboard imports, directly or through another, in dependency order: later
# ones import from earlier ones (fpl_model_v2 and tracking are precompute-only; config.py is git-ignored,
# never deployed; this module can't reload itself). tests/test_backend_reload.py checks the list.
BACKEND_MODULES = ["fpl_season", "transfer_maths", "ui_html", "fpl_phase1_model", "fpl_phase2_fixtures",
                   "fpl_phase3_constraints", "chip_planner", "planner", "news", "top1k", "ai_client",
                   "fpl_phase7_analyst",
                   "app_nav", "floodlit", "shirts", "team_view", "transfer_view", "photos",
                   "captain_view", "player_view", "season_record", "player_search"]
STAMP = "_dashboard_loaded_at"
HASH = "_dashboard_src_hash"   # the source a module was loaded from; file times alone missed a deploy


def _src_hash(path: str) -> str | None:
    try:
        with open(path, "rb") as f:
            return hashlib.sha1(f.read()).hexdigest()
    except OSError:
        return None


def _imports(path: str, names) -> set[str]:
    """Which of `names` the module at `path` imports (import X / from X import ...)."""
    try:
        with open(path, encoding="utf-8") as f:
            src = f.read()
    except OSError:
        return set()
    return {n for n in names if re.search(rf"^\s*(from|import)\s+{re.escape(n)}\b", src, re.M)}


def reload_stale(modules=None, force: bool = False) -> list[str]:
    """Reload modules already in memory whose source file changed since they were loaded (newer file
    time, or different content: a deploy can leave file times that miss the change), or all of them
    if force; then every later module in the list that imports a reloaded one. Modules seen for the
    first time are stamped with their load time and source hash. Returns the names reloaded."""
    reloaded = []
    for name in modules or BACKEND_MODULES:
        mod = sys.modules.get(name)
        if mod is None:
            continue
        try:
            src_mtime = os.path.getmtime(mod.__file__)
        except (OSError, TypeError, AttributeError):
            continue
        stamp = getattr(mod, STAMP, None)
        old_hash, new_hash = getattr(mod, HASH, None), _src_hash(mod.__file__)
        changed = (stamp is not None and src_mtime > stamp) or (old_hash is not None and new_hash != old_hash)
        dep = mod.__file__ and (_imports(mod.__file__, reloaded) if reloaded else set())
        if force or changed or dep:
            try:
                mod = importlib.reload(mod)
                reloaded.append(name)
            except Exception as exc:   # keep the old module rather than break the page
                log.warning("Reload of %s failed: %s", name, exc)
                continue
        if getattr(mod, STAMP, None) is None or name in reloaded:
            setattr(mod, STAMP, time.time())
            setattr(mod, HASH, _src_hash(mod.__file__))
    if reloaded:
        log.info("Reloaded stale backend modules: %s", reloaded)
    return reloaded
