"""Reload backend modules that went stale after a deploy.

Streamlit reruns the dashboard script on every interaction but keeps imported modules in memory.
After a push, Streamlit Cloud pulls the new files and reruns the new dashboard with the OLD phase
modules, so new imports fail ("cannot import name ...") until a manual reboot. fpl_dashboard.py
calls reload_stale() before its imports and reload_stale(force=True) after an ImportError.
Keep this module small and stable: it is the one piece that cannot reload itself.
"""
from __future__ import annotations

import importlib
import logging
import os
import sys
import time

log = logging.getLogger(__name__)

# Order matters: later modules import from earlier ones.
BACKEND_MODULES = ["fpl_phase1_model", "fpl_phase2_fixtures", "fpl_phase3_constraints",
                   "fpl_phase4_optimizer", "chip_planner", "fpl_model_v2", "tracking",
                   "transfer_maths", "fpl_phase7_analyst"]
STAMP = "_dashboard_loaded_at"


def reload_stale(modules=None, force: bool = False) -> list[str]:
    """Reload modules already in memory whose source file changed since they were loaded (or all
    of them if force). Modules seen for the first time are stamped with their load time.
    Returns the names reloaded."""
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
        if force or (stamp is not None and src_mtime > stamp):
            try:
                mod = importlib.reload(mod)
                reloaded.append(name)
            except Exception as exc:   # keep the old module rather than break the page
                log.warning("Reload of %s failed: %s", name, exc)
                continue
        if getattr(mod, STAMP, None) is None or name in reloaded:
            setattr(mod, STAMP, time.time())
    if reloaded:
        log.info("Reloaded stale backend modules: %s", reloaded)
    return reloaded
