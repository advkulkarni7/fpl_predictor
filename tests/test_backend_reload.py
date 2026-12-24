"""The reload safeguard picks up changed backend modules without a restart."""
import importlib
import os
import sys
import time

import backend_reload


def write(path, text, mtime):
    path.write_text(text)
    os.utime(path, (mtime, mtime))


def test_stale_module_is_reloaded_and_fresh_one_left_alone(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    mod_path = tmp_path / "fake_backend_mod.py"
    write(mod_path, "VALUE = 1\n", time.time() - 100)
    importlib.invalidate_caches()
    import fake_backend_mod
    try:
        assert backend_reload.reload_stale(["fake_backend_mod"]) == []          # first sight: stamped only
        assert backend_reload.reload_stale(["fake_backend_mod"]) == []          # unchanged: no reload
        write(mod_path, "VALUE = 2\ndef new_func():\n    return 42\n", time.time() + 5)   # "git pull"
        assert backend_reload.reload_stale(["fake_backend_mod"]) == ["fake_backend_mod"]
        assert sys.modules["fake_backend_mod"].VALUE == 2
        assert sys.modules["fake_backend_mod"].new_func() == 42
    finally:
        sys.modules.pop("fake_backend_mod", None)


def test_force_reload_recovers_a_missing_name(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    mod_path = tmp_path / "fake_backend_mod2.py"
    write(mod_path, "A = 1\n", time.time() - 100)
    importlib.invalidate_caches()
    import fake_backend_mod2  # noqa: F401
    try:
        # file changed but the module was never stamped (loaded before the safeguard existed)
        write(mod_path, "A = 1\nB = 2\n", time.time() - 50)
        assert not hasattr(sys.modules["fake_backend_mod2"], "B")
        assert backend_reload.reload_stale(["fake_backend_mod2"], force=True) == ["fake_backend_mod2"]
        from fake_backend_mod2 import B
        assert B == 2
    finally:
        sys.modules.pop("fake_backend_mod2", None)


def test_backend_list_order_puts_fpl_season_then_phase1_first():  # kept: see the dependency-order test below
    mods = backend_reload.BACKEND_MODULES      # phase1 imports fpl_season (and transfer_maths' FPL rules: finish-2)
    assert mods[0] == "fpl_season" and mods.index("fpl_season") < mods.index("fpl_phase1_model")


def test_changed_content_with_an_old_file_time_is_reloaded(tmp_path, monkeypatch):
    """A deploy left transfer_maths stale: the new file's time didn't look newer than the load stamp.
    The source hash catches it."""
    monkeypatch.syspath_prepend(str(tmp_path))
    mod_path = tmp_path / "fake_backend_mod3.py"
    write(mod_path, "X = 1\n", time.time() - 100)
    importlib.invalidate_caches()
    import fake_backend_mod3  # noqa: F401
    try:
        assert backend_reload.reload_stale(["fake_backend_mod3"]) == []           # stamped (time + hash)
        write(mod_path, "X = 1\ndef xi_total_range():\n    return 1\n", time.time() - 90)   # older time
        assert backend_reload.reload_stale(["fake_backend_mod3"]) == ["fake_backend_mod3"]
        assert sys.modules["fake_backend_mod3"].xi_total_range() == 1
        assert backend_reload.reload_stale(["fake_backend_mod3"]) == []           # unchanged now
    finally:
        sys.modules.pop("fake_backend_mod3", None)


def test_a_reloaded_module_reloads_the_modules_that_import_from_it(tmp_path, monkeypatch):
    """phase 2 and 3 do 'from fpl_phase1_model import ...': if only phase 1 changed, they must not keep
    names from the old phase 1."""
    monkeypatch.syspath_prepend(str(tmp_path))
    write(tmp_path / "dep_base.py", "X = 1\n", time.time() - 100)
    write(tmp_path / "dep_user.py", "from dep_base import X\n", time.time() - 100)
    write(tmp_path / "dep_other.py", "Y = 3\n", time.time() - 100)
    importlib.invalidate_caches()
    import dep_base, dep_user, dep_other  # noqa: F401,E401
    names = ["dep_base", "dep_user", "dep_other"]
    try:
        assert backend_reload.reload_stale(names) == []
        write(tmp_path / "dep_base.py", "X = 2\n", time.time() - 50)   # the source hash catches it
        assert backend_reload.reload_stale(names) == ["dep_base", "dep_user"]   # dep_other is left alone
        assert sys.modules["dep_user"].X == 2
        write(tmp_path / "dep_user.py", "from dep_base import X\nZ = 1\n", time.time() - 40)
        assert backend_reload.reload_stale(names) == ["dep_user"]               # nothing imports dep_user
    finally:
        for n in names:
            sys.modules.pop(n, None)


NOT_RELOADED = {"backend_reload": "can't reload itself", "config": "git-ignored settings, never deployed"}


def test_every_local_module_the_dashboard_imports_is_on_the_reload_list():
    """A module missing from the list keeps its old copy on Streamlit Cloud after a push, and pages fail
    with missing-function errors (planner was missing until 19 Dec 2026)."""
    from conftest import ROOT
    local = {p.stem for p in ROOT.glob("*.py")} | set(NOT_RELOADED)
    seen, todo = set(), ["fpl_dashboard"]
    while todo:                                   # everything reachable from the dashboard
        found = backend_reload._imports(str(ROOT / f"{todo.pop()}.py"), local) - seen
        seen |= found
        todo += [m for m in found if (ROOT / f"{m}.py").exists()]
    assert seen - set(NOT_RELOADED) == set(backend_reload.BACKEND_MODULES)


def test_backend_list_is_the_dashboards_modules_in_dependency_order():
    from conftest import ROOT
    mods = backend_reload.BACKEND_MODULES
    assert "fpl_model_v2" not in mods and "tracking" not in mods and "fpl_phase4_optimizer" not in mods
    assert {"chip_planner", "fpl_phase7_analyst", "transfer_maths"} <= set(mods)
    for i, m in enumerate(mods):
        deps = backend_reload._imports(str(ROOT / f"{m}.py"), mods)
        assert deps <= set(mods[:i]), f"{m} imports {deps - set(mods[:i])}, listed after it"
