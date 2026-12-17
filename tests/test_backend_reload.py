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


def test_backend_list_order_puts_phase1_first():
    assert backend_reload.BACKEND_MODULES[0] == "fpl_phase1_model"
