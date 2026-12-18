"""Right after a deadline FPL answers HTTP 503 for an hour or two. A precompute run then ends
successfully with a plain notice (the next hourly run retries); any other error still fails it."""
import requests

import fpl_phase1_model as p1
import precompute


def http_error(status, text=""):
    resp = requests.Response()
    resp.status_code = status
    resp._content = text.encode()
    return requests.exceptions.HTTPError(f"{status} Server Error", response=resp)


def _run_raises(monkeypatch, exc):
    def boom():
        raise exc
    monkeypatch.setattr(precompute, "run_pipeline", boom)
    monkeypatch.setattr(precompute, "_read_meta", lambda: None)


def test_503_ends_the_run_successfully_with_a_notice(monkeypatch, capsys):
    _run_raises(monkeypatch, http_error(503, "The game is being updated."))
    assert precompute.main() == 0
    assert "FPL is updating; the next hourly run will retry." in capsys.readouterr().out


def test_other_errors_still_fail_the_run(monkeypatch):
    _run_raises(monkeypatch, http_error(500))
    assert precompute.main() == 1
    _run_raises(monkeypatch, ValueError("bad data"))
    assert precompute.main() == 1


def test_many_failed_player_fetches_during_an_update_end_successfully(monkeypatch):
    _run_raises(monkeypatch, p1.HistoryFetchError("40 of 683 player history fetches failed"))
    def updating():
        raise http_error(503)
    monkeypatch.setattr(precompute, "fetch_bootstrap", updating)
    assert precompute.main() == 0
    # same failures while FPL answers normally: a real failure
    monkeypatch.setattr(precompute, "fetch_bootstrap", lambda: {"events": []})
    assert precompute.main() == 1
