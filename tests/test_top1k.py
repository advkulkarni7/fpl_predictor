"""The top 1,000's ownership (top1k, jobs/collect_top1k.py): the counting rules, once a gameweek after its deadline,
and a failed fetch keeping the last file."""
import json
import sys
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

import pytest

import top1k

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jobs"))
import collect_top1k as job  # noqa: E402

NOW = datetime(2026, 12, 21, 21, 0, tzinfo=timezone.utc)
BOOT = {"events": [{"id": 15, "deadline_time": "2026-12-13T11:00:00Z"},
                   {"id": 16, "deadline_time": "2026-12-19T11:00:00Z"},
                   {"id": 17, "deadline_time": "2026-12-26T11:00:00Z"}]}


def pick(el, pos, captain=False):
    return {"element": el, "position": pos, "multiplier": 2 if captain else (1 if pos <= 11 else 0),
            "is_captain": captain}


def test_owned_started_and_captained_are_counted_once_per_manager():
    """Owned: in his 15. Started: in his XI (1-11; a bench player isn't a starter even under a Bench Boost).
    Captained: his captain, a Triple Captain too."""
    a = [pick(1, 1), pick(2, 2, captain=True), pick(3, 12)]
    b = [pick(1, 1, captain=True) | {"multiplier": 3}, pick(3, 5)]
    c = [pick(2, 13) | {"multiplier": 1}, pick(4, 3), pick(4, 3)]        # a Bench Boost; 4 listed twice
    got = top1k.count([a, b, c])
    assert got[1] == {"owned": 66.7, "started": 66.7, "captained": 33.3}
    assert got[2] == {"owned": 66.7, "started": 33.3, "captained": 33.3}
    assert got[3] == {"owned": 66.7, "started": 33.3, "captained": 0.0}
    assert got[4] == {"owned": 33.3, "started": 33.3, "captained": 0.0}
    assert top1k.count([]) == {}


def _api(gw_picks, calls, fail_standings=None):
    """A fake FPL: bootstrap, 2 standings pages of 2 managers (TOP_N 4), and each manager's picks."""
    def fetch(url):
        calls.append(url)
        if "bootstrap-static" in url:
            return json.dumps(BOOT).encode()
        if "standings" in url:
            if fail_standings:
                raise urllib.error.HTTPError(url, fail_standings, "busy", {"Retry-After": "5"}, None)
            page = int(url.rsplit("=", 1)[1])
            rows = [{"entry": 100 + 2 * (page - 1) + k} for k in range(2)]
            return json.dumps({"standings": {"has_next": page < 2, "results": rows}}).encode()
        entry = int(url.split("/entry/")[1].split("/")[0])
        return json.dumps({"picks": gw_picks[entry]}).encode()
    return fetch


@pytest.fixture
def small(monkeypatch, tmp_path):
    monkeypatch.setattr(top1k, "TOP_N", 4)
    monkeypatch.setattr(top1k, "PAGE_SIZE", 2)
    meta = tmp_path / "pipeline_meta.json"
    meta.write_text(json.dumps({"status": "ready"}), encoding="utf-8")
    return tmp_path / "top1k.json", meta


PICKS = {100: [pick(1, 1, True)], 101: [pick(1, 1)], 102: [pick(2, 1, True)], 103: [pick(1, 12), pick(2, 1, True)]}


def test_fetched_once_a_gameweek_after_its_deadline(small):
    path, meta = small
    assert top1k.due(BOOT, {}, NOW) == 16                       # GW16's deadline has passed, no file yet
    assert top1k.due(BOOT, {"gw": 16}, NOW) is None             # already this gameweek's
    assert top1k.due(BOOT, {"gw": 16}, datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)) == 17
    assert top1k.due(BOOT, {}, datetime(2026, 8, 1, tzinfo=timezone.utc)) is None     # before any deadline
    calls = []
    info = job.run(NOW, fetch=_api(PICKS, calls), sleep=lambda s: None, path=path, meta_path=meta)
    assert info["status"] == "ok" and info["gw"] == 16 and len(calls) == 1 + 2 + 4
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["gw"] == 16 and saved["managers"] == 4
    assert saved["players"]["1"] == {"owned": 75.0, "started": 50.0, "captained": 25.0}
    calls.clear()
    assert job.run(NOW, fetch=_api(PICKS, calls), sleep=lambda s: None, path=path, meta_path=meta)["skipped"]
    assert len(calls) == 1                                       # bootstrap only, the same gameweek
    # pages show it while it's this gameweek's, and nothing once the next deadline has passed
    assert top1k.fresh(saved, BOOT, NOW) == saved
    assert top1k.fresh(saved, BOOT, datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)) == {}


def test_a_failed_fetch_keeps_the_last_file_and_tries_again_next_run(small):
    path, meta = small
    last = json.dumps({"gw": 15, "fetched_at": "2026-12-13T12:00:00Z", "managers": 1000,
                       "players": {"1": {"owned": 80.0, "started": 75.0, "captained": 60.0}}}, indent=1)
    path.write_text(last, encoding="utf-8")
    calls, waits = [], []
    info = job.run(NOW, fetch=_api(PICKS, calls, fail_standings=429), sleep=waits.append, path=path, meta_path=meta)
    assert info["status"] == "failed" and info["kept_gw"] == 15
    assert path.read_text(encoding="utf-8") == last                          # the last file, untouched
    note = json.loads(meta.read_text(encoding="utf-8"))
    assert note["top1k"]["status"] == "failed" and note["status"] == "ready"   # noted; the rest left alone
    assert len([u for u in calls if "standings" in u]) == job.RETRIES + 1     # retried, with the 429's wait
    assert waits == [5.0] * job.RETRIES
    # FPL updating (503): backoff 2, 4, 8, 16 s, and still the last file
    waits.clear()
    job.run(NOW, fetch=_api(PICKS, [], fail_standings=503), sleep=waits.append, path=path, meta_path=meta)
    assert waits == [2.0, 4.0, 8.0, 16.0] and path.read_text(encoding="utf-8") == last
    # the next run, FPL answering again: this gameweek's file
    assert job.run(NOW, fetch=_api(PICKS, []), sleep=lambda s: None, path=path, meta_path=meta)["status"] == "ok"
    assert json.loads(path.read_text(encoding="utf-8"))["gw"] == 16
