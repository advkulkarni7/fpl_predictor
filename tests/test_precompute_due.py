"""The precompute workflow's 'is a run due?' check (jobs/precompute_due.py)."""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import projection_inputs as pi

_spec = importlib.util.spec_from_file_location(
    "precompute_due", Path(__file__).resolve().parents[1] / "jobs" / "precompute_due.py")
due = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(due)

NOW = datetime(2026, 12, 18, 6, 0, tzinfo=timezone.utc)


def meta(hours_old, gw=15):
    return {"generated_at": (NOW - timedelta(hours=hours_old)).isoformat(), "current_gw": gw}


def events(current=15, next_deadline_in_h=29.0):
    nxt = (NOW + timedelta(hours=next_deadline_in_h)).isoformat().replace("+00:00", "Z")
    return [{"id": current, "is_current": True, "finished": True, "deadline_time": "2026-12-12T13:30:00Z"},
            {"id": current + 1, "is_current": False, "finished": False, "deadline_time": nxt}]


def test_recent_data_far_from_a_deadline_is_skipped():
    run, reason = due.decide(meta(2.0), events(), NOW)
    assert not run, reason


def test_data_over_five_and_a_half_hours_old_runs():
    assert due.decide(meta(5.6), events(), NOW)[0]


def test_hourly_before_a_deadline():
    assert due.decide(meta(1.0), events(next_deadline_in_h=2.5), NOW)[0]
    assert not due.decide(meta(0.5), events(next_deadline_in_h=2.5), NOW)[0], "not twice in one hour"


def test_a_deadline_passed_since_the_data_was_made():
    run, reason = due.decide(meta(1.0, gw=15), events(current=16), NOW)
    assert run and "GW16" in reason


def test_missing_meta_runs_and_api_down_falls_back_to_age():
    assert due.decide(None, events(), NOW)[0]
    assert not due.decide(meta(2.0), None, NOW)[0]
    assert due.decide(meta(6.0), None, NOW)[0]


# ── Redo the projections when something they use changed (projection_inputs' fingerprint) ──────────

def players(**changes):
    """bootstrap-static elements: three players; changes={id: {field: value}}."""
    base = {i: {"id": i, "now_cost": 50 + i, "status": "a", "chance_of_playing_next_round": None} for i in (1, 2, 3)}
    for pid, fields in changes.items():
        base[int(pid[1:])].update(fields)
    return list(base.values())


def fixtures(played=(1, 2)):
    return [{"id": f, "event": 16, "finished": False, "finished_provisional": f in played,
             "team_h_score": 1 if f in played else None, "team_a_score": 0 if f in played else None,
             "stats": [{"identifier": "bps"}] if f in played else []} for f in (1, 2, 3)]


def made_from(elements, fx, hours_old=2.0):
    """The meta of projections made hours_old ago from these inputs."""
    return {**meta(hours_old), pi.INPUTS_META_KEY: pi.fingerprint(elements, fx)}


def check(m, elements, fx):
    """change_check, then decide: (run, reason, check note)."""
    changed, note = due.change_check(m, pi.fingerprint(elements, fx), None)
    return (*due.decide(m, events(), NOW, changed), note)


def test_each_change_makes_the_projections_due():
    m = made_from(players(), fixtures())
    price = check(m, players(p2={"now_cost": 53}), fixtures())
    status = check(m, players(p3={"status": "d", "chance_of_playing_next_round": 75}), fixtures())
    chance = check(m, players(p3={"chance_of_playing_next_round": 0}), fixtures())
    played = check(m, players(), fixtures(played=(1, 2, 3)))
    assert price[0] and "player prices changed" in price[1], price
    assert status[0] and "status or chance of playing" in status[1], status
    assert chance[0] and "status or chance of playing" in chance[1], chance
    assert played[0] and "1 more fixture counted as played" in played[1], played


def test_no_change_means_not_due():
    run, reason, note = check(made_from(players(), fixtures()), players(), fixtures())
    assert not run and "nothing the projections use changed" in reason and note.startswith("no change"), reason


def test_the_five_and_a_half_hour_backstop_still_applies():
    run, reason, _ = check(made_from(players(), fixtures(), hours_old=5.6), players(), fixtures())
    assert run and "5.6 h old" in reason


def test_projections_from_before_the_check_record_a_fingerprint_once():
    run, reason, note = check(meta(2.0), players(), fixtures())          # no fingerprint in the meta yet
    assert run and reason == due.NO_FINGERPRINT and "records one" in note


def test_a_failed_change_check_falls_back_to_the_five_and_a_half_hour_rule():
    m = made_from(players(), fixtures())
    changed, note = due.change_check(m, None, "URLError: FPL is updating")
    assert changed is None and note.startswith("failed (URLError") and "5.5-hour rule" in note
    assert not due.decide(m, events(), NOW, changed)[0]
    assert due.decide({**m, "generated_at": meta(6.0)["generated_at"]}, events(), NOW, changed)[0]
    for broken in ({"error": "KeyError: 'elements'"}, {"prices": "x"}, "garbage"):   # a fingerprint its run couldn't make
        changed, note = due.change_check({**m, pi.INPUTS_META_KEY: broken}, pi.fingerprint(players(), fixtures()), None)
        assert changed is None and note.startswith("failed"), note


def job(monkeypatch, tmp_path, meta_file, get_json):
    """main()'s surroundings: FPL's answers (get_json), the meta file, the runner's temp folder, output and summary."""
    monkeypatch.setattr(due, "_get_json", get_json)
    monkeypatch.setattr(due, "META_PATH", meta_file)
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "out"))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    monkeypatch.delenv("FORCE", raising=False)
    monkeypatch.setattr(sys, "argv", ["precompute_due.py"])     # main() as the "Is a run due?" step calls it


def meta_made(hours_old: float, fp: dict) -> str:
    made = (datetime.now(timezone.utc) - timedelta(hours=hours_old)).isoformat()        # main() reads the real clock
    return json.dumps({"generated_at": made, "current_gw": 15, pi.INPUTS_META_KEY: fp}, indent=2)


def test_the_job_never_stops_when_fpl_doesnt_answer_and_keeps_its_decision_for_a_commit(tmp_path, monkeypatch):
    def down(url):
        raise OSError("FPL is down")
    meta_file = tmp_path / "pipeline_meta.json"
    job(monkeypatch, tmp_path, meta_file, down)
    for hours, due_now in ((2.0, False), (6.0, True)):
        fp = pi.fingerprint(players(), fixtures())
        meta_file.write_text(meta_made(hours, fp), encoding="utf-8")
        before = meta_file.read_bytes()
        assert due.main() == 0
        assert meta_file.read_bytes() == before                         # the check itself writes no data file
        note = json.loads(due.note_path().read_text(encoding="utf-8"))
        assert note["redo"] is due_now and note["check"].startswith("failed (OSError: FPL is down)")
        assert f"run={'true' if due_now else 'false'}" in (tmp_path / "out").read_text().splitlines()[-2]
        assert due.main(["--note"]) == 0                                # a commit step with something to commit
        written = json.loads(meta_file.read_text(encoding="utf-8"))
        assert written[pi.CHECK_META_KEY] == note and written[pi.INPUTS_META_KEY] == fp   # the fingerprint kept


def test_the_projections_run_carries_no_older_decision():
    import precompute
    old = {"at": NOW.isoformat(), "redo": False, "reason": "no change", "check": "..."}
    kept = precompute.carry_notes({"generated_at": "now", pi.INPUTS_META_KEY: {"prices": "new"}},
                                  {pi.CHECK_META_KEY: old, pi.INPUTS_META_KEY: {"prices": "old"}})
    assert pi.CHECK_META_KEY not in kept and kept[pi.INPUTS_META_KEY] == {"prices": "new"}   # the commit step adds it


# ── A run that changes nothing commits nothing (the workflow's commit step, run in a throwaway repo) ──

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "precompute.yaml"


def step_script(name: str) -> str:
    """The shell of the workflow step called name."""
    text = WORKFLOW.read_text(encoding="utf-8")
    block = text.split(f"- name: {name}\n", 1)[1].split("run: |\n", 1)[1]
    lines = []
    for line in block.splitlines():
        if line.strip() and not line.startswith(" " * 10):    # the step's script ends where its indent does
            break
        lines.append(line[10:])
    return "\n".join(lines) + "\n"


def bash() -> str | None:
    """A bash for the step (Git's own on Windows, never WSL's)."""
    if sys.platform == "win32":
        git = shutil.which("git")     # C:\Program Files\Git\cmd\, \mingw64\bin\ or \ucrt64\bin\: bash is in Git\bin
        found = [p / "bin" / "bash.exe" for p in (Path(git).resolve().parents if git else [])
                 if (p / "bin" / "bash.exe").exists()]
        return str(found[0]) if found else None
    return shutil.which("bash")


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def run_commit_step(repo: Path, tmp_path: Path, run_due: str):
    """The 'Commit updated artifacts' step as the workflow runs it (bash -e -o pipefail); run_due: the due step's
    output."""
    script = step_script("Commit updated artifacts").replace("${{ steps.due.outputs.run }}", run_due)
    script = script.replace("python3 ", f'"{Path(sys.executable).as_posix()}" ')
    env = {**os.environ, "RUNNER_TEMP": str(tmp_path), "GITHUB_REF_NAME": "main"}
    return subprocess.run([bash(), "--noprofile", "--norc", "-eo", "pipefail", "-c", script], cwd=repo, env=env,
                          capture_output=True, text=True)


def repo_with_data(tmp_path: Path, meta_text: str) -> Path:
    """A clone of a bare origin holding data/pipeline_meta.json and data/news.json, with the due step's modules."""
    root = Path(__file__).resolve().parents[1]
    origin, repo = tmp_path / "origin.git", tmp_path / "work"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True)
    subprocess.run(["git", "clone", "-q", "-c", "core.autocrlf=false", str(origin), str(repo)], check=True,
                   capture_output=True)
    git(repo, "symbolic-ref", "HEAD", "refs/heads/main")      # whatever git's default branch name is here
    (repo / "data").mkdir()
    (repo / "data" / "pipeline_meta.json").write_text(meta_text, encoding="utf-8", newline="\n")
    (repo / "data" / "news.json").write_text('{"items": []}\n', encoding="utf-8", newline="\n")
    git(repo, "add", "data")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "data")
    git(repo, "push", "-q", "origin", "main")
    (repo / "jobs").mkdir()
    for f in ("jobs/precompute_due.py", "projection_inputs.py", "fpl_season.py"):     # untracked, as in a checkout
        shutil.copy(root / f, repo / f)
    return repo


def test_a_run_that_changes_nothing_leaves_pipeline_meta_untouched_and_commits_nothing(tmp_path, monkeypatch):
    if bash() is None:
        pytest.skip("no bash to run the workflow's step")
    boot, fx = {"events": events(), "elements": players()}, fixtures()
    answers = {due.BOOTSTRAP_URL: boot, due.FIXTURES_URL: fx}
    repo = repo_with_data(tmp_path, meta_made(2.0, pi.fingerprint(players(), fixtures())))
    meta_file = repo / "data" / "pipeline_meta.json"
    job(monkeypatch, tmp_path, meta_file, answers.__getitem__)
    before, head = meta_file.read_bytes(), git(repo, "rev-parse", "HEAD")
    assert due.main() == 0                                              # the "Is a run due?" step
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "Not redoing them: nothing the projections use changed" in summary, summary
    assert meta_file.read_bytes() == before
    done = run_commit_step(repo, tmp_path, "false")
    assert done.returncode == 0 and "No artifact changes to commit." in done.stdout, done.stdout + done.stderr
    assert git(repo, "rev-parse", "HEAD") == head and git(repo, "rev-parse", "origin/main") == head
    assert meta_file.read_bytes() == before

    # the same run with the news changed commits it, and its decision goes in pipeline_meta.json with it
    (repo / "data" / "news.json").write_text('{"items": [1]}\n', encoding="utf-8", newline="\n")
    done = run_commit_step(repo, tmp_path, "false")
    assert done.returncode == 0, done.stdout + done.stderr
    assert git(repo, "log", "-1", "--format=%s", "origin/main") == "chore: refresh football news"
    committed = json.loads(git(repo, "show", "origin/main:data/pipeline_meta.json"))
    assert committed[pi.CHECK_META_KEY] == json.loads(due.note_path().read_text(encoding="utf-8"))
    assert committed[pi.CHECK_META_KEY]["redo"] is False
