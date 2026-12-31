from __future__ import annotations

import json
import os
import traceback
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from fpl_phase1_model import (
    build_current_features,
    HistoryFetchError,
    build_player_history_df,
    compute_expected_pts,
    configure_logging,
    fetch_bootstrap,
    fetch_current_gw,
    fetch_fixtures,
    train_models,
)
from fpl_phase2_fixtures import (
    FIXTURE_LOOKAHEAD,
    build_custom_difficulty,
    build_fixture_run,
    build_player_fixture_scores,
    build_team_form,
)

import chip_planner
import fpl_model_v2
import news
import photos
import projection_inputs
import tracking

DATA_DIR = Path(__file__).resolve().parent / "data"
PRIOR_CACHE_DIR = Path(__file__).resolve().parent / ".cache"   # last season's data for v2 priors (gitignored)
FIXTURE_SCORES_CSV = DATA_DIR / "player_fixture_scores.csv"   # the projections, stored once (audit A14-06)
PIPELINE_META_JSON = DATA_DIR / "pipeline_meta.json"
TOP1K_META_KEY = "top1k"    # pipeline_meta.json's note from the top-1,000 step, kept when this rewrites the file
PHOTOS_META_KEY = "photos"                  # its note on the photo check (photos.refresh)
DETAILS_META_KEY = "fixture_details"        # its note on data/fixture_details.csv
# kept from the last run when this has none (the run's decision on the projections, projections_check, is added by the
# workflow's commit step: an older run's isn't carried over)
CARRIED_META_KEYS = (TOP1K_META_KEY, PHOTOS_META_KEY, DETAILS_META_KEY, news.RUN_META_KEY)   # news: the last news run
MODEL_METRICS_CSV  = DATA_DIR / "model_metrics.csv"
TEAM_DIFFICULTY_JSON = DATA_DIR / "team_difficulty.json"   # per-team defence/attack ratings (Fixture Planner)
MODEL_METRICS_JSON = DATA_DIR / "model_metrics.json"
PRICE_CHANGES_CSV = DATA_DIR / "price_changes.csv"     # FPL's price-change fields, append-only (Price watch backtest)
FIXTURE_DETAILS_CSV = DATA_DIR / "fixture_details.csv"   # the model's numbers behind each player-fixture, next 6 GWs
FIXTURE_DETAILS_MAX_BYTES = 600_000   # its cap: the hourly data job commits it, so it must stay small (~4,000 rows fit)
PHOTOS_JSON = DATA_DIR / "photos.json"     # which FPL player photos and club logos load (photos.py; pages show only those)
ODDS_JSON = DATA_DIR / "odds.json"     # the match odds the run used (next GW) and The Odds API's last call and credits
PRICE_FIELDS = ["cost", "pct", "l0", "l1", "l2", "locked"]
PIPELINE_VERSION = "precompute-v1"


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_float(val):
    try:
        if val is None or pd.isna(val):
            return None
        return float(val)
    except (TypeError, ValueError):
        return None


def _build_model_metrics_df(models: dict) -> pd.DataFrame:
    """
    Build a DataFrame of per-position model metrics for the CSV artefact.

    Column alignment with model_metrics.json (v5.1):
      - train_size / test_size: correct keys from train_models() output.
        Previous versions read "n_train_rows" which was never stored,
        producing a column of all-None values. Fixed in precompute v1.1.
      - cv_rmse / cv_r2: cross-validation metrics (always present in v5+).
      - cv_degraded: True when CV R² < 0 (added in Phase 1 v5.1).
        Allows the dashboard / monitoring to surface degraded positions
        without re-parsing the full JSON.
    """
    rows: list[dict] = []
    for pos, info in (models or {}).items():
        if not isinstance(info, dict):
            continue
        model_obj = info.get("model")
        rows.append(
            {
                "position":            str(pos),
                "rmse":                _safe_float(info.get("rmse")),
                "r2":                  _safe_float(info.get("r2")),
                "cv_rmse":             _safe_float(info.get("cv_rmse")),
                "cv_r2":               _safe_float(info.get("cv_r2")),
                "naive_baseline_rmse": _safe_float(info.get("naive_baseline_rmse")),
                "beats_baseline":      bool(info.get("beats_baseline")) if info.get("beats_baseline") is not None else None,
                # cv_degraded: CV R² < 0 — model generalises worse than mean
                # predictor. Predictions for this position are blended with
                # the naive roll3_pts baseline in build_current_features.
                "cv_degraded":         bool(info.get("cv_degraded", False)),
                "model_name":          type(model_obj).__name__ if model_obj is not None else None,
                # train_size / test_size: correct keys as stored by train_models().
                # "n_train_rows" was the old (wrong) key — never populated.
                "train_size":          int(info["train_size"]) if info.get("train_size") is not None else None,
                "test_size":           int(info["test_size"])  if info.get("test_size")  is not None else None,
            }
        )
    return pd.DataFrame(rows)



def add_short_names(df: pd.DataFrame, bootstrap: dict) -> pd.DataFrame:
    """FPL's short names in the file (player_short, team_short), so a page that needs no FPL call shows them when FPL
    is down (audit A8-04: the team-free projections showed full names then). Not "web_name": transfer_maths._name
    would take that over the app's names, which tell two players of the same name apart."""
    web = {int(e["id"]): e.get("web_name") for e in bootstrap.get("elements", []) if e.get("web_name")}
    short = {int(t["id"]): t.get("short_name") for t in bootstrap.get("teams", []) if t.get("short_name")}
    out = df.copy()
    out["player_short"] = out["player_id"].map(web).fillna(out["player_name"])
    if "team_id" in out.columns:
        out["team_short"] = out["team_id"].map(short).fillna(out["team_name"])
    return out


def fill_backup_weeks(enriched_df: pd.DataFrame, next_gw: int) -> pd.DataFrame:
    """Model v2 failed, so there are no proj_gw columns: give the backup model weekly projections for
    the weeks with fixture columns (gw{n}_opponent/difficulty, 5 weeks), so the 5-GW transfer gains
    and value picks cover 5 weeks rather than one. Week 1 is the backup's next-GW points; later weeks
    scale them by each week's fixtures and difficulty (blank 0, double x2, chip_planner's fallback)
    and by v2's scale per week ahead. No start_gw columns: the app hides its "Starts" labels."""
    weeks = sorted(int(c[2:].split("_")[0]) for c in enriched_df.columns
                   if c.startswith("gw") and c.endswith("_opponent") and c[2:].split("_")[0].isdigit())
    weeks = [g for g in weeks if g >= int(next_gw)]
    if not weeks or weeks[0] != int(next_gw):
        return enriched_df
    out = enriched_df.copy()
    for k, g in enumerate(weeks, 1):
        pts = chip_planner.project_gw_points(out, g, int(next_gw))
        out[f"proj_gw{g}"] = (pts * fpl_model_v2.HORIZON_SCALE.get(k, 1.0)).round(2)
    out["proj_total"] = out[[f"proj_gw{g}" for g in weeks]].sum(axis=1).round(2)
    return out


def run_pipeline() -> dict:
    print(f"[{_iso_now()}] Pipeline start")
    pipeline_warnings: list[str] = []
    pipeline_status = "ready"

    bootstrap = fetch_bootstrap()
    fixtures_df = fetch_fixtures()
    current_gw = fetch_current_gw(bootstrap)
    print(f"Current GW: {current_gw}")
    # What these projections are made from (prices, status, fixtures played): later runs redo them when it changes
    try:
        inputs = projection_inputs.fingerprint(bootstrap.get("elements", []), fixtures_df)
    except (KeyError, TypeError, ValueError) as exc:     # recorded as an error: later runs' time rules decide
        inputs = {"error": f"{type(exc).__name__}: {exc}"}
        pipeline_warnings.append(f"No fingerprint of the projections' inputs: {exc}")

    history_df = build_player_history_df(bootstrap, refresh=False, fixtures_df=fixtures_df, warnings=pipeline_warnings)
    print(f"History rows: {len(history_df)}")

    models = train_models(history_df)
    all_player_ids = [int(p.get("id", 0)) for p in bootstrap.get("elements", []) if p.get("id")]
    pred_df = build_current_features(
        bootstrap=bootstrap,
        fixtures_df=fixtures_df,
        history_df=history_df,
        models=models,
        current_gw=current_gw,
        my_player_ids=all_player_ids,
    )

    try:
        pred_df = compute_expected_pts(pred_df)
    except Exception as exc:
        pipeline_status = "degraded"
        pipeline_warnings.append(f"Expected points computation failed: {exc}")
        print(f"[{_iso_now()}] Warning: {pipeline_warnings[-1]}")
    # Price model paused: it predicted -0.1 for almost every player and the app hides it (QA B3)
    # until Phase 3's Price watch replaces it.

    # Model v2: per-position next-GW predictor + 8-week per-fixture projections.
    # On any failure the old model's values stay in place and the run is marked degraded.
    v2_info = {"status": "not run"}
    odds_record = None
    fixture_details = None
    try:
        next_gw = int(current_gw) + 1
        prior_season = fpl_model_v2.prior_season_for(bootstrap)
        prior_dir = fpl_model_v2.fetch_prior(prior_season, PRIOR_CACHE_DIR / f"vaastav_{prior_season}")
        proj, info = fpl_model_v2.project_live(
            bootstrap, fixtures_df, history_df, next_gw, prior_dir,
            odds_api_key=os.environ.get("ODDS_API_KEY") or None, odds_saved=_read_json(ODDS_JSON),
        )
        ppg90 = fpl_model_v2.ppg90_live(history_df, bootstrap)
        pred_df = fpl_model_v2.apply_next_gw_mix(pred_df, proj, ppg90, next_gw)
        odds_record = info.pop("odds_record", None)
        fixture_details = info.pop("fixture_details", None)     # its own file, not the meta
        v2_info = {"status": "ok", "prior_season": prior_season, **info,
                   "players_with_v2": int(pred_df["xpts_v2"].notna().sum())}
        print(f"[{_iso_now()}] Model v2: {v2_info}")
    except Exception as exc:
        pipeline_status = "degraded"
        v2_info = {"status": f"failed: {exc}"}
        pipeline_warnings.append(f"Model v2 unavailable, old model used: {exc}")
        print(f"[{_iso_now()}] Warning: {pipeline_warnings[-1]}")
        traceback.print_exc()

    # Weekly accuracy tracking: score finished GWs, then keep this run's projections for the next GW.
    tracking_info = {}
    try:
        moved = tracking.migrate_legacy_snapshots(bootstrap)
        if moved:
            tracking_info["moved_snapshots"] = moved
        tracking_info["scored_gws"] = tracking.score_finished(history_df, bootstrap)
        snap = tracking.save_snapshot(pred_df, bootstrap, int(current_gw) + 1)
        tracking_info["snapshot"] = snap.name if snap else None
        flags = tracking.flagged_positions(
            pd.read_csv(tracking.TRACKING_CSV) if tracking.TRACKING_CSV.exists() else None)
        tracking_info["flagged_positions"] = flags
        print(f"[{_iso_now()}] Tracking: {tracking_info}")
    except Exception as exc:
        tracking_info = {"error": str(exc)}
        pipeline_warnings.append(f"Accuracy tracking failed: {exc}")
        print(f"[{_iso_now()}] Warning: {pipeline_warnings[-1]}")

    custom_diff = build_custom_difficulty(history_df, bootstrap)
    team_form_map = build_team_form(history_df, bootstrap)

    fixture_run_df = build_fixture_run(
        bootstrap=bootstrap,
        fixtures_df=fixtures_df,
        current_gw=current_gw,
        custom_difficulty=custom_diff,
        gw_lookahead=FIXTURE_LOOKAHEAD,
    )
    enriched_df = build_player_fixture_scores(
        pred_df=pred_df,
        fixture_run_df=fixture_run_df,
        current_gw=current_gw,
        team_form_map=team_form_map,
        gw_lookahead=FIXTURE_LOOKAHEAD,
    )

    if v2_info.get("status") != "ok":
        enriched_df = fill_backup_weeks(enriched_df, int(current_gw) + 1)
        v2_info["weekly_fallback"] = "backup next-GW points scaled by fixtures and difficulty"
        print(f"[{_iso_now()}] Weekly projections filled from the backup model")
    enriched_df = add_short_names(enriched_df, bootstrap)

    print(f"Predictions rows: {len(pred_df)}")
    print(f"Fixture scores rows: {len(enriched_df)}")
    return {
        "bootstrap": bootstrap,
        "current_gw": int(current_gw),
        "history_df": history_df,
        "models": models,
        "pred_df": pred_df,
        "enriched_df": enriched_df,
        "pipeline_status": pipeline_status,
        "pipeline_warnings": pipeline_warnings,
        "model_v2": v2_info,
        "tracking": tracking_info,
        "team_difficulty": custom_diff,
        "inputs": inputs,
        "odds_record": odds_record if v2_info.get("status") == "ok" else None,
        "fixture_details": fixture_details if v2_info.get("status") == "ok" else None,
    }


def details_note(rows: int, players: int, left_out: int, file_bytes: int) -> dict:
    """pipeline_meta.json's note on data/fixture_details.csv: the rows and players written, the file's size, and
    whether its size cap left anyone out (capped_csv)."""
    return {"rows": int(rows), "players": int(players), "bytes": int(file_bytes), "cap_bytes": FIXTURE_DETAILS_MAX_BYTES,
            "capped": left_out > 0, "players_left_out": int(left_out), "at": _iso_now()}


def photos_note(status: dict) -> dict:
    """pipeline_meta.json's note on the photo check (photos.refresh's answer): photos checked this run and whether
    it was the full daily check (and when the last one was), and the photos and logos that load."""
    return {"photos_checked": int(status.get("checked_now", 0)), "full_check": bool(status.get("full_now")),
            "last_full_check": status.get("full_check"), "photos_loaded": len(status.get("photos_ok", [])),
            "photos_missing": len(status.get("photos_missing", [])), "logos_loaded": len(status.get("badges_ok", [])),
            "at": _iso_now()}


def carry_notes(meta: dict, old: dict) -> dict:
    """The meta with the last run's notes (CARRIED_META_KEYS) where this run has none."""
    return {**meta, **{k: old[k] for k in CARRIED_META_KEYS if k not in meta and k in old}}


def capped_csv(df: pd.DataFrame, max_bytes: int, score_col: str = "xpts") -> tuple[str, int]:
    """The table as CSV text of at most max_bytes: when it's over, the players with the fewest expected points over
    its weeks are left out until it fits. (text, players left out)."""
    text = df.to_csv(index=False)
    if len(text.encode("utf-8")) <= max_bytes or df.empty:
        return text, 0
    order = df.groupby("player_id")[score_col].sum().sort_values(ascending=False).index.tolist()
    lo, hi = 0, len(order)           # the most players (best first) whose rows fit
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(df[df["player_id"].isin(order[:mid])].to_csv(index=False).encode("utf-8")) <= max_bytes:
            lo = mid
        else:
            hi = mid - 1
    return df[df["player_id"].isin(order[:lo])].to_csv(index=False), len(order) - lo


def price_change_values(bootstrap: dict) -> dict[int, dict]:
    """{player_id: FPL's price fields}: cost (tenths of £M), progress towards a price change in whole
    percent (FPL changes the price at +/-100; whole points keep the file small), FPL's likelihood of a
    change on each of the next 3 nights (l0 tonight) and locked (1 while a change can't happen)."""
    out = {}
    for e in bootstrap.get("elements", []) or []:
        proj = {int(p.get("offset", i)): p for i, p in enumerate(e.get("price_change_projections") or [])}
        pct = e.get("price_change_percent")
        row = {"cost": int(e.get("now_cost") or 0),
               "pct": int(round(float(pct))) if pct not in (None, "") else "",
               "locked": 1 if e.get("price_change_locked_until") else 0}
        for k in range(3):
            lk = (proj.get(k) or {}).get("likelihood")
            row[f"l{k}"] = int(lk) if lk is not None else ""
        out[int(e["id"])] = row
    return out


def append_price_changes(bootstrap: dict, path: Path | None = None, now: datetime | None = None) -> int:
    """Append this run's price fields to path: one row per player whose values changed since his
    last row, holding only the changed values (blank = unchanged; a player's first row has them all).
    run is the UTC time, YYMMDDHHMM. Read it with groupby('player_id').ffill(). Returns rows written."""
    path = Path(path or PRICE_CHANGES_CSV)
    current = price_change_values(bootstrap)
    last: dict[int, dict] = {}
    if path.exists():
        old = pd.read_csv(path)
        last = old.groupby("player_id")[PRICE_FIELDS].last().to_dict("index")   # last non-blank per field
    run = (now or datetime.now(timezone.utc)).strftime("%y%m%d%H%M")
    lines = []
    for pid, vals in sorted(current.items()):
        prev = last.get(pid, {})
        changed = {}
        for f in PRICE_FIELDS:
            v, p = vals[f], prev.get(f)
            if v != "" and (p is None or pd.isna(p) or int(p) != int(v)):
                changed[f] = v
        if changed:
            lines.append(",".join([run, str(pid)] + [str(changed.get(f, "")) for f in PRICE_FIELDS]))
    if lines:
        new_file = not path.exists()
        with open(path, "a", encoding="utf-8", newline="") as fh:
            if new_file:
                fh.write(",".join(["run", "player_id"] + PRICE_FIELDS) + "\n")
            fh.write("\n".join(lines) + "\n")
    return len(lines)


def save_outputs(pipeline: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    enriched_df: pd.DataFrame = pipeline["enriched_df"]
    models: dict = pipeline["models"]

    enriched_df.to_csv(FIXTURE_SCORES_CSV, index=False)
    # Each team's defence (what attackers face) and attack (what GK/DEF face), home and away, 1-5:
    # the Fixture Planner rates any GW with phase 2's fixture_difficulty.
    TEAM_DIFFICULTY_JSON.write_text(json.dumps({
        "generated_at": _iso_now(),
        "teams": {str(k): v for k, v in (pipeline.get("team_difficulty") or {}).items()},
    }, indent=1), encoding="utf-8")
    _build_model_metrics_df(models).to_csv(MODEL_METRICS_CSV, index=False)

    # model_metrics.json: the old model's per-position metrics (monitoring)
    try:
        positions_payload = {}
        for pos, info in (models or {}).items():
            if not isinstance(info, dict):
                continue
            positions_payload[pos] = {
                "rmse":              _safe_float(info.get("rmse")),
                "r2":                _safe_float(info.get("r2")),
                "cv_rmse":           _safe_float(info.get("cv_rmse")),
                "cv_r2":             _safe_float(info.get("cv_r2")),
                "naive_baseline_rmse": _safe_float(info.get("naive_baseline_rmse")),
                "beats_baseline":    bool(info.get("beats_baseline")) if info.get("beats_baseline") is not None else None,
                # cv_degraded added in Phase 1 v5.1 — True when CV R² < 0.
                "cv_degraded":       bool(info.get("cv_degraded", False)),
                "train_size":        int(info["train_size"]) if info.get("train_size") is not None else None,
                "test_size":         int(info["test_size"]) if info.get("test_size") is not None else None,
            }
        _metrics_payload = {
            "generated_at": _iso_now(),
            "positions": positions_payload,
        }
        MODEL_METRICS_JSON.write_text(
            json.dumps(_metrics_payload, indent=2), encoding="utf-8"
        )
        print(f"[{_iso_now()}] Wrote {MODEL_METRICS_JSON}")
    except Exception as _e:
        print(f"[{_iso_now()}] Warning: could not write model_metrics.json: {_e}")

    meta = {
        "generated_at": _iso_now(),
        "pipeline_version": PIPELINE_VERSION,
        "status": str(pipeline.get("pipeline_status", "ready")),
        "warnings": list(pipeline.get("pipeline_warnings", []) or []),
        "current_gw": pipeline["current_gw"],
        "model_v2": pipeline.get("model_v2", {}),
        "tracking": pipeline.get("tracking", {}),
        "row_count_fixture_scores": int(len(enriched_df)),
        "row_count_history": int(len(pipeline["history_df"])),
        projection_inputs.INPUTS_META_KEY: pipeline.get("inputs") or {"error": "not recorded"},
    }
    details = pipeline.get("fixture_details")
    if details is not None and not details.empty:    # for Why this captain and the player page (display only)
        text, left_out = capped_csv(details, FIXTURE_DETAILS_MAX_BYTES)
        FIXTURE_DETAILS_CSV.write_text(text, encoding="utf-8")
        meta[DETAILS_META_KEY] = details_note(len(text.splitlines()) - 1, details["player_id"].nunique() - left_out,
                                              left_out, FIXTURE_DETAILS_CSV.stat().st_size)
        print(f"[{_iso_now()}] Fixture details: {len(text.encode('utf-8')) // 1024} KB"
              + (f", {left_out} players with the fewest points left out to stay under the cap" if left_out else ""))
    try:    # history for a later Price watch backtest: never worth failing the run for
        n = append_price_changes(pipeline.get("bootstrap") or {})
        print(f"[{_iso_now()}] Price changes: {n} players' values changed")
    except Exception as _e:
        print(f"[{_iso_now()}] Warning: could not append to {PRICE_CHANGES_CSV.name}: {_e}")
    try:    # which photos and logos load (each player once a day, new ones every run): pages show only those
        status = photos.refresh(pipeline.get("bootstrap") or {}, PHOTOS_JSON, datetime.now(timezone.utc))
        meta[PHOTOS_META_KEY] = photos_note(status)
        print(f"[{_iso_now()}] Photos: {len(status['photos_ok'])} load, {len(status['photos_missing'])} don't; "
              f"logos: {len(status['badges_ok'])} load")
    except (OSError, ValueError, KeyError, TypeError) as _e:
        print(f"[{_iso_now()}] Warning: could not check the photos ({type(_e).__name__}: {_e}); the last file stays")
    # the notes this run has none of (the top 1,000's step runs after this; a failed photo check; no details):
    # the last run's stay
    meta = carry_notes(meta, _read_meta() or {})
    PIPELINE_META_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if pipeline.get("odds_record") is not None:       # kept for the next run's 6-hour rule and the AI Analyst
        ODDS_JSON.write_text(json.dumps(pipeline["odds_record"], indent=1), encoding="utf-8")
    print(f"[{_iso_now()}] Wrote outputs to {DATA_DIR}")


KEEP_GOOD_DATA_HOURS = 24   # a failed v2 run doesn't overwrite v2 data younger than this


def keep_previous_data(v2_status: str, old_meta: dict | None, now: datetime | None = None) -> tuple[bool, str]:
    """True when model v2 failed this run but data/ holds a successful v2 run under
    KEEP_GOOD_DATA_HOURS old: the backup model's files (no 8-week projections, no start chances)
    shouldn't replace it. After that, backup data beats no update."""
    if str(v2_status) == "ok" or not isinstance(old_meta, dict):
        return False, ""
    if str((old_meta.get("model_v2") or {}).get("status", "")) != "ok":
        return False, ""
    try:
        made = datetime.fromisoformat(str(old_meta.get("generated_at")).replace("Z", "+00:00"))
    except ValueError:
        return False, ""
    if made.tzinfo is None:
        made = made.replace(tzinfo=timezone.utc)
    age_h = ((now or datetime.now(timezone.utc)) - made).total_seconds() / 3600.0
    if age_h < KEEP_GOOD_DATA_HOURS:
        return True, f"model v2 failed; keeping the v2 data from {age_h:.1f} h ago"
    return False, ""


UPDATING_NOTICE = "FPL is updating; the next hourly run will retry."


def fpl_is_updating(exc: BaseException) -> bool:
    """FPL answers HTTP 503 ('The game is being updated') for an hour or two after each deadline."""
    resp = getattr(exc, "response", None)
    if getattr(resp, "status_code", None) == 503:
        return True
    return "being updated" in (str(exc) + str(getattr(resp, "text", "") or "")).lower()


def _stopped_by_fpl_update(exc: BaseException) -> bool:
    """The run failed because FPL is updating: a 503 itself, or too many player fetches failed
    (each one's error is swallowed) while bootstrap-static answers 503 right now."""
    if fpl_is_updating(exc):
        return True
    if isinstance(exc, HistoryFetchError):
        try:
            fetch_bootstrap()
        except Exception as probe:
            print(f"FPL checked after the failed fetches: {type(probe).__name__}: {probe}")
            return fpl_is_updating(probe)
    return False


def _read_json(path: Path) -> dict | None:
    """A data file's JSON, or None when it's missing or unreadable."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _read_meta() -> dict | None:
    return _read_json(PIPELINE_META_JSON)


def main() -> int:
    try:
        old_meta = _read_meta()
        pipeline = run_pipeline()
        keep, why = keep_previous_data((pipeline.get("model_v2") or {}).get("status", ""), old_meta)
        if keep:
            print(f"[{_iso_now()}] Precompute stopped: {why}. Nothing written.")
            for warning in list(pipeline.get("pipeline_warnings", []) or []):
                print(f"[{_iso_now()}] Reason: {warning}")
            return 1
        save_outputs(pipeline)
        if str(pipeline.get("pipeline_status", "ready")) == "degraded":
            print(f"[{_iso_now()}] Precompute complete (degraded)")
            for warning in list(pipeline.get("pipeline_warnings", []) or []):
                print(f"[{_iso_now()}] Degraded reason: {warning}")
        else:
            print(f"[{_iso_now()}] Precompute complete")
        return 0
    except Exception as exc:
        if _stopped_by_fpl_update(exc):
            # Not a failure: nothing is written and the next hourly run retries (no failure email).
            print(f"[{_iso_now()}] {UPDATING_NOTICE} ({exc})")
            print(f"::notice title=FPL updating::{UPDATING_NOTICE}")
            return 0
        print(f"[{_iso_now()}] Precompute failed: {exc}")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    configure_logging()
    raise SystemExit(main())
