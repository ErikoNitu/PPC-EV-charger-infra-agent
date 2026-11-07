"""Edge-case tests for the pipeline entry point (GRI-29). Writes only under tmp_path; no network."""
from __future__ import annotations

import json
import sys

import pandas as pd
import pytest

from gridsight.contracts.schemas import validate
from gridsight.run import main, run

# Output files written by gridsight.run.run (A2 added review_queue.json; A3 added the investment report and
# site_assessment.parquet for the dashboard).
FILES = ["alerts.json", "decision_log.json", "forecast.csv", "investment_report.md", "report.md", "review_queue.json", "run_meta.json",
         "schedule.csv", "site_assessment.parquet"]


def test_run_creates_missing_nested_output_directory(tmp_path):
    out = tmp_path / "a" / "b" / "out"
    r = run("bucharest", "2025-06-12", out)
    assert out.is_dir()
    assert r["files"] == FILES


def test_run_output_is_deterministic_for_a_fixed_seed(tmp_path):
    run("bucharest", "2025-06-12", tmp_path / "one")
    run("bucharest", "2025-06-12", tmp_path / "two")
    for name in FILES:
        if name == "run_meta.json":   # wall-clock timings differ by design; everything else must match
            continue
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes(), name
    strip = lambda m: {k: v for k, v in m.items() if k not in ("started", "finished", "seconds_total")} | {  # noqa: E731
        "stages": [{k: v for k, v in s.items() if k != "seconds"} for s in m["stages"]]}
    one, two = (json.loads((tmp_path / d / "run_meta.json").read_text()) for d in ("one", "two"))
    assert strip(one) == strip(two)


def test_run_schedule_file_is_contract_valid(tmp_path):
    run("bucharest", "2025-06-12", tmp_path)
    sched = pd.read_csv(tmp_path / "schedule.csv")
    sched["ts"] = pd.to_datetime(sched.ts, utc=True)
    validate("schedule", sched)
    assert len(sched) == 24  # one stub charger, 24 hourly rows for the requested day


def test_run_routes_fallback_forecast_to_alerts_and_review_queue(tmp_path):
    # A2 routing: a nominal run records schedule decisions, plus one `site` decision per portfolio pick (A3).
    # The fallback is reported in alerts.json and in the review reasons of the schedule decisions (and the
    # review queue), not as an `alert` decision. A decision-level `alert` is recorded only for degraded runs.
    run("bucharest", "2025-06-12", tmp_path)
    dec = pd.read_json(tmp_path / "decision_log.json", orient="records")
    assert set(dec.type) == {"schedule", "site"}
    report = (tmp_path / "report.md").read_text()
    n_review = int((dec.status == "human_review").sum())
    assert f"Decisions: {len(dec)} ({n_review} need human review)" in report
    alerts = json.loads((tmp_path / "alerts.json").read_text())
    assert any(a["message"] == "forecast uses fallback baseline" for a in alerts)
    assert f"Alerts: {len(alerts)}" in report
    queue = json.loads((tmp_path / "review_queue.json").read_text())
    assert queue and all(q["decision_id"] in set(dec.decision_id) for q in queue)
    assert any("fallback forecast used" in q["reasons"] for q in queue)


def test_run_timestamp_in_log_matches_the_requested_date(tmp_path):
    run("bucharest", "2025-06-12", tmp_path)
    dec = pd.read_json(tmp_path / "decision_log.json", orient="records")
    assert all(str(t).startswith("2025-06-12") for t in dec.ts)


def test_cli_main_prints_json_file_list(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["gridsight.run", "--city", "bucharest", "--date", "2025-06-12",
                                      "--out", str(tmp_path)])
    main()
    printed = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert set(printed) == {"files", "review_entries", "n_alerts"}
    assert printed["files"] == FILES
    assert printed["review_entries"] == len(json.loads((tmp_path / "review_queue.json").read_text()))
    assert printed["n_alerts"] == len(json.loads((tmp_path / "alerts.json").read_text()))


def test_failed_report_write_preserves_previous_run(tmp_path, monkeypatch):
    import gridsight.run as pipeline

    old = {"schedule.csv": "previous schedule", "site_assessment.parquet": "previous plan",
           "run_meta.json": '{"started": "previous"}'}
    for name, content in old.items():
        (tmp_path / name).write_text(content)

    def fail(*args, **kwargs):
        raise OSError("disk failure")

    monkeypatch.setattr(pipeline, "write_investment_report", fail)
    with pytest.raises(OSError, match="disk failure"):
        run("bucharest", "2025-06-12", tmp_path, data={})
    assert {p.name: p.read_text() for p in tmp_path.iterdir()} == old


def test_degraded_rerun_removes_stale_results_but_preserves_audit_and_models(tmp_path):
    for name in ("site_assessment.parquet", "ops_kpis.csv", "grid_check_result.parquet", "stations.parquet", "cell_names.csv"):
        (tmp_path / name).write_text("old run")
    (tmp_path / "human_actions.json").write_text('[{"action": "accepted"}]')
    model = tmp_path / "model_a" / "model"
    model.mkdir(parents=True)
    (model / "model_meta.json").write_text("saved model")
    run("bucharest", "2025-06-12", tmp_path, data={})
    assert not (tmp_path / "site_assessment.parquet").exists()
    assert not (tmp_path / "ops_kpis.csv").exists()
    assert not (tmp_path / "grid_check_result.parquet").exists()
    assert not (tmp_path / "stations.parquet").exists()
    assert not (tmp_path / "cell_names.csv").exists()
    assert json.loads((tmp_path / "human_actions.json").read_text()) == [{"action": "accepted"}]
    assert (model / "model_meta.json").read_text() == "saved model"
