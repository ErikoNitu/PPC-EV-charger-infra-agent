"""Edge-case tests for the pipeline entry point (GRI-29). Writes only under tmp_path; no network."""
from __future__ import annotations

import json
import sys

import pandas as pd

from gridsight.contracts.schemas import validate
from gridsight.run import main, run

FILES = ["alerts.json", "decision_log.json", "report.md", "schedule.csv"]


def test_run_creates_missing_nested_output_directory(tmp_path):
    out = tmp_path / "a" / "b" / "out"
    r = run("bucharest", "2025-06-12", out)
    assert out.is_dir()
    assert r["files"] == FILES


def test_run_output_is_deterministic_for_a_fixed_seed(tmp_path):
    run("bucharest", "2025-06-12", tmp_path / "one")
    run("bucharest", "2025-06-12", tmp_path / "two")
    for name in FILES:
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes(), name


def test_run_schedule_file_is_contract_valid(tmp_path):
    run("bucharest", "2025-06-12", tmp_path)
    sched = pd.read_csv(tmp_path / "schedule.csv")
    sched["ts"] = pd.to_datetime(sched.ts, utc=True)
    validate("schedule", sched)
    assert len(sched) == 24  # one stub charger, 24 hourly rows for the requested day


def test_run_logs_an_alert_for_the_fallback_forecast_and_flags_review(tmp_path):
    run("bucharest", "2025-06-12", tmp_path)
    dec = pd.read_json(tmp_path / "decision_log.json", orient="records")
    assert set(dec.type) == {"alert", "schedule"}
    assert dec.loc[dec.type == "alert", "status"].tolist() == ["auto"]
    report = (tmp_path / "report.md").read_text()
    assert "Decisions: 2 (1 need human review)" in report
    assert "Alerts: 1" in report
    alerts = json.loads((tmp_path / "alerts.json").read_text())
    assert alerts[0]["message"] == "forecast uses fallback baseline"


def test_run_timestamp_in_log_matches_the_requested_date(tmp_path):
    run("bucharest", "2025-06-12", tmp_path)
    dec = pd.read_json(tmp_path / "decision_log.json", orient="records")
    assert all(str(t).startswith("2025-06-12") for t in dec.ts)


def test_cli_main_prints_json_file_list(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["gridsight.run", "--city", "bucharest", "--date", "2025-06-12",
                                      "--out", str(tmp_path)])
    main()
    printed = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert printed == {"files": FILES}
