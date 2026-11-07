"""Edge-case tests for the output writers (GRI-29). Writes only under tmp_path; no network."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from gridsight.agent.outputs import write_alerts, write_report, write_schedule
from gridsight.contracts.schemas import ContractError

TS = pd.Timestamp("2025-06-12 06:00", tz="UTC")


def _schedule(power=(10.0, 12.5)):
    return pd.DataFrame({
        "hub_id": "hub0", "charger_id": "c0",
        "ts": [TS, TS + pd.Timedelta(minutes=15)], "power_kw": list(power), "binding_constraint": "none",
    })


def _decisions(statuses):
    return pd.DataFrame({"status": list(statuses)})


# --- schedule ----------------------------------------------------------------------------

def test_write_schedule_writes_csv_with_contract_columns(tmp_path):
    p = tmp_path / "schedule.csv"
    write_schedule(_schedule(), p)
    back = pd.read_csv(p)
    assert list(back.columns) == ["hub_id", "charger_id", "ts", "power_kw", "binding_constraint"]
    assert back.power_kw.tolist() == [10.0, 12.5]


def test_write_schedule_rejects_invalid_schedule_and_writes_nothing(tmp_path):
    bad = _schedule().assign(power_kw=[1.0, None])  # null power is not allowed
    p = tmp_path / "schedule.csv"
    with pytest.raises(ContractError):
        write_schedule(bad, p)
    assert not p.exists()


def test_write_schedule_rejects_naive_timestamps(tmp_path):
    bad = _schedule().assign(ts=lambda d: d.ts.dt.tz_localize(None))
    with pytest.raises(ContractError, match="ts"):
        write_schedule(bad, tmp_path / "schedule.csv")


# --- alerts ------------------------------------------------------------------------------

def test_write_alerts_round_trips_a_list_of_dicts(tmp_path):
    alerts = [{"ts": TS.isoformat(), "type": "alert", "message": "fallback"}]
    p = tmp_path / "alerts.json"
    write_alerts(alerts, p)
    assert json.loads(p.read_text()) == alerts


def test_write_alerts_stringifies_non_json_values(tmp_path):
    p = tmp_path / "alerts.json"
    write_alerts([{"ts": TS}], p)  # pd.Timestamp is not JSON serialisable; default=str covers it
    assert json.loads(p.read_text())[0]["ts"] == str(TS)


def test_write_alerts_empty_list_is_an_empty_json_array(tmp_path):
    p = tmp_path / "alerts.json"
    write_alerts([], p)
    assert json.loads(p.read_text()) == []


# --- report ------------------------------------------------------------------------------

def test_report_counts_decisions_needing_review(tmp_path):
    p = tmp_path / "report.md"
    write_report("bucharest", "2025-06-12", _decisions(["auto", "human_review", "human_review"]),
                 [{"message": "x"}], p)
    text = p.read_text()
    assert "# GridSight report: bucharest 2025-06-12" in text
    assert "Decisions: 3 (2 need human review)" in text
    assert "Alerts: 1" in text


def test_report_states_that_the_data_is_synthetic(tmp_path):
    p = tmp_path / "report.md"
    write_report("bucharest", "2025-06-12", _decisions(["auto"]), [], p)
    assert "SYNTHETIC" in p.read_text()


# --- known defect, tracked in GRI-42 -------------------------------------------------------

@pytest.mark.xfail(strict=True, reason="GRI-42: write_report fails on an empty decisions frame")
def test_report_with_no_decisions_is_written(tmp_path):
    p = tmp_path / "report.md"
    write_report("bucharest", "2025-06-12", pd.DataFrame(), [], p)
    assert "Decisions: 0 (0 need human review)" in p.read_text()
