"""Investment stage and final outputs (GRI-32). Synthetic data only; writes under tmp_path; no network."""
from __future__ import annotations

import json

import h3
import numpy as np
import pandas as pd
import pytest

import gridsight.run as run_mod
from app.data import load_site_assessment
from gridsight.agent.investment import (
    PLANNING_MODEL_VERSION,
    base_load_alerts,
    infeasible_alerts,
    plan_investment,
    planning_forecast,
    relabel_to_h3,
)
from gridsight.agent.outputs import write_investment_report, write_site_assessment
from gridsight.contracts.schemas import ContractError, validate
from gridsight.run import run
from gridsight.synthetic.generate import generate

TS = pd.date_range("2025-06-12", periods=24, freq="h", tz="UTC")
PLANNING_FILES = ["alerts.json", "decision_log.json", "forecast.csv", "investment_report.md", "report.md",
                  "review_queue.json", "run_meta.json", "schedule.csv", "site_assessment.parquet"]


def _read(tmp, name):
    return json.loads((tmp / name).read_text())


def _cells_and_zones(n_cells=6, rated_kva=None):
    d = generate(seed=3, n_cells=n_cells)
    zones = d["grid_zones"].copy()
    if rated_kva is not None:
        zones["rated_kva"] = rated_kva
    return d["cells"], zones


def _valid_h3_cells(n):
    disk = sorted(h3.grid_disk(h3.latlng_to_cell(44.4268, 26.1025, 8), 2))
    return disk[:n]


# --- planning forecast -----------------------------------------------------------------

def test_planning_forecast_is_hourly_per_cell_and_flagged_as_fallback():
    cells, _ = _cells_and_zones(n_cells=3)
    cells = cells.assign(h3_id=_valid_h3_cells(3))
    fc = planning_forecast(cells, TS)
    assert len(fc) == 3 * 24
    assert fc.is_fallback.all() and (fc.model_version == PLANNING_MODEL_VERSION).all()
    cell = cells.iloc[0]
    p50 = fc[fc.entity_id == cell.h3_id].p50
    assert np.allclose(p50, cell.label_kwh / 8760.0)
    validate("forecast", fc)


def test_planning_forecast_skips_cells_without_label():
    cells, _ = _cells_and_zones(n_cells=2)
    cells = cells.assign(h3_id=_valid_h3_cells(2), label_kwh=[np.nan, 50_000.0])
    fc = planning_forecast(cells, TS)
    assert set(fc.entity_id) == {cells.h3_id.iloc[1]}


def test_planning_forecast_empty_when_no_labels_is_still_contract_valid():
    cells, _ = _cells_and_zones(n_cells=2)
    cells = cells.assign(h3_id=_valid_h3_cells(2), label_kwh=np.nan)
    fc = planning_forecast(cells, TS)
    assert fc.empty
    validate("forecast", fc)


# --- relabelling ----------------------------------------------------------------------------

def test_relabel_maps_synthetic_ids_consistently_into_cells_and_zones():
    cells, zones = _cells_and_zones(n_cells=6)
    c2, z2, n = relabel_to_h3(cells, zones)
    assert n == 6
    assert all(h3.is_valid_cell(c) for c in c2.h3_id)
    assert set(z2.h3_id) == set(c2.h3_id)
    assert z2.transformer_id.tolist() == zones.transformer_id.tolist()


def test_relabel_leaves_valid_h3_input_unchanged():
    cells, zones = _cells_and_zones(n_cells=2)
    cells = cells.assign(h3_id=_valid_h3_cells(2))
    zones = zones.assign(h3_id=cells.h3_id.tolist())
    c2, z2, n = relabel_to_h3(cells, zones)
    assert n == 0 and c2 is cells and z2 is zones


# --- grid alerts ------------------------------------------------------------------------------

def test_infeasible_cells_produce_grid_violation_alert():
    cells, zones = _cells_and_zones(n_cells=6, rated_kva=60.0)
    plan = plan_investment(cells, zones, TS)
    assert (~plan.assessments.feasible).any()
    msgs = [a["message"] for a in plan.alerts]
    assert any(m.startswith("grid_violation: ") and "infeasible" in m for m in msgs)
    assert all(a["type"] == "alert" for a in plan.alerts)


def test_missing_grid_zone_is_reported_as_grid_zone_alert():
    cells, zones = _cells_and_zones(n_cells=3)
    zones = zones.iloc[1:]   # first cell has no zone
    plan = plan_investment(cells, zones, TS)
    assert any(a["message"].startswith("grid_zone_missing") for a in plan.alerts)


def test_base_load_alert_for_overloaded_transformer():
    class FakeGrid:
        transformers = pd.DataFrame(index=["T9"])

        def check(self, req):
            n = len(req)
            return pd.DataFrame({"transformer_id": ["T9"] * n, "ts": req.ts.values,
                                 "loading_pct": [120.0] * n, "min_voltage_pu": [1.0] * n,
                                 "max_voltage_pu": [1.0] * n, "headroom_kw": [0.0] * n,
                                 "overload": [True] * n, "voltage_violation": [False] * n})

    alerts = base_load_alerts(FakeGrid(), TS)
    assert len(alerts) == 1
    assert "transformer T9 base load overload at 24 of 24 steps" in alerts[0]["message"]


def test_no_base_load_alert_for_nominal_grid():
    cells, zones = _cells_and_zones(n_cells=3)
    plan = plan_investment(cells, zones, TS)
    assert not any("base load" in a["message"] for a in plan.alerts)


def test_infeasible_alerts_group_by_cell():
    rows = [dict(h3_id="c1", charger_type=t, score=1.0, score_breakdown=json.dumps(
                 {"min_headroom_kw": 5.0, "note": ""} if t != "DC50" else {"min_headroom_kw": 2.0, "note": ""}),
                 npv_eur=0.0, payback_years=np.nan, feasible=False, confidence=0.5)
            for t in ("AC22", "DC50")]
    df = pd.DataFrame(rows).astype({"score": float, "npv_eur": float, "payback_years": float,
                                    "confidence": float, "feasible": bool})
    out = infeasible_alerts(df, "2025-06-12T00:00:00+00:00")
    assert len(out) == 1 and "AC22, DC50" in out[0]["message"] and "2 kW" in out[0]["message"]


# --- portfolio ---------------------------------------------------------------------------------

def test_portfolio_selection_is_subset_of_feasible_assessments():
    cells, zones = _cells_and_zones(n_cells=6)
    plan = plan_investment(cells, zones, TS)
    validate("site_assessment", plan.assessments)
    assert len(plan.selection) > 0
    feas = plan.assessments[plan.assessments.feasible]
    merged = plan.selection.merge(feas, on=["h3_id", "charger_type"], how="left", indicator=True)
    assert (merged["_merge"] == "both").all()
    assert plan.selection.h3_id.is_unique


def test_plan_investment_respects_site_count():
    cells, zones = _cells_and_zones(n_cells=6)
    plan = plan_investment(cells, zones, TS, n_sites=1)
    assert len(plan.selection) == 1


# --- writers ------------------------------------------------------------------------------------

def test_write_site_assessment_rejects_invalid_and_writes_nothing(tmp_path):
    p = tmp_path / "site_assessment.parquet"
    with pytest.raises(ContractError):
        write_site_assessment(pd.DataFrame({"h3_id": ["x"]}), p)
    assert not p.exists()


def test_investment_report_unavailable_branch(tmp_path):
    p = tmp_path / "investment_report.md"
    write_investment_report("bucharest", "2025-06-12", None, pd.DataFrame(), p, budget_eur=1.0, n_sites=1,
                            low_confidence=0.5, unavailable="no cells")
    text = p.read_text()
    assert "Planning unavailable: no cells" in text and "SYNTHETIC" in text


def test_investment_report_lists_payback_never_and_review_status(tmp_path):
    cells, zones = _cells_and_zones(n_cells=3)
    plan = plan_investment(cells, zones, TS)
    sel = plan.selection.assign(confidence=0.2, payback_years=np.nan)
    p = tmp_path / "investment_report.md"
    write_investment_report("bucharest", "2025-06-12", plan.assessments, sel, p, budget_eur=1e6, n_sites=3,
                            low_confidence=0.5)
    text = p.read_text()
    assert "| never |" in text and "| review |" in text
    assert f"Selected sites below confidence 0.5 (human review): {len(sel)}" in text


def test_investment_report_shows_name_with_h3_and_falls_back(tmp_path):
    cells, zones = _cells_and_zones(n_cells=3)
    plan = plan_investment(cells, zones, TS)
    sel = plan.selection
    named, unnamed = sel.h3_id.iloc[0], "ffffffffffffff"
    p = tmp_path / "investment_report.md"
    write_investment_report("bucharest", "2025-06-12", plan.assessments, sel, p, budget_eur=1e6, n_sites=3,
                            low_confidence=0.5, names={named: "Titan, Sector 3", unnamed: "Nowhere"})
    text = p.read_text()
    assert f"Titan, Sector 3 ({named})" in text
    others = [h for h in sel.h3_id if h != named]
    assert all(f"| {h} |" in text for h in others)          # no name: bare H3 id
    write_investment_report("bucharest", "2025-06-12", plan.assessments, sel, p, budget_eur=1e6, n_sites=3,
                            low_confidence=0.5)
    assert f"| {named} |" in p.read_text()


# --- pipeline run -------------------------------------------------------------------------------

def test_run_writes_all_final_outputs_and_dashboard_parquet(tmp_path):
    r = run("bucharest", "2025-06-12", tmp_path)
    assert r["files"] == PLANNING_FILES
    assert "investment_report.md" in r["files"] and "site_assessment.parquet" in r["files"]
    sa = load_site_assessment(tmp_path / "site_assessment.parquet")   # what the dashboard reads
    assert len(sa) > 0
    text = (tmp_path / "investment_report.md").read_text()
    assert "## Portfolio" in text and "SYNTHETIC" in text


def test_run_site_decisions_and_relabel_alert(tmp_path):
    run("bucharest", "2025-06-12", tmp_path)
    dec = pd.read_json(tmp_path / "decision_log.json", orient="records")
    sites = dec[dec.type == "site"]
    assert len(sites) >= 1
    assert all(str(s).startswith("select ") for s in sites.action)
    alerts = _read(tmp_path, "alerts.json")
    assert any(a["message"].startswith("planning_ids_relabelled") for a in alerts)


def test_run_routes_low_confidence_selection_to_review(tmp_path, monkeypatch):
    monkeypatch.setattr(run_mod, "LOW_CONFIDENCE", 0.99)   # every selected site is below this
    run("bucharest", "2025-06-12", tmp_path)
    dec = pd.read_json(tmp_path / "decision_log.json", orient="records")
    sites = dec[dec.type == "site"]
    assert len(sites) >= 1 and (sites.status == "human_review").all()
    queue = _read(tmp_path, "review_queue.json")
    assert {q["decision_id"] for q in queue} >= set(sites.decision_id)
    msgs = [a["message"] for a in _read(tmp_path, "alerts.json")]
    assert sum(m.startswith("low_confidence_decision") for m in msgs) == len(sites)


def test_run_grid_violation_alerts_for_overloaded_zones(tmp_path):
    cells, zones = _cells_and_zones(n_cells=6, rated_kva=60.0)
    data = {**generate(seed=3, n_cells=6), "cells": cells, "grid_zones": zones}
    run("bucharest", "2025-06-12", tmp_path, data=data)
    msgs = [a["message"] for a in _read(tmp_path, "alerts.json")]
    assert any(m.startswith("grid_violation") for m in msgs)


def test_run_without_grid_inputs_still_writes_report_and_no_parquet(tmp_path):
    data = generate(seed=3, n_cells=3)
    data.pop("grid_zones")
    r = run("bucharest", "2025-06-12", tmp_path, data=data)
    assert "site_assessment.parquet" not in r["files"]
    assert "Planning unavailable: data has no cells or grid_zones" in (tmp_path / "investment_report.md").read_text()
    msgs = [a["message"] for a in _read(tmp_path, "alerts.json")]
    assert any(m.startswith("planning_unavailable") for m in msgs)
    assert {"schedule"} == set(pd.read_json(tmp_path / "decision_log.json", orient="records").type)


def test_planner_crash_is_reported_not_raised(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("planner exploded")
    monkeypatch.setattr(run_mod, "plan_investment", boom)
    r = run("bucharest", "2025-06-12", tmp_path)
    assert "site_assessment.parquet" not in r["files"]
    msgs = [a["message"] for a in _read(tmp_path, "alerts.json")]
    assert any("planning_unavailable: RuntimeError: planner exploded" in m for m in msgs)
    assert "Planning unavailable: RuntimeError: planner exploded" in (tmp_path / "investment_report.md").read_text()
