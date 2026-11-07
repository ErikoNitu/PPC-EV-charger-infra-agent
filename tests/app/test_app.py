import json
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from app import data  # noqa: E402
from app.demo_outputs import write_all  # noqa: E402
from gridsight.run import run  # noqa: E402

COMP = {"financial": 0.8, "demand": 0.5, "grid": 0.6, "access": 0.9, "competition": 1.0}
W = {"financial": 0.4, "demand": 0.25, "grid": 0.2, "access": 0.1, "competition": 0.05}
C1 = h3.latlng_to_cell(44.43, 26.10, 8)
C2 = h3.latlng_to_cell(44.45, 26.12, 8)
BAD = "notacell"
APP = Path(__file__).resolve().parents[2] / "app" / "main.py"


def _row(h3_id, ctype, score, npv, payback, feasible, note=""):
    b = {"components": COMP, "weights": W, "min_headroom_kw": 10.0, "annual_demand_kwh": 1e4}
    if note:
        b["note"] = note
    return dict(h3_id=h3_id, charger_type=ctype, score=score, score_breakdown=json.dumps(b), npv_eur=npv,
                payback_years=payback, feasible=feasible, confidence=0.8)


@pytest.fixture(autouse=True)
def _no_pipeline_outputs(tmp_path, monkeypatch):
    """Point the ops/log views at an empty directory unless a test provides outputs."""
    monkeypatch.setenv("GRIDSIGHT_OUTPUT_DIR", str(tmp_path / "no_outputs"))


@pytest.fixture
def sa(tmp_path, monkeypatch):
    df = pd.DataFrame([_row(C1, "AC22", 90.0, 5e4, 2.0, True),
                       _row(C1, "DC50", 70.0, 3e4, 4.0, True),
                       _row(C2, "AC22", 40.0, -2e3, np.nan, False, note="no_grid_zone"),
                       _row(BAD, "AC22", 50.0, 1e3, 9.0, True)])
    p = tmp_path / "site_assessment.csv"
    df.to_csv(p, index=False)
    monkeypatch.setenv("GRIDSIGHT_SITE_ASSESSMENT", str(p))
    return df, p


def _run():
    return AppTest.from_file(str(APP), default_timeout=60).run()


def _metrics(at):
    return {m.label: m.value for m in at.metric}


def test_loader_validates_and_rejects_bad_contract(sa, tmp_path):
    df, p = sa
    assert len(data.load_site_assessment(p)) == len(df)
    bad = tmp_path / "bad.csv"
    df.drop(columns="npv_eur").to_csv(bad, index=False)
    with pytest.raises(Exception):  # noqa: B017 - ContractError
        data.load_site_assessment(bad)


def test_positions_drop_non_h3_ids(sa):
    df, _ = sa
    pos = data.with_positions(df)
    assert BAD not in set(pos.h3_id)
    assert pos.lat.between(-90, 90).all()


def test_best_per_cell_and_colors(sa):
    df, _ = sa
    best = data.best_per_cell(df)
    assert best.h3_id.is_unique
    assert best[best.h3_id == C1].charger_type.iloc[0] == "AC22"
    assert data.score_color(10, 0, 100, False)[:3] == [140, 140, 140]
    assert data.score_color(100, 0, 100, True)[1] > data.score_color(0, 0, 100, True)[1]


def test_app_renders_map_and_investment(sa):
    at = _run()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Map", "Investment", "Operations", "Agent log"]
    m = _metrics(at)
    assert m["Score"] == "90.0" and m["Payback"] == "2.0 y" and m["Feasible (grid)"] == "yes"
    at.radio(key="ctype").set_value("DC50").run()
    assert _metrics(at)["Payback"] == "4.0 y"


def test_app_shows_infeasible_and_never_payback(sa):
    at = _run()
    at.selectbox(key="cell").set_value(C2).run()
    m = _metrics(at)
    assert m["Payback"] == "never" and m["Feasible (grid)"] == "NO"
    assert any("grid check" in e.value for e in at.error)


def test_app_filter_feasible_only(sa):
    at = _run()
    assert C2 in at.selectbox(key="cell").options
    at.sidebar.checkbox[0].set_value(True).run()
    assert C2 not in at.selectbox(key="cell").options


def test_app_missing_file_shows_message(monkeypatch, tmp_path):
    monkeypatch.setenv("GRIDSIGHT_SITE_ASSESSMENT", str(tmp_path / "nope.parquet"))
    at = _run()
    assert not at.exception
    assert at.error and "make app" in at.error[0].value


SCHEDULE = """hub_id,charger_id,ts,power_kw,binding_constraint
hub0,c0,2025-06-12 00:00:00+00:00,0.0,none
hub0,c0,2025-06-12 01:00:00+00:00,22.0,transformer
hub0,c0,2025-06-12 02:00:00+00:00,22.0,transformer
hub0,c1,2025-06-12 01:00:00+00:00,11.0,departure
"""
GRID = """transformer_id,ts,loading_pct,min_voltage_pu,max_voltage_pu,headroom_kw,overload,voltage_violation
T0,2025-06-12 00:00:00+00:00,40.0,0.99,0.99,120.0,False,False
T0,2025-06-12 01:00:00+00:00,104.0,0.97,0.97,-4.0,True,False
T1,2025-06-12 01:00:00+00:00,60.0,0.98,0.98,80.0,False,True
"""


def _frames(at):
    return [d.value for d in at.dataframe]


@pytest.fixture
def ops_dir(tmp_path, monkeypatch):
    d = tmp_path / "ops"
    d.mkdir()
    (d / "schedule.csv").write_text(SCHEDULE)
    (d / "grid_check_result.csv").write_text(GRID)
    monkeypatch.setenv("GRIDSIGHT_OUTPUT_DIR", str(d))
    return d


@pytest.fixture
def log_dir(tmp_path, monkeypatch):
    d = tmp_path / "log"
    run("bucharest", "2025-06-12", d)  # real pipeline on synthetic data: decision log + review queue
    monkeypatch.setenv("GRIDSIGHT_OUTPUT_DIR", str(d))
    return d


def test_operations_renders_schedule_grid_and_constraints(sa, ops_dir):
    at = _run()
    assert not at.exception
    m = _metrics(at)
    assert m["Schedule steps"] == "4" and m["Chargers"] == "2" and m["Peak commanded power"] == "22.0 kW"
    frames = _frames(at)
    bc = next(f for f in frames if "binding_constraint" in f.columns and "steps" in f.columns)
    assert dict(zip(bc.binding_constraint, bc.steps)) == {"transformer": 2, "none": 1, "departure": 1}
    per = next(f for f in frames if "peak_loading_pct" in f.columns)
    assert per.set_index("transformer_id").loc["T0", "overload_steps"] == 1
    assert any("Overload in at least one step" in e.value for e in at.error)
    assert any("Voltage violation" in e.value for e in at.error)


def test_operations_missing_files_shows_message(sa):
    at = _run()
    assert not at.exception
    msgs = [i.value for i in at.info]
    assert any("schedule.csv" in m and "make app" in m for m in msgs)
    assert any("grid_check_result.csv" in m for m in msgs)


def test_operations_contract_violation_is_an_error_not_a_crash(sa, ops_dir):
    (ops_dir / "schedule.csv").write_text(SCHEDULE.replace("power_kw", "kw"))
    at = _run()
    assert not at.exception
    assert any("Could not load" in e.value for e in at.error)


def test_agent_log_shows_decisions_and_review_queue(sa, log_dir):
    at = _run()
    assert not at.exception
    m = _metrics(at)
    # Decisions = schedule decisions (3) + one `site` decision per portfolio pick (GRI-32).
    recs = json.loads((log_dir / "decision_log.json").read_text())
    assert m["Review queue"] == "3" and m["Decisions"] == str(len(recs)) and len(recs) > 3
    assert sum(r["type"] == "schedule" for r in recs) == 3
    queue = next(f for f in _frames(at) if "reasons" in f.columns)
    assert len(queue) == 3
    assert set(queue.reasons) == {"fallback forecast used"}
    assert queue.action.str.contains("stub schedule").all()
    sel = at.selectbox(key="explain_id")
    # The explain selector lists every decision record, not only the review queue.
    assert set(sel.options) == {r["decision_id"] for r in recs}
    at.selectbox(key="explain_id").set_value("d0001").run()
    assert not at.exception


def test_agent_log_missing_files_shows_message(sa):
    at = _run()
    assert not at.exception
    assert any("decision_log.json" in i.value and "make app" in i.value for i in at.info)


def test_agent_log_empty_queue_is_reported(sa, tmp_path, monkeypatch):
    d = tmp_path / "empty_queue"
    d.mkdir()
    (d / "decision_log.json").write_text("[]")
    (d / "review_queue.json").write_text("[]")
    monkeypatch.setenv("GRIDSIGHT_OUTPUT_DIR", str(d))
    at = _run()
    assert not at.exception
    assert any("review queue is empty" in s.value for s in at.success)
    assert any("no records" in i.value for i in at.info)


def test_demo_outputs_cover_ops_and_log_views(tmp_path, monkeypatch):
    site = tmp_path / "outputs" / "site_assessment.parquet"
    names = write_all(site, n_cells=2)  # small synthetic set keeps the test quick
    assert {"site_assessment.parquet", "schedule.csv", "grid_check_result.csv", "decision_log.json",
            "review_queue.json"} <= set(names)
    out = site.parent
    assert len(data.load_schedule(out)) == 24
    assert len(data.load_grid_check(out)) > 0
    assert len(data.load_decision_log(out)) > 0
    monkeypatch.setenv("GRIDSIGHT_OUTPUT_DIR", str(out))
    monkeypatch.setenv("GRIDSIGHT_SITE_ASSESSMENT", str(site))
    at = _run()
    assert not at.exception
    assert not at.error


def test_operations_view_compares_lp_with_uncontrolled(sa, tmp_path, monkeypatch):
    """GRI-49: real-data runs write ops_kpis.csv; the Operations tab shows LP vs uncontrolled."""
    out = tmp_path / "ops_out"
    run("bucharest", "2025-06-12", out)
    pd.DataFrame({"energy_delivered_kwh": [100.0, 100.0], "requests_fully_met_share": [1.0, 1.0],
                  "energy_cost_eur": [12.0, 10.5], "peak_demand_kw": [50.0, 40.0],
                  "transformer_overload_hours": [1.5, 0.0], "voltage_violation_hours": [0.0, 0.0],
                  "max_loading_pct": [104.0, 95.0], "pv_self_consumption_share": [0.8, 0.9]},
                 index=pd.Index(["uncontrolled", "lp_p90"], name="controller")).to_csv(out / "ops_kpis.csv")
    monkeypatch.setenv("GRIDSIGHT_OUTPUT_DIR", str(out))
    at = _run()
    assert not at.exception
    m = _metrics(at)
    assert m["Energy cost"] == "EUR 10.50" and m["Overload hours"] == "0"
