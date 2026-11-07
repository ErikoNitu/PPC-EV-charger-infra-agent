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


def _html(at) -> str:
    """All markdown/HTML text the page rendered (cards, KPIs and tables are HTML in st.markdown)."""
    return "\n".join(m.value for m in at.markdown)


def _cells(at):
    """Raw h3 ids behind the candidate selector (AppTest returns the format_func labels)."""
    from app.views import cell_name
    labels = at.selectbox(key="cell").options
    return {c for c in (C1, C2, BAD) if any(cell_name(c) in o for o in labels)}


def _page(at, name):
    at.radio(key="nav").set_value(name).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_app_renders_map_with_candidate_detail(sa):
    at = _run()
    assert not at.exception
    assert at.radio(key="nav").options == ["Map", "Investment", "Operations", "Agent log"]
    page = _html(at)
    assert "Where to build next" in page and "composite score" in page
    assert "0.90" in page and "2.0 years" in page and "Feasible" in page          # C1 best type AC22, score 90
    assert any(BAD in w.value for w in at.warning)                                  # non-H3 id reported, not mapped
    assert _cells(at) == {C1, C2}


def test_app_shows_infeasible_and_never_payback(sa):
    at = _run()
    at.selectbox(key="cell").set_value(C2).run()
    page = _html(at)
    assert "Needs grid reinforcement" in page and "never" in page


def test_app_filter_feasible_only(sa):
    at = _run()
    assert C2 in _cells(at)
    at.checkbox(key="map_feasible").set_value(True).run()
    assert _cells(at) == {C1}


def test_app_missing_file_shows_message(monkeypatch, tmp_path):
    monkeypatch.setenv("GRIDSIGHT_SITE_ASSESSMENT", str(tmp_path / "nope.parquet"))
    at = _run()
    assert not at.exception
    assert at.error and "make app" in at.error[0].value


def test_investment_resolves_portfolio_live(sa):
    at = _page(_run(), "Investment")
    page = _html(at)
    assert "Investment plan" in page and "Sites selected" in page and "Why the portfolio differs from greedy" in page
    at.selectbox(key="max_sites").set_value(1).run()
    assert "max 1" in _html(at)
    at.number_input(key="capex_AC22").set_value(1e9).run()                        # absurd capex: AC22 never pays back
    assert not at.exception
    assert "never" in _html(at)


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
    run("bucharest", "2025-06-12", d)  # real pipeline on synthetic data: decision log + review queue + run_meta
    monkeypatch.setenv("GRIDSIGHT_OUTPUT_DIR", str(d))
    return d


def test_operations_fallback_renders_schedule_grid_and_constraints(sa, ops_dir):
    at = _page(_run(), "Operations")
    page = _html(at)
    assert "Schedule steps" in page and "22.0 kW" in page
    frames = _frames(at)
    bc = next(f for f in frames if "binding_constraint" in f.columns and "steps" in f.columns)
    assert dict(zip(bc.binding_constraint, bc.steps)) == {"transformer": 2, "none": 1, "departure": 1}
    per = next(f for f in frames if "peak_loading_pct" in f.columns)
    assert per.set_index("transformer_id").loc["T0", "overload_steps"] == 1
    assert any("Overload in at least one step" in e.value for e in at.error)
    assert any("Voltage violation" in e.value for e in at.error)


def test_operations_missing_files_shows_message(sa):
    at = _page(_run(), "Operations")
    msgs = [i.value for i in at.info]
    assert any("schedule.csv" in m and "make app" in m for m in msgs)
    assert any("grid_check_result.csv" in m for m in msgs)


def test_operations_contract_violation_is_an_error_not_a_crash(sa, ops_dir):
    (ops_dir / "schedule.csv").write_text(SCHEDULE.replace("power_kw", "kw"))
    at = _page(_run(), "Operations")
    assert any("Could not load" in e.value for e in at.error)


def _ops_outputs(d):
    """Minimal real-run operations files: two sessions on one charger, LP vs uncontrolled."""
    steps = pd.date_range("2025-06-12", periods=96, freq="15min", tz="UTC")
    lp = np.where((steps.hour >= 9) & (steps.hour < 12), 6.6, 0.0)
    unc = np.where((steps.hour >= 8) & (steps.hour < 11), 6.6, 0.0)
    pd.DataFrame({"ts": steps, "lp_kw": lp, "uncontrolled_kw": unc, "pv_kw": 5.0, "cap_kw": 100.0,
                  "price_eur_mwh": np.where(steps.hour < 9, 150.0, 60.0), "loading_lp_pct": 40 + lp,
                  "loading_uncontrolled_pct": 40 + unc, "loading_base_pct": 40.0}).to_csv(d / "ops_timeseries.csv",
                                                                                          index=False)
    pd.DataFrame({"session_id": ["s1"], "station_id": ["PALO ALTO CA / BRYANT #1#p1"],
                  "connect_ts": ["2025-06-12 08:00:00+00:00"], "disconnect_ts": ["2025-06-12 14:00:00+00:00"],
                  "kwh_requested": [19.8], "kwh_lp": [19.8], "kwh_uncontrolled": [19.8]}).to_csv(
        d / "ops_sessions.csv", index=False)
    sched = pd.DataFrame({"hub_id": "pa_hub", "charger_id": "PALO ALTO CA / BRYANT #1#p1",
                          "ts": steps[lp > 0], "power_kw": 6.6, "binding_constraint": "price"})
    sched.to_csv(d / "schedule.csv", index=False)
    (d / "ops_meta.json").write_text(json.dumps({"hub_id": "pa_hub", "transformer_id": "T_x", "rated_kva": 400.0,
                                                "charger_kw": 6.6, "n_chargers": 1, "n_sessions": 1, "pv_kwp": 50.0}))
    pd.DataFrame({"energy_delivered_kwh": [19.8, 19.8], "requests_fully_met_share": [1.0, 1.0],
                  "energy_cost_eur": [2.5, 1.2], "peak_demand_kw": [6.6, 6.6],
                  "transformer_overload_hours": [0.0, 0.0], "voltage_violation_hours": [0.0, 0.0],
                  "max_loading_pct": [46.6, 46.6], "pv_self_consumption_share": [0.5, 0.6]},
                 index=pd.Index(["uncontrolled", "lp_p90"], name="controller")).to_csv(d / "ops_kpis.csv")


def test_operations_view_compares_lp_with_uncontrolled(sa, tmp_path, monkeypatch):
    """GRI-49: real-data runs write ops_* files; the Operations page shows KPIs, charts and why-cards."""
    out = tmp_path / "ops_out"
    out.mkdir()
    _ops_outputs(out)
    monkeypatch.setenv("GRIDSIGHT_OUTPUT_DIR", str(out))
    at = _page(_run(), "Operations")
    page = _html(at)
    assert "Smart charging" in page and "€1.20" in page and "-1.30 vs uncontrolled" in page
    assert "No overload" in page and "Charging moved to cheaper steps" in page
    at.radio(key="ops_ctrl").set_value("Uncontrolled").run()
    assert not at.exception and "€2.50" in _html(at)


def test_agent_log_shows_stages_decisions_and_review_queue(sa, log_dir):
    at = _page(_run(), "Agent log")
    page = _html(at)
    recs = json.loads((log_dir / "decision_log.json").read_text())
    assert sum(r["type"] == "schedule" for r in recs) == 3
    for stage in ("1. Perceive", "2. Estimate", "3. Operate", "4. Plan", "5. Log", "6. Act"):
        assert stage in page
    assert "Completed · 3 waiting for review" in page and "3 open" in page
    assert "fallback forecast used" in page and "stub schedule" in page
    sel = at.selectbox(key="explain_id")
    assert {o.split(" · ")[0] for o in sel.options} == {r["decision_id"] for r in recs}   # every decision, not only the review queue
    at.selectbox(key="explain_id").set_value("d0001").run()
    assert not at.exception


def test_agent_log_review_action_is_recorded(sa, log_dir):
    at = _page(_run(), "Agent log")
    at.button(key="acc_d0000").click().run()
    assert not at.exception
    actions = json.loads((log_dir / "human_actions.json").read_text())
    assert actions[-1]["subject"] == "review:d0000" and actions[-1]["action"] == "accepted"
    assert "Resolved: accepted" in _html(at) and "2 open" in _html(at)


def test_agent_log_missing_files_shows_message(sa):
    at = _page(_run(), "Agent log")
    assert any("decision_log.json" in i.value and "make app" in i.value for i in at.info)


def test_agent_log_empty_queue_is_reported(sa, tmp_path, monkeypatch):
    d = tmp_path / "empty_queue"
    d.mkdir()
    (d / "decision_log.json").write_text("[]")
    (d / "review_queue.json").write_text("[]")
    monkeypatch.setenv("GRIDSIGHT_OUTPUT_DIR", str(d))
    at = _page(_run(), "Agent log")
    assert any("review queue is empty" in s.value for s in at.success)
    assert any("no records" in i.value for i in at.info)


def test_demo_outputs_cover_every_page(tmp_path, monkeypatch):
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
    for name in ("Map", "Investment", "Operations", "Agent log"):
        _page(at, name)
        assert not at.error, (name, [e.value for e in at.error])


def test_severity_and_charger_labels():
    from app.charts import charger_label

    assert data.severity("transformer_overload: T at 120%") == "critical"
    assert data.severity("grid_violation: x") == "warning"
    assert data.severity("transformer_overload_avoided: T") == "info"
    assert charger_label("PALO ALTO CA / BRYANT #4#p1") == "Bryant #4 · port 1"


def test_cell_name_uses_osm_name_with_h3_fallback():
    from app.views import cell_label, cell_name, cell_sub

    assert cell_name(C1) == cell_label(C1) == f"Cell {C1[4:10]}" and cell_sub(C1) == ""
    assert cell_name(C1, {C1: "Titan, Sector 3"}) == "Titan, Sector 3"
    assert cell_sub(C1, {C1: "Titan, Sector 3"}) == cell_label(C1)
    assert cell_name(C2, {C1: "Titan, Sector 3"}) == cell_label(C2)      # unnamed cell falls back
    assert cell_name(C1, {C1: None}) == cell_label(C1)


def test_app_shows_neighbourhood_name_with_h3_secondary(sa, tmp_path, monkeypatch):
    out = tmp_path / "outs"
    out.mkdir()
    pd.DataFrame({"h3_id": [C1], "name": ["Titan, Sector 3"]}).to_csv(out / "cell_names.csv", index=False)
    monkeypatch.setenv("GRIDSIGHT_OUTPUT_DIR", str(out))
    at = _run()
    assert not at.exception
    labels = [o for s in at.selectbox for o in s.options]
    assert any("Titan, Sector 3" in o for o in labels)
