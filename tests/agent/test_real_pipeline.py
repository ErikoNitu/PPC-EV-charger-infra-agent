"""GRI-49: real-data inputs, heuristic site demand, operations stage and the real-data run path.

All fixtures are small and built inline; no network, no files outside tmp_path.
"""
from __future__ import annotations

import json
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import pytest

from gridsight.agent import real_data as rd
from gridsight.contracts.schemas import validate
from gridsight.planning import heuristic_demand as hd

CENTRE = (44.4268, 26.1025)


def _cells(n=6, res=8):
    ids = sorted(h3.grid_disk(h3.latlng_to_cell(*CENTRE, res), 2))[:n]
    k = np.arange(n, dtype=float)
    return pd.DataFrame(dict(h3_id=ids, city="bucharest", poi_retail=k * 4, poi_office=k, poi_restaurant=k * 2,
                             poi_parking=k, road_density=5.0 + k, dist_main_road_m=100.0 + 50 * k))


# --- heuristic demand ------------------------------------------------------------------------

def test_anchor_is_median_annual_site_energy():
    ts = pd.date_range("2099-01-01", periods=4, freq="h", tz="UTC")
    sh = pd.concat([pd.DataFrame(dict(site_id=s, ts=ts, energy_kwh=v)) for s, v in (("a", 1.0), ("b", 3.0), ("c", 5.0))])
    assert hd.anchor_kwh(sh) == pytest.approx(3.0 * 8760)
    assert hd.anchor_kwh(None) == hd.DEFAULT_ANCHOR_KWH


def test_labels_grow_with_activity_and_shrink_with_competition():
    cells = hd.build_cells(_cells(), None, None, 8, anchor=40_000.0)
    validate("cells", cells)
    assert cells.label_kwh.is_monotonic_increasing          # activity increases with k
    assert 0.0 < cells.label_kwh.iloc[0] < cells.label_kwh.iloc[-1]   # no POIs, but road density 5 > 0
    empty = hd.label_cells(cells.assign(road_density=0.0).iloc[[0]], 40_000.0)
    assert empty.label_kwh.iloc[0] == 0.0
    crowded = cells.assign(existing_chargers=[0, 0, 0, 0, 0, 10])
    relabelled = hd.label_cells(crowded, 40_000.0)
    assert relabelled.label_kwh.iloc[-1] < cells.label_kwh.iloc[-1]
    assert (relabelled.label_kwh <= hd.MAX_MULTIPLE * 40_000.0).all()


def test_existing_chargers_counted_per_cell():
    cells = _cells()
    lat, lon = h3.cell_to_latlng(cells.h3_id.iloc[2])
    st = pd.DataFrame(dict(station_id=["s1", "s2"], city="bucharest", lat=[lat, lat], lon=[lon, lon],
                           max_power_kw=[22.0, 50.0], n_connectors=[2, 1], operator=None, source="openstreetmap"))
    out = hd.existing_chargers(cells, st, 8)
    assert out.existing_chargers.tolist() == [0, 0, 3, 0, 0, 0]
    assert out.existing_power_kw.iloc[2] == 72.0


# --- transplant ------------------------------------------------------------------------------

def test_analogue_day_same_weekday_not_after_limit():
    target = pd.Timestamp("2025-06-12", tz="UTC")
    a = rd.analogue_day(target, pd.Timestamp("2019-09-30", tz="UTC"))
    assert a.dayofweek == target.dayofweek and a <= pd.Timestamp("2019-09-30", tz="UTC")
    assert (pd.Timestamp("2019-09-30", tz="UTC") - a).days < 7


def test_shift_maps_local_wall_clock():
    target = pd.Timestamp("2025-06-12", tz="UTC")
    analogue = pd.Timestamp("2019-09-26", tz="UTC")
    off = rd.shift_offset(target, analogue)
    pa_nine = pd.Timestamp("2019-09-26 09:00").tz_localize(rd.SOURCE_TZ).tz_convert("UTC")
    moved = (pa_nine + off).tz_convert(rd.CITY_TZ)
    assert (moved.date().isoformat(), moved.hour, moved.minute) == ("2025-06-12", 9, 0)


def test_grid_zones_are_valid_and_deterministic():
    z1, z2 = rd.grid_zones_for(_cells()), rd.grid_zones_for(_cells())
    validate("grid_zones", z1)
    pd.testing.assert_frame_equal(z1, z2)
    assert set(z1.rated_kva) <= set(rd.RATINGS_KVA)
    assert z1.groupby("transformer_id").rated_kva.nunique().eq(1).all()


# --- fixture "data/processed" ----------------------------------------------------------------

def _processed(tmp_path, days=21):
    d = tmp_path / "processed"
    (d / "palo_alto").mkdir(parents=True)
    hours = pd.date_range("2019-09-05", periods=days * 24, freq="h", tz="UTC")
    shape = np.exp(-0.5 * ((hours.hour.values - 17) / 3.0) ** 2) * 6
    sh = pd.concat([pd.DataFrame(dict(site_id=s, ts=hours, energy_kwh=shape * f, n_sessions=(shape > 1).astype(int),
                                      data_quality_flag="ok")) for s, f in ((rd.HUB_SITE, 1.0), ("pa_other", 0.5))])
    validate("site_hourly", sh).to_parquet(d / "palo_alto" / "site_hourly.parquet")
    starts = pd.date_range("2019-09-26 15:00", periods=6, freq="45min", tz="UTC")
    sess = pd.DataFrame(dict(session_id=[f"s{i}" for i in range(6)], source="palo_alto", city="Palo Alto",
                             site_id=rd.HUB_SITE, station_id=[f"st{i % 3}" for i in range(6)], connect_ts=starts,
                             disconnect_ts=starts + pd.Timedelta(hours=3), done_charging_ts=pd.NaT,
                             kwh_delivered=8.0, kwh_requested=np.nan, requested_departure_ts=pd.NaT))
    for c in ("done_charging_ts", "requested_departure_ts"):
        sess[c] = pd.to_datetime(sess[c], utc=True)
    validate("sessions", sess).to_parquet(d / "sessions_palo_alto.parquet")
    _cells().to_parquet(d / "osm_poi_roads.parquet")
    run_hours = pd.date_range("2025-06-11", periods=72, freq="h", tz="UTC")
    pd.DataFrame(dict(ts=run_hours, eur_per_mwh=80 + 40 * np.sin(run_hours.hour.values / 24 * 2 * np.pi))
                 ).to_parquet(d / "prices_opcom.parquet")
    return d


def test_load_real_inputs_transplants_history_and_sessions(tmp_path):
    d = rd.load_real_inputs(_processed(tmp_path), "2025-06-12")
    hour = pd.Timestamp("2025-06-12", tz="UTC")
    assert d["site_hourly"].ts.max() < hour                       # no information from the run day
    ops = d["ops"]
    assert len(ops.sessions) == 6 and (ops.sessions.connect_ts >= hour).all()
    assert ops.analogue_date.dayofweek == hour.dayofweek
    assert ops.hub_cell in set(d["grid_zones"].h3_id)
    assert any("transplanted" in n for n in d["notes"]) and any("population" in n for n in d["notes"])
    validate("prices", d["prices"])


def test_load_real_inputs_missing_core_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="make data FETCH=1"):
        rd.load_real_inputs(tmp_path, "2025-06-12")


def test_run_real_path_writes_ops_outputs(tmp_path):
    from gridsight.run import run

    out = tmp_path / "out"
    r = run("bucharest", "2025-06-12", out, data_dir=_processed(tmp_path), model_dir=tmp_path / "no_model")
    for f in ("ops_kpis.csv", "grid_check_result.csv", "grid_check_uncontrolled.csv", "forecast.csv",
              "schedule.csv", "schedule_uncontrolled.csv", "investment_report.md"):
        assert f in r["files"], f
    k = pd.read_csv(out / "ops_kpis.csv", index_col=0)
    assert set(k.index) == {"uncontrolled", "lp_p90"}
    assert k.loc["lp_p90", "energy_delivered_kwh"] == pytest.approx(48.0, rel=1e-3)
    assert k.loc["lp_p90", "energy_cost_eur"] <= k.loc["uncontrolled", "energy_cost_eur"] + 1e-9
    meta = json.loads((out / "ops_meta.json").read_text())      # GRI-55: demo-sized synthetic hub transformer
    assert meta["rated_kva"] == rd.HUB_DEMO_KVA and meta["rating_synthetic_demo"] and meta["catalog_kva"] in rd.RATINGS_KVA
    assert rd.load_real_inputs(_processed(tmp_path / "again"), "2025-06-12")["grid_zones"].rated_kva.isin(rd.RATINGS_KVA).all()
    sched = pd.read_csv(out / "schedule.csv")
    assert "stub" not in set(sched.binding_constraint)
    uncontrolled = pd.read_csv(out / "schedule_uncontrolled.csv")
    uncontrolled["ts"] = pd.to_datetime(uncontrolled.ts, utc=True)
    validate("schedule", uncontrolled)
    assert set(uncontrolled.charger_id) == set(sched.charger_id)
    assert uncontrolled.power_kw.sum() * 0.25 == pytest.approx(k.loc["uncontrolled", "energy_delivered_kwh"])
    sessions = pd.read_csv(out / "ops_sessions.csv")
    actual = uncontrolled.groupby("charger_id").power_kw.sum() * 0.25
    expected = sessions.groupby("station_id").kwh_uncontrolled.sum()
    pd.testing.assert_series_equal(actual, expected, check_names=False)
    report = (out / "report.md").read_text()
    assert "Real-data run" in report and "LP controller vs uncontrolled" in report
    assert "SYNTHETIC data. Demand" not in (out / "investment_report.md").read_text()
    msgs = [a["message"] for a in json.loads((out / "alerts.json").read_text())]
    assert any("no trained Model A" in m for m in msgs)            # baseline used, and said so


def test_run_real_path_writes_cell_names_and_report_uses_them(tmp_path):
    from gridsight.run import run

    d = _processed(tmp_path)
    cells = pd.read_parquet(d / "osm_poi_roads.parquet")
    pd.DataFrame({"h3_id": cells.h3_id, "neighbourhood": "Testville", "sector": None, "name": "Testville"}
                 ).to_parquet(d / "osm_places.parquet")
    out = tmp_path / "out"
    run("bucharest", "2025-06-12", out, data_dir=d, model_dir=tmp_path / "no_model")
    names = pd.read_csv(out / "cell_names.csv")
    assert set(names.name) == {"Testville"} and len(names) == len(cells)
    assert "Testville (" in (out / "investment_report.md").read_text()
    out2 = tmp_path / "out2"                                       # no places file: H3 labels, no side table
    (d / "osm_places.parquet").unlink()
    run("bucharest", "2025-06-12", out2, data_dir=d, model_dir=tmp_path / "no_model")
    assert not (out2 / "cell_names.csv").exists()


@pytest.mark.skipif(not Path("data/processed/sessions_palo_alto.parquet").exists(), reason="real data not fetched")
def test_demo_day_grid_binds_on_real_sessions():
    """GRI-55: default demo day, real Palo Alto sessions: uncontrolled overloads the hub transformer, the LP does not."""
    from gridsight.agent.operations import operate_hub

    d = rd.load_real_inputs("data/processed", "2025-06-12")
    ts = pd.date_range("2025-06-12", periods=24, freq="h", tz="UTC")
    fc = pd.DataFrame({"entity_id": d["ops"].hub_site, "ts": ts, "p90": 8.0})
    res = operate_hub(d["ops"], d["grid_zones"], d["prices"], d["pv_profile"], fc, ts)
    k = res.kpis
    assert k.loc["uncontrolled", "transformer_overload_hours"] > 0 and k.loc["lp_p90", "transformer_overload_hours"] == 0
    assert k.loc["lp_p90", "requests_fully_met_share"] == 1.0
    assert d["ops"].analogue_date <= pd.Timestamp("2019-09-30", tz="UTC")
