"""Edge-case tests for ops KPIs (GRI-29). Inline fixtures only; deterministic; no network."""
from __future__ import annotations

import math

import pandas as pd
import pytest

from gridsight.ops import kpis

T0 = pd.Timestamp("2025-06-01 10:00", tz="UTC")


def _sched(rows):
    """rows: (charger, ts offset minutes, power_kw)."""
    return pd.DataFrame([
        dict(hub_id="h", charger_id=c, ts=T0 + pd.Timedelta(minutes=m), power_kw=p, binding_constraint="none")
        for c, m, p in rows
    ])


def _empty_sched():
    return _sched([("a", 0, 1.0)]).iloc[:0]


def _sessions(delivered, requested):
    return pd.DataFrame({"kwh_delivered": delivered, "kwh_requested": requested})


# --- energy_delivered_kwh -------------------------------------------------------

def test_energy_delivered_empty_is_zero():
    assert kpis.energy_delivered_kwh(_sessions([], [])) == 0.0


# --- requests_fully_met_share -----------------------------------------------------

def test_requests_met_counts_exact_equality_as_met():
    s = _sessions([10.0, 9.99], [10.0, 10.0])
    assert kpis.requests_fully_met_share(s) == pytest.approx(0.5)


def test_requests_met_ignores_negative_requests():
    # Session 1 has a negative request and is excluded. Session 2 requests 4.0 and got 0.0, so it is not met.
    s = _sessions([5.0, 0.0], [-3.0, 4.0])
    assert kpis.requests_fully_met_share(s) == pytest.approx(0.0)


def test_requests_met_all_null_is_nan():
    s = _sessions([5.0, 6.0], [None, None])
    assert math.isnan(kpis.requests_fully_met_share(s))


def test_requests_met_does_not_mutate_input():
    s = _sessions([5.0, None], [4.0, None])
    before = s.copy()
    kpis.requests_fully_met_share(s)
    pd.testing.assert_frame_equal(s, before)


# --- energy_cost_eur --------------------------------------------------------------

def test_energy_cost_sums_chargers_in_the_same_hour():
    sched = _sched([("a", 0, 10.0), ("b", 0, 30.0)])
    prices = pd.DataFrame({"ts": [T0.floor("h")], "eur_per_mwh": [100.0]})
    # 40 kW for 0.25 h = 10 kWh at 0.1 EUR/kWh
    assert kpis.energy_cost_eur(sched, prices) == pytest.approx(1.0)


def test_energy_cost_uses_custom_step_hours():
    sched = _sched([("a", 0, 10.0)])
    prices = pd.DataFrame({"ts": [T0.floor("h")], "eur_per_mwh": [1000.0]})  # 1 EUR/kWh
    assert kpis.energy_cost_eur(sched, prices, step_h=0.5) == pytest.approx(5.0)


def test_energy_cost_empty_schedule_is_zero():
    prices = pd.DataFrame({"ts": [T0.floor("h")], "eur_per_mwh": [100.0]})
    assert kpis.energy_cost_eur(_empty_sched(), prices) == 0.0


def test_energy_cost_does_not_mutate_inputs():
    sched = _sched([("a", 0, 10.0), ("a", 15, 10.0)])
    prices = pd.DataFrame({"ts": [T0.floor("h")], "eur_per_mwh": [100.0]})
    s0, p0 = sched.copy(), prices.copy()
    kpis.energy_cost_eur(sched, prices)
    pd.testing.assert_frame_equal(sched, s0)
    pd.testing.assert_frame_equal(prices, p0)


# --- peak_demand_kw -----------------------------------------------------------------

def test_peak_demand_sums_chargers_per_step():
    sched = _sched([("a", 0, 10.0), ("b", 0, 12.0), ("a", 15, 20.0)])
    assert kpis.peak_demand_kw(sched) == pytest.approx(22.0)


def test_peak_demand_of_empty_schedule_is_nan():
    assert math.isnan(kpis.peak_demand_kw(_empty_sched()))


# --- pv_self_consumption_share -------------------------------------------------------

def _pv(values_per_hour):
    ts = pd.date_range(T0.floor("h"), periods=len(values_per_hour), freq="h")
    return pd.DataFrame({"ts": ts, "pv_kw_per_kwp": values_per_hour})


def test_pv_self_consumption_is_one_when_load_below_pv_everywhere():
    sched = _sched([("a", 0, 5.0), ("a", 15, 5.0), ("a", 30, 5.0), ("a", 45, 5.0)])  # 5 kWh in the hour
    share = kpis.pv_self_consumption_share(sched, _pv([1.0]), pv_kwp=10.0)  # PV 10 kWh
    assert share == pytest.approx(0.5)


def test_pv_self_consumption_caps_at_generation_per_hour():
    # hour 0: load 10 kWh, pv 4 kWh -> self 4; hour 1: load 2 kWh, pv 4 kWh -> self 2; generated 8
    sched = _sched([("a", 0, 40.0), ("a", 60, 8.0)])
    share = kpis.pv_self_consumption_share(sched, _pv([1.0, 1.0]), pv_kwp=4.0)
    assert share == pytest.approx(6.0 / 8.0)


def test_pv_self_consumption_does_not_mutate_inputs():
    sched = _sched([("a", 0, 5.0)])
    pv = _pv([1.0])
    s0, p0 = sched.copy(), pv.copy()
    kpis.pv_self_consumption_share(sched, pv, pv_kwp=10.0)
    pd.testing.assert_frame_equal(sched, s0)
    pd.testing.assert_frame_equal(pv, p0)


# --- hour counters ----------------------------------------------------------------------

def test_overload_hours_on_empty_frame_is_zero():
    empty = pd.DataFrame({"overload": pd.Series(dtype=bool)})
    assert kpis.transformer_overload_hours(empty, step_h=0.25) == 0.0


def test_violation_hours_scale_with_step():
    gc = pd.DataFrame({"voltage_violation": [True, False, True, True]})
    assert kpis.voltage_violation_hours(gc, step_h=0.5) == pytest.approx(1.5)


# --- module surface -----------------------------------------------------------------

def test_every_kpi_name_in_the_spec_list_is_a_function():
    # The spec list (GridSight_revised.md 5b) names one function per KPI; each must exist as a public callable.
    assert len(set(kpis.KPI_NAMES)) == len(kpis.KPI_NAMES) == 7
    expected_functions = {
        "energy_delivered_kwh", "requests_fully_met_share", "energy_cost_eur", "peak_demand_kw",
        "pv_self_consumption_share", "transformer_overload_hours", "voltage_violation_hours",
    }
    assert set(kpis.KPI_NAMES) == expected_functions
    for name in kpis.KPI_NAMES:
        assert callable(getattr(kpis, name))


# --- duplicate price timestamps (GRI-45) -----------------------------------------------------

def test_energy_cost_duplicate_price_timestamps_has_clear_error():
    sched = _sched([("a", 0, 10.0)])
    prices = pd.DataFrame({"ts": [T0.floor("h"), T0.floor("h")], "eur_per_mwh": [100.0, 200.0]})
    with pytest.raises(ValueError, match="duplicate price timestamps"):
        kpis.energy_cost_eur(sched, prices)


def test_energy_cost_duplicate_error_names_the_duplicated_timestamp():
    dup = T0.floor("h")
    sched = _sched([("a", 0, 10.0)])
    prices = pd.DataFrame({"ts": [dup, dup, dup + pd.Timedelta(hours=1)], "eur_per_mwh": [100.0, 200.0, 300.0]})
    with pytest.raises(ValueError) as exc:
        kpis.energy_cost_eur(sched, prices)
    assert str(dup) in str(exc.value)
    assert str(dup + pd.Timedelta(hours=1)) not in str(exc.value)  # unique timestamps are not named


def test_energy_cost_lists_each_duplicated_timestamp_once():
    t1, t2 = T0.floor("h"), T0.floor("h") + pd.Timedelta(hours=1)
    sched = _sched([("a", 0, 10.0)])
    prices = pd.DataFrame({"ts": [t1, t1, t2, t2], "eur_per_mwh": [1.0, 2.0, 3.0, 4.0]})
    with pytest.raises(ValueError) as exc:
        kpis.energy_cost_eur(sched, prices)
    msg = str(exc.value)
    assert msg.count(str(t1)) == 1 and msg.count(str(t2)) == 1
