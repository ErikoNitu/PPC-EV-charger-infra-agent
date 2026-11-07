"""Unit tests for gridsight.ops.kpis (GRI-20). Expected values are computed by hand in the comments."""
import math

import pandas as pd
import pytest

from gridsight.ops import kpis


def utc(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def test_kpi_names_is_the_spec_list_in_order():
    assert kpis.KPI_NAMES == (
        "energy_delivered_kwh",
        "requests_fully_met_share",
        "energy_cost_eur",
        "peak_demand_kw",
        "pv_self_consumption_share",
        "transformer_overload_hours",
        "voltage_violation_hours",
    )
    for name in kpis.KPI_NAMES:
        assert callable(getattr(kpis, name))


def test_energy_delivered_sums_kwh_delivered():
    sessions = pd.DataFrame({"kwh_delivered": [10.0, 5.5, 0.0]})
    # 10.0 + 5.5 + 0.0 = 15.5
    assert kpis.energy_delivered_kwh(sessions) == pytest.approx(15.5)


def test_requests_fully_met_share_skips_null_and_zero_requests():
    sessions = pd.DataFrame(
        {
            "kwh_requested": [10.0, 20.0, None, 0.0],
            "kwh_delivered": [10.0, 15.0, 3.0, 0.0],
        }
    )
    # Rows 3 (null request) and 4 (zero request) are excluded. Of rows 1 and 2:
    # 10 >= 10 is met, 15 >= 20 is not. Share = 1 / 2 = 0.5.
    assert kpis.requests_fully_met_share(sessions) == pytest.approx(0.5)


def test_requests_fully_met_share_is_nan_without_requests():
    sessions = pd.DataFrame({"kwh_requested": [None, 0.0], "kwh_delivered": [1.0, 2.0]})
    assert math.isnan(kpis.requests_fully_met_share(sessions))


def test_energy_cost_prices_each_row_at_its_hour():
    schedule = pd.DataFrame(
        {
            "ts": [utc("2020-06-01 00:00"), utc("2020-06-01 00:15"), utc("2020-06-01 00:15"), utc("2020-06-01 01:00")],
            "power_kw": [10.0, 10.0, 4.0, 10.0],
        }
    )
    prices = pd.DataFrame(
        {"ts": [utc("2020-06-01 00:00"), utc("2020-06-01 01:00")], "eur_per_mwh": [100.0, 200.0]}
    )
    # Energy per row = power * 0.25 h. Price 100 EUR/MWh = 0.10 EUR/kWh for hour 00, 0.20 for hour 01.
    # 00:00 charger A: 10 * 0.25 = 2.5 kWh * 0.10 = 0.25 EUR
    # 00:15 charger A: 2.5 kWh * 0.10 = 0.25 EUR
    # 00:15 charger B: 4 * 0.25 = 1.0 kWh * 0.10 = 0.10 EUR
    # 01:00 charger A: 2.5 kWh * 0.20 = 0.50 EUR
    # Total = 1.10 EUR
    assert kpis.energy_cost_eur(schedule, prices) == pytest.approx(1.10)


def test_energy_cost_raises_when_an_hour_has_no_price():
    schedule = pd.DataFrame({"ts": [utc("2020-06-01 02:00")], "power_kw": [10.0]})
    prices = pd.DataFrame({"ts": [utc("2020-06-01 00:00")], "eur_per_mwh": [100.0]})
    with pytest.raises(ValueError):
        kpis.energy_cost_eur(schedule, prices)


def test_peak_demand_is_max_of_hub_total_per_step():
    schedule = pd.DataFrame(
        {
            "ts": [utc("2020-06-01 00:00"), utc("2020-06-01 00:00"), utc("2020-06-01 00:15"),
                   utc("2020-06-01 00:15"), utc("2020-06-01 00:30")],
            "power_kw": [10.0, 4.0, 6.0, 9.0, 0.0],
        }
    )
    # Step totals: 00:00 -> 10 + 4 = 14; 00:15 -> 6 + 9 = 15; 00:30 -> 0. Peak = 15.
    assert kpis.peak_demand_kw(schedule) == pytest.approx(15.0)


def test_pv_self_consumption_counts_min_of_load_and_pv_per_hour():
    schedule = pd.DataFrame(
        {
            "ts": [utc("2020-06-01 12:00"), utc("2020-06-01 13:00")],
            "power_kw": [8.0, 4.0],
        }
    )
    pv_profile = pd.DataFrame(
        {"ts": [utc("2020-06-01 12:00"), utc("2020-06-01 13:00")], "pv_kw_per_kwp": [0.5, 0.8]}
    )
    # pv_kwp = 4. Load: hour 12 = 8 * 0.25 = 2.0 kWh; hour 13 = 4 * 0.25 = 1.0 kWh.
    # PV: hour 12 = 0.5 * 4 = 2.0 kWh; hour 13 = 0.8 * 4 = 3.2 kWh. Generated = 5.2 kWh.
    # Self-used: hour 12 min(2.0, 2.0) = 2.0; hour 13 min(1.0, 3.2) = 1.0. Total 3.0.
    # Share = 3.0 / 5.2 = 0.5769230769...
    assert kpis.pv_self_consumption_share(schedule, pv_profile, pv_kwp=4.0) == pytest.approx(3.0 / 5.2)


def test_pv_self_consumption_is_nan_without_pv_capacity():
    schedule = pd.DataFrame({"ts": [utc("2020-06-01 12:00")], "power_kw": [8.0]})
    pv_profile = pd.DataFrame({"ts": [utc("2020-06-01 12:00")], "pv_kw_per_kwp": [0.5]})
    assert math.isnan(kpis.pv_self_consumption_share(schedule, pv_profile, pv_kwp=0.0))


def test_pv_self_consumption_raises_when_pv_missing_for_a_scheduled_hour():
    schedule = pd.DataFrame({"ts": [utc("2020-06-01 12:00")], "power_kw": [8.0]})
    pv_profile = pd.DataFrame({"ts": [utc("2020-06-01 11:00")], "pv_kw_per_kwp": [0.5]})
    with pytest.raises(ValueError):
        kpis.pv_self_consumption_share(schedule, pv_profile, pv_kwp=4.0)


def test_transformer_overload_hours_counts_rows_times_step():
    grid = pd.DataFrame(
        {
            "transformer_id": ["T1", "T1", "T1", "T1", "T2", "T2", "T2", "T2"],
            "overload": [True, False, True, True, False, False, True, False],
            "voltage_violation": [False] * 8,
        }
    )
    # Overload rows: T1 has 3 True, T2 has 1 True. Total 4 rows.
    # With 1.0 h per row: 4.0 h. With 0.5 h per row: 2.0 h.
    assert kpis.transformer_overload_hours(grid, step_h=1.0) == pytest.approx(4.0)
    assert kpis.transformer_overload_hours(grid, step_h=0.5) == pytest.approx(2.0)


def test_voltage_violation_hours_counts_rows_times_step():
    grid = pd.DataFrame(
        {
            "transformer_id": ["T1", "T1", "T1"],
            "overload": [False, False, False],
            "voltage_violation": [True, False, True],
        }
    )
    # 2 violation rows * 1.0 h = 2.0 h.
    assert kpis.voltage_violation_hours(grid, step_h=1.0) == pytest.approx(2.0)
