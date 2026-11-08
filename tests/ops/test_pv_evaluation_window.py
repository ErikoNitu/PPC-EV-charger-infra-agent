"""Compare controller PV use over the same full window, including idle steps."""
import pandas as pd
import pytest

from gridsight.agent.operations import _kpi_row
from gridsight.ops.kpis import pv_self_consumption_share


def _schedule(index, active):
    return pd.DataFrame({"ts": index[active], "power_kw": 10.0})


def test_idle_daylight_remains_in_both_controller_denominators():
    index = pd.date_range("2025-06-12T12:00:00Z", periods=8, freq="15min")
    pv = pd.DataFrame({"ts": index[[0, 4]], "pv_kw_per_kwp": [1.0, 1.0]})
    early = _schedule(index, [0, 1, 2, 3])
    late = _schedule(index, [4, 5, 6, 7])
    assert pv_self_consumption_share(early, pv, 10, window=index) == 0.5
    assert pv_self_consumption_share(late, pv, 10, window=index) == 0.5
    assert pv_self_consumption_share(early, pv, 10) == 1.0  # legacy scheduled-hours scope


def test_partial_hour_window_counts_only_covered_generation():
    index = pd.date_range("2025-06-12T12:30:00Z", periods=3, freq="15min")
    pv = pd.DataFrame({"ts": pd.to_datetime(["2025-06-12T12:00:00Z", "2025-06-12T13:00:00Z"]),
                       "pv_kw_per_kwp": [1.0, 1.0]})
    schedule = _schedule(index, [0])
    assert pv_self_consumption_share(schedule, pv, 10, window=index) == pytest.approx(1 / 3)


def test_no_charging_during_generating_window_has_zero_self_consumption():
    index = pd.date_range("2025-06-12T12:00:00Z", periods=4, freq="15min")
    pv = pd.DataFrame({"ts": index[:1], "pv_kw_per_kwp": [1.0]})
    schedule = _schedule(index, [])
    assert pv_self_consumption_share(schedule, pv, 10, window=index) == 0


def test_missing_pv_in_idle_hour_cannot_silently_reduce_denominator():
    index = pd.date_range("2025-06-12T12:00:00Z", periods=8, freq="15min")
    pv = pd.DataFrame({"ts": index[:1], "pv_kw_per_kwp": [1.0]})
    with pytest.raises(ValueError, match="evaluation hours"):
        pv_self_consumption_share(_schedule(index, [0]), pv, 10, window=index)


def test_operations_kpi_uses_complete_grid_check_window():
    index = pd.date_range("2025-06-12T12:00:00Z", periods=8, freq="15min")
    sessions = pd.DataFrame({"session_id": ["vehicle"], "kwh_delivered": [10.0]})
    schedule = _schedule(index, [0, 1, 2, 3])
    delivered = pd.Series({"vehicle": 10.0})
    grid = pd.DataFrame({"ts": index, "overload": False, "voltage_violation": False, "loading_pct": 20.0})
    prices = pd.DataFrame({"ts": index[[0, 4]], "eur_per_mwh": 100.0})
    pv = pd.DataFrame({"ts": index[[0, 4]], "pv_kw_per_kwp": 0.2})  # the operations hub assumes 50 kWp
    result = _kpi_row("example", sessions, schedule, delivered, grid, prices, pv)
    assert result["pv_self_consumption_share"] == 0.5
