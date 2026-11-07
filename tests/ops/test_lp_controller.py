"""Tests for the receding-horizon LP controller (GRI-27). Synthetic/inline data only; deterministic."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gridsight.contracts.schemas import validate
from gridsight.grid.network import PandapowerGrid
from gridsight.ops.compare import compare
from gridsight.ops.lp_controller import headroom_series, plan_step, simulate_hub_lp
from gridsight.ops.simulator import STEP_H, hub_load

T0 = pd.Timestamp("2025-06-02 03:00", tz="UTC")  # night: base load low, headroom high


def _grid(rated_kva=60.0):
    g = PandapowerGrid()
    g.build(pd.DataFrame({"h3_id": ["c1"], "transformer_id": ["T1"], "rated_kva": [rated_kva],
                          "base_load_profile_id": "synthetic_residential"}))
    return g


def _prices(flat=100.0, hours=48, start=T0.floor("D")):
    ts = pd.date_range(start, periods=hours, freq="h")
    return pd.DataFrame({"ts": ts, "eur_per_mwh": flat})


def _sess(rows, site="h"):
    """rows: (station, start offset min, duration min, kwh)."""
    recs = []
    for i, (st, off, dur, kwh) in enumerate(rows):
        c = T0 + pd.Timedelta(minutes=off)
        recs.append(dict(session_id=f"s{i}", source="synthetic", city="x", site_id=site, station_id=st,
                         connect_ts=c, disconnect_ts=c + pd.Timedelta(minutes=dur), done_charging_ts=None,
                         kwh_delivered=kwh, kwh_requested=kwh, requested_departure_ts=None))
    return pd.DataFrame(recs)


# --- the LP step ------------------------------------------------------------------------

def test_plan_step_prefers_cheap_steps_and_serves_energy():
    avail = np.ones((1, 4))
    power, short = plan_step(np.array([10.0]), avail, np.array([22.0]),
                             np.array([0.3, 0.1, 0.2, 0.4]), np.full(4, 100.0))
    assert short[0] == pytest.approx(0.0, abs=1e-6)
    assert power[0].sum() == pytest.approx(10.0, abs=1e-6)
    assert power[0, 1] == pytest.approx(10.0, abs=1e-6)  # cheapest step takes all (10 kW <= 22 kW)


def test_plan_step_respects_cap_and_reports_shortfall():
    avail = np.ones((2, 2))
    power, short = plan_step(np.array([30.0, 30.0]), avail, np.array([22.0, 22.0]),
                             np.array([0.1, 0.1]), np.array([20.0, 20.0]))
    assert (power.sum(axis=0) <= 20.0 + 1e-6).all()
    assert short.sum() == pytest.approx(60.0 - 40.0, abs=1e-5)


def test_plan_step_zero_availability_means_zero_power():
    avail = np.array([[0.0, 1.0]])
    power, _ = plan_step(np.array([5.0]), avail, np.array([22.0]), np.array([0.1, 0.1]), np.array([50.0, 50.0]))
    assert power[0, 0] == 0.0


# --- the receding-horizon replay --------------------------------------------------------

def test_hub_load_never_exceeds_headroom_and_energy_is_served():
    grid = _grid()
    s = _sess([("a", 0, 120, 20.0), ("b", 0, 120, 20.0), ("c", 15, 105, 15.0), ("d", 30, 90, 15.0)])
    sch, delivered = simulate_hub_lp(s, "h", grid, "T1", _prices(), return_delivered=True)
    validate("schedule", sch)
    ts = pd.date_range(T0, T0 + pd.Timedelta(hours=3), freq="15min")
    cap = headroom_series(grid, "T1", ts)
    load = hub_load(sch)
    assert (load <= cap.reindex(load.index) + 1e-6).all()
    assert (delivered <= s.set_index("session_id").kwh_delivered + 1e-6).all()
    assert delivered.sum() == pytest.approx(70.0, abs=1e-3)
    assert (sch.power_kw * STEP_H).sum() == pytest.approx(delivered.sum(), abs=1e-6)


def test_binding_constraint_transformer_when_cap_limits():
    grid = _grid(rated_kva=40.0)  # headroom below the 4x22 kW demand
    s = _sess([(f"st{i}", 0, 30, 11.0) for i in range(4)])
    sch = simulate_hub_lp(s, "h", grid, "T1", _prices())
    assert "transformer" in set(sch.binding_constraint)
    assert set(sch.binding_constraint) <= {"none", "price", "departure", "transformer"}


def test_binding_constraint_none_when_unconstrained_and_flat_price():
    grid = _grid(rated_kva=2000.0)
    s = _sess([("a", 0, 60, 11.0)])
    sch = simulate_hub_lp(s, "h", grid, "T1", _prices())
    assert set(sch.binding_constraint) == {"none"}  # 11 kW over 1 h = own limit given remaining/avail


def test_price_shifting_defers_to_cheap_hour_and_labels_price():
    grid = _grid(rated_kva=2000.0)
    prices = _prices()
    prices.loc[prices.ts == T0.floor("h"), "eur_per_mwh"] = 500.0          # expensive first hour
    prices.loc[prices.ts == T0.floor("h") + pd.Timedelta(hours=1), "eur_per_mwh"] = 50.0
    s = _sess([("a", 0, 120, 10.0)])
    sch = simulate_hub_lp(s, "h", grid, "T1", prices)
    first_h = sch[sch.ts < T0 + pd.Timedelta(hours=1)]
    second_h = sch[sch.ts >= T0 + pd.Timedelta(hours=1)]
    assert first_h.power_kw.sum() == pytest.approx(0.0)
    assert second_h.power_kw.sum() * STEP_H == pytest.approx(10.0, abs=1e-6)
    # at the first step the session is deferred, not cut by the transformer
    assert not (sch.binding_constraint == "transformer").any()


def test_p90_reserve_lowers_planned_headroom_for_future_steps():
    grid = _grid(rated_kva=100.0)
    s = _sess([("a", 0, 240, 60.0), ("b", 0, 240, 60.0)])
    prices = _prices()
    # Cheap at the end of the window so the plan wants to defer; the reserve makes the later steps scarce.
    prices.loc[prices.ts >= T0 + pd.Timedelta(hours=3), "eur_per_mwh"] = 10.0
    plain = simulate_hub_lp(s, "h", grid, "T1", prices)
    reserve = pd.DataFrame({"ts": prices.ts, "p90_kw": 1000.0})
    reserved = simulate_hub_lp(s, "h", grid, "T1", prices, p90_reserve_kw=reserve)
    # Reserve removes all planned future headroom, so charging is pulled to the current step as it arrives
    # and the first-step power cannot be lower than without a reserve.
    assert reserved.power_kw.iloc[0] >= plain.power_kw.iloc[0] - 1e-6


def test_deterministic():
    grid = _grid()
    s = _sess([("a", 0, 90, 20.0), ("b", 15, 90, 15.0)])
    a = simulate_hub_lp(s, "h", grid, "T1", _prices())
    b = simulate_hub_lp(s, "h", grid, "T1", _prices())
    pd.testing.assert_frame_equal(a, b)


def test_empty_and_zero_duration_sessions():
    grid = _grid()
    assert simulate_hub_lp(_sess([("a", 0, 60, 5.0)]), "other", grid, "T1", _prices()).empty
    s = _sess([("a", 0, 0, 5.0), ("b", 0, 60, 5.0)])  # zero-length session is never chargeable
    sch = simulate_hub_lp(s, "h", grid, "T1", _prices())
    assert set(sch.charger_id) == {"b"}


# --- KPI comparison with the O1 baselines ----------------------------------------------

@pytest.fixture(scope="module")
def kpi_table():
    return compare(days=1)


def test_lp_beats_uncontrolled_on_overload_and_cost(kpi_table):
    lp, unc = kpi_table.loc["lp_p90"], kpi_table.loc["uncontrolled"]
    assert lp.transformer_overload_hours <= unc.transformer_overload_hours
    assert lp.transformer_overload_hours == 0
    assert lp.energy_cost_eur < unc.energy_cost_eur


def test_lp_serves_at_least_as_much_as_equal_share(kpi_table):
    lp, eq = kpi_table.loc["lp_p90"], kpi_table.loc["equal_share"]
    assert lp.energy_delivered_kwh >= eq.energy_delivered_kwh - 1e-6
    assert lp.requests_fully_met_share >= eq.requests_fully_met_share - 1e-9


def test_hourly_lookup_with_gaps_and_repeated_15min_hours():
    """Regression (GRI-49): a series that does not cover every step hour, looked up at 15-min steps."""
    from gridsight.ops.lp_controller import _hourly_lookup

    s = pd.Series([1.0, 2.0], index=pd.date_range("2099-01-01", periods=2, freq="h", tz="UTC"))
    steps = pd.date_range("2099-01-01", periods=16, freq="15min", tz="UTC")   # 4 hours, 2 not in s
    out = _hourly_lookup(s, steps)
    assert out.tolist() == [1.0] * 4 + [2.0] * 12
