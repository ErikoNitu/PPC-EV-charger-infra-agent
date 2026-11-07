"""Tests for the battery-aware LP controller (GRI-36). Inline synthetic data; deterministic."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gridsight.grid.network import PandapowerGrid
from gridsight.ops.battery import BatteryConfig, load_battery, plan_step_battery
from gridsight.ops.lp_controller import simulate_hub_lp
from gridsight.ops.simulator import STEP_H

T0 = pd.Timestamp("2025-06-02 03:00", tz="UTC")
BAT = BatteryConfig(capacity_kwh=40.0, max_charge_kw=20.0, max_discharge_kw=20.0, round_trip_efficiency=0.81,
                    initial_soc_frac=0.5, min_soc_frac=0.1)


def _grid(rated_kva=60.0):
    g = PandapowerGrid()
    g.build(pd.DataFrame({"h3_id": ["c1"], "transformer_id": ["T1"], "rated_kva": [rated_kva],
                          "base_load_profile_id": "synthetic_residential"}))
    return g


def _prices(flat=100.0, hours=24):
    ts = pd.date_range(T0.floor("D"), periods=hours, freq="h")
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


def _case():
    """A short session at cheap night prices, a later one at an expensive hour: arbitrage is possible."""
    prices = _prices(100.0)
    prices.loc[prices.ts.dt.hour >= 5, "eur_per_mwh"] = 400.0
    sessions = _sess([("a", 0, 30, 5.0), ("b", 240, 60, 20.0)])  # 03:00 for 30 min; 07:00 for 60 min
    return sessions, prices


def _run(battery):
    sessions, prices = _case()
    return simulate_hub_lp(sessions, "h", _grid(150.0), "T1", prices, battery=battery,
                           return_delivered=True, return_battery=True)


def test_no_battery_identical_to_default():
    sessions, prices = _case()
    base, base_d = simulate_hub_lp(sessions, "h", _grid(150.0), "T1", prices, return_delivered=True)
    sch, d, bat = simulate_hub_lp(sessions, "h", _grid(150.0), "T1", prices, battery=None, return_delivered=True,
                                  return_battery=True)
    pd.testing.assert_frame_equal(base, sch)
    pd.testing.assert_series_equal(base_d, d)
    assert bat.empty and list(bat.columns) == ["ts", "charge_kw", "discharge_kw", "soc_kwh", "grid_import_kw"]


def test_soc_within_bounds():
    _, _, bat = _run(BAT)
    assert not bat.empty
    assert bat.soc_kwh.min() >= BAT.soc_min_kwh - 1e-6 and bat.soc_kwh.max() <= BAT.capacity_kwh + 1e-6
    assert bat.charge_kw.max() <= BAT.max_charge_kw + 1e-6 and bat.discharge_kw.max() <= BAT.max_discharge_kw + 1e-6


def test_energy_balance_with_efficiency():
    _, _, bat = _run(BAT)
    stored = BAT.eta * bat.charge_kw.sum() * STEP_H - bat.discharge_kw.sum() * STEP_H / BAT.eta
    assert bat.soc_kwh.iloc[-1] - BAT.soc0_kwh == pytest.approx(stored, abs=1e-6)
    steps = np.diff(np.r_[BAT.soc0_kwh, bat.soc_kwh.to_numpy()])
    assert steps == pytest.approx(BAT.eta * bat.charge_kw * STEP_H - bat.discharge_kw * STEP_H / BAT.eta, abs=1e-6)


def test_grid_import_is_ev_plus_battery_and_never_exports():
    sch, _, bat = _run(BAT)
    ev = sch.groupby("ts").power_kw.sum().reindex(bat.ts, fill_value=0.0).to_numpy()
    assert bat.grid_import_kw.to_numpy() == pytest.approx(ev + bat.charge_kw - bat.discharge_kw, abs=1e-6)
    assert bat.grid_import_kw.min() >= -1e-6


def test_battery_reduces_energy_cost():
    sessions, prices = _case()
    sch0, d0 = simulate_hub_lp(sessions, "h", _grid(150.0), "T1", prices, return_delivered=True)
    _, d1, bat = _run(BAT)
    assert d1.sum() == pytest.approx(d0.sum(), abs=1e-6)  # same energy delivered to vehicles
    eur_kwh = prices.set_index("ts").eur_per_mwh / 1000.0
    cost0 = (sch0.power_kw * STEP_H * sch0.ts.dt.floor("h").map(eur_kwh)).sum()
    cost1 = (bat.grid_import_kw * STEP_H * bat.ts.dt.floor("h").map(eur_kwh)).sum()
    # value the net change in stored energy at the cheap price so the initial charge is not credited for free
    d_soc = bat.soc_kwh.iloc[-1] - BAT.soc0_kwh
    assert cost1 - d_soc * 0.1 * BAT.eta < cost0 - 0.05


def test_battery_lifts_transformer_limited_peak():
    """With a tight transformer the battery covers part of the EV load, so more energy is served."""
    sessions = _sess([(f"c{i}", 0, 60, 15.0) for i in range(4)])
    grid = _grid(40.0)
    _, d0 = simulate_hub_lp(sessions, "h", grid, "T1", _prices(), return_delivered=True)
    _, d1, bat = simulate_hub_lp(sessions, "h", grid, "T1", _prices(), return_delivered=True, battery=BAT,
                                 return_battery=True)
    assert d1.sum() > d0.sum() + 1.0
    assert bat.discharge_kw.max() > 0


def test_plan_step_battery_empty_sessions_charges_when_cheap():
    price = np.r_[np.full(4, 0.05), np.full(4, 0.5)]
    _, _, ch, dis, soc = plan_step_battery(np.zeros(0), np.zeros((0, 8)), np.zeros(0), price,
                                           np.full(8, 100.0), BAT, 20.0)
    assert ch[:4].sum() > 0 and dis.sum() == pytest.approx(0.0, abs=1e-9)
    assert soc.max() <= BAT.capacity_kwh + 1e-6


def test_config_loading_and_validation():
    assert load_battery() is None  # configs/default.yaml has no battery section (read only)
    cfg = BatteryConfig.from_config({"battery": {"capacity_kwh": 10, "round_trip_efficiency": 0.8}})
    assert cfg.capacity_kwh == 10 and cfg.max_charge_kw == 50.0
    assert BatteryConfig.from_config({}) is None
    with pytest.raises(ValueError):
        BatteryConfig.from_config({"battery": {"bogus": 1}})
    with pytest.raises(ValueError):
        BatteryConfig(round_trip_efficiency=1.5)
