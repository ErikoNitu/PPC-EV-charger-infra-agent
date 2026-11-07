"""Edge-case tests for grid network and base-load profiles (GRI-29). Inline zones only; no network."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gridsight.contracts.schemas import ContractError
from gridsight.grid.network import PandapowerGrid
from gridsight.grid.profiles import POWER_FACTOR, base_load_kw, profile_ids


def _zones():
    return pd.DataFrame({
        "h3_id": ["8a1", "8a2", "8a3"],
        "transformer_id": ["T1", "T1", "T2"],
        "rated_kva": [400.0, 400.0, 250.0],
        "base_load_profile_id": ["synthetic_residential", "synthetic_residential", "synthetic_commercial"],
    })


@pytest.fixture()
def grid():
    g = PandapowerGrid()
    g.build(_zones())
    return g


# --- profiles ----------------------------------------------------------------------------

def test_profile_ids_are_the_three_documented_shapes_sorted():
    assert profile_ids() == ["synthetic_commercial", "synthetic_mixed", "synthetic_residential"]


def test_base_load_peak_matches_fraction_times_rating_times_pf():
    ts = pd.DatetimeIndex(["2025-06-03 18:00"], tz="UTC")  # Tuesday, residential peak hour
    kw = base_load_kw("synthetic_residential", 400.0, ts).iloc[0]
    assert kw == pytest.approx(1.0 * 0.6 * 400.0 * POWER_FACTOR)


def test_weekend_base_load_is_ten_percent_lower():
    weekday = pd.DatetimeIndex(["2025-06-03 12:00"], tz="UTC")  # Tuesday
    weekend = pd.DatetimeIndex(["2025-06-07 12:00"], tz="UTC")  # Saturday
    a = base_load_kw("synthetic_mixed", 250.0, weekday).iloc[0]
    b = base_load_kw("synthetic_mixed", 250.0, weekend).iloc[0]
    assert b == pytest.approx(0.9 * a)


def test_base_load_scales_with_peak_fraction_and_keeps_index():
    ts = pd.date_range("2025-06-03", periods=24, freq="h", tz="UTC")
    s1 = base_load_kw("synthetic_commercial", 100.0, ts, peak_fraction=0.3)
    s2 = base_load_kw("synthetic_commercial", 100.0, ts, peak_fraction=0.6)
    np.testing.assert_allclose(s2.to_numpy(), 2 * s1.to_numpy())
    assert list(s1.index) == list(ts) and s1.name == "base_load_kw"


def test_unknown_profile_id_lists_known_profiles():
    with pytest.raises(KeyError, match="synthetic_residential"):
        base_load_kw("no_such_profile", 100.0, pd.DatetimeIndex(["2025-06-03"], tz="UTC"))


# --- network build and mapping -----------------------------------------------------------

def test_build_creates_one_lv_bus_and_trafo_per_transformer(grid):
    assert sorted(grid.transformers.index) == ["T1", "T2"]
    assert len(grid.net.trafo) == 2
    assert len(grid.net.bus) == 1 + 2  # MV plus one LV bus per transformer


def test_build_rejects_missing_required_column():
    bad = _zones().drop(columns=["rated_kva"])
    with pytest.raises(ContractError, match="rated_kva"):
        PandapowerGrid().build(bad)


def test_build_rejects_transformer_with_two_profiles():
    bad = _zones()
    bad.loc[1, "base_load_profile_id"] = "synthetic_mixed"
    with pytest.raises(ValueError, match="one base-load profile"):
        PandapowerGrid().build(bad)


def test_rebuild_replaces_the_network(grid):
    grid.build(_zones().iloc[[2]].reset_index(drop=True))
    assert list(grid.transformers.index) == ["T2"]
    assert len(grid.net.trafo) == 1


def test_cells_and_transformer_lookup(grid):
    assert grid.transformer_for_cell("8a2") == "T1"
    assert sorted(grid.cells_of("T1")) == ["8a1", "8a2"]
    assert grid.cells_of("T9") == []


def test_unknown_cell_raises_key_error(grid):
    with pytest.raises(KeyError, match="not in any grid zone"):
        grid.transformer_for_cell("zz")


def test_site_mapping_requires_a_cell_assignment(grid):
    assert grid.transformer_for_site("hub1", {"hub1": "8a3"}) == "T2"
    with pytest.raises(KeyError, match="no cell assigned"):
        grid.transformer_for_site("hub2", {"hub1": "8a3"})


def test_base_load_table_has_one_row_per_transformer_and_step(grid):
    ts = pd.date_range("2025-06-03", periods=6, freq="h", tz="UTC")
    tbl = grid.base_load(ts)
    assert len(tbl) == 2 * 6
    assert set(tbl.transformer_id) == {"T1", "T2"}
    assert tbl.base_load_kw.notna().all()


# --- load application and power flow -----------------------------------------------------

def test_apply_load_sets_active_and_reactive_power(grid):
    grid.apply_load({"T1": 200.0, "T2": 0.0})
    load = grid.net.load.set_index("name")
    assert load.loc["T1", "p_mw"] == pytest.approx(0.2)
    expected_q = 200.0 * ((1 / POWER_FACTOR**2 - 1) ** 0.5) / 1000.0
    assert load.loc["T1", "q_mvar"] == pytest.approx(expected_q)


def test_apply_load_rejects_unknown_transformer(grid):
    with pytest.raises(KeyError, match="unknown transformer"):
        grid.apply_load({"T404": 10.0})


@pytest.mark.parametrize("call", ["base_load", "apply_load", "run_powerflow", "cells_of"])
def test_methods_need_build_first(call):
    g = PandapowerGrid()
    with pytest.raises(RuntimeError, match="build"):
        if call == "base_load":
            g.base_load(pd.DatetimeIndex(["2025-06-03"], tz="UTC"))
        elif call == "apply_load":
            g.apply_load({"T1": 1.0})
        elif call == "run_powerflow":
            g.run_powerflow()
        else:
            g.cells_of("T1")


def test_powerflow_converges_and_gives_lv_voltages_near_unity(grid):
    grid.apply_load({"T1": 100.0, "T2": 50.0})
    net = grid.run_powerflow()
    lv = net.res_bus.loc[net.bus.name.str.startswith("LV_")]
    assert lv.vm_pu.notna().all()
    assert (lv.vm_pu > 0.9).all() and (lv.vm_pu < 1.1).all()


def test_non_converging_powerflow_is_a_violation_not_a_crash():
    """GRI-50: a tiny transformer with a huge extra load makes pandapower diverge; check must not raise."""
    from gridsight.grid.network import PandapowerGrid

    zones = pd.DataFrame(dict(h3_id=["c0"], transformer_id=["T0"], rated_kva=[30.0],
                              base_load_profile_id=["synthetic_residential"]))
    g = PandapowerGrid()
    g.build(zones)
    ts = pd.date_range("2099-01-01", periods=2, freq="h", tz="UTC")
    res = g.check(pd.DataFrame(dict(transformer_id="T0", ts=ts, extra_load_kw=[0.0, 5000.0])))
    assert not res.overload.iloc[0]
    bad = res.iloc[1]
    assert bad.overload and bad.voltage_violation and bad.headroom_kw == 0.0 and bad.loading_pct > 100
