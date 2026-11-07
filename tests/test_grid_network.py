import pandas as pd
import pytest

from gridsight.contracts.schemas import validate
from gridsight.grid.network import PandapowerGrid
from gridsight.grid.profiles import base_load_kw, profile_ids
from gridsight.synthetic.generate import generate


@pytest.fixture(scope="module")
def grid():
    g = PandapowerGrid()
    g.build(generate()["grid_zones"])
    return g


def test_network_has_one_trafo_per_transformer(grid):
    assert len(grid.net.trafo) == 3
    assert len(grid.net.load) == 3
    assert len(grid.net.bus) == 4


def test_cell_and_site_mapping(grid):
    assert grid.transformer_for_cell("synthcell00") == "T0"
    assert grid.transformer_for_cell("synthcell04") == "T1"
    assert grid.transformer_for_site("site0", {"site0": "synthcell02"}) == "T2"
    assert sorted(grid.cells_of("T0")) == ["synthcell00", "synthcell03", "synthcell06", "synthcell09"]
    with pytest.raises(KeyError):
        grid.transformer_for_cell("nope")
    with pytest.raises(KeyError):
        grid.transformer_for_site("x", {})


def test_base_load_profiles():
    ts = pd.date_range("2025-05-20", periods=48, freq="h", tz="UTC")
    for pid in profile_ids():
        s = base_load_kw(pid, 630.0, ts)
        assert (s > 0).all() and s.max() <= 630.0
    with pytest.raises(KeyError):
        base_load_kw("bogus", 630.0, ts)


def test_base_load_table_and_powerflow(grid):
    ts = pd.date_range("2025-05-20", periods=24, freq="h", tz="UTC")
    bl = grid.base_load(ts)
    assert len(bl) == 3 * 24 and set(bl.transformer_id) == {"T0", "T1", "T2"}
    peak = bl[bl.ts == ts[18]].set_index("transformer_id").base_load_kw
    grid.apply_load(peak.to_dict())
    net = grid.run_powerflow()
    assert net.res_bus.vm_pu.between(0.9, 1.1).all()
    assert (net.res_trafo.loading_percent > 0).all()


def test_build_rejects_inconsistent_zones():
    z = generate()["grid_zones"].copy()
    z.loc[0, "rated_kva"] = 999.0
    with pytest.raises(ValueError):
        PandapowerGrid().build(z)
    z2 = generate()["grid_zones"]
    with pytest.raises(ValueError):
        PandapowerGrid().build(pd.concat([z2, z2.iloc[:1]], ignore_index=True))


def _extra(kw, ts):
    return pd.DataFrame({"transformer_id": ["T0"], "ts": [ts], "extra_load_kw": [kw]})


def test_check_clean_case(grid):
    ts = pd.Timestamp("2025-05-20 03:00", tz="UTC")
    out = grid.check(_extra(5.0, ts))
    validate("grid_check_result", out)
    assert len(out) == 3 and set(out.transformer_id) == {"T0", "T1", "T2"}
    assert not out.overload.any() and not out.voltage_violation.any()
    assert (out.headroom_kw > 0).all()
    assert (out.min_voltage_pu == out.max_voltage_pu).all()


def test_check_violation_case(grid):
    ts = pd.Timestamp("2025-05-20 18:00", tz="UTC")
    out = grid.check(_extra(2000.0, ts)).set_index("transformer_id")
    assert out.loc["T0", "overload"] and out.loc["T0", "loading_pct"] > 100
    assert out.loc["T0", "headroom_kw"] == 0.0
    assert not out.loc["T1", "overload"] and not out.loc["T1", "voltage_violation"]


def test_check_voltage_violation_with_tight_band():
    cfg = {"grid": {"max_loading_pct": 100, "voltage_pu": [0.999, 1.05]}}
    g = PandapowerGrid(cfg)
    g.build(generate()["grid_zones"])
    ts = pd.Timestamp("2025-05-20 18:00", tz="UTC")
    assert g.check(_extra(100.0, ts)).voltage_violation.any()


def test_check_deterministic_and_headroom_consistent(grid):
    ts = pd.Timestamp("2025-05-20 18:00", tz="UTC")
    a, b = grid.check(_extra(50.0, ts)), grid.check(_extra(50.0, ts))
    pd.testing.assert_frame_equal(a, b)
    base = grid.check(_extra(0.0, ts)).set_index("transformer_id")
    full = grid.check(_extra(base.loc["T0", "headroom_kw"], ts)).set_index("transformer_id")
    assert full.loc["T0", "loading_pct"] == pytest.approx(100.0, abs=3.0)  # linear estimate; losses are quadratic


def test_check_rejects_bad_input(grid):
    ts = pd.Timestamp("2025-05-20 03:00", tz="UTC")
    with pytest.raises(ValueError):
        grid.check(_extra(-1.0, ts))
    with pytest.raises(KeyError):
        grid.check(pd.DataFrame({"transformer_id": ["X"], "ts": [ts], "extra_load_kw": [1.0]}))
