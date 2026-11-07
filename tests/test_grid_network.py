import pandas as pd
import pytest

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
