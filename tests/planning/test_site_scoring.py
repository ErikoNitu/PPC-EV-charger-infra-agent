import json

import numpy as np
import pandas as pd
import pytest

from gridsight.contracts.config import load_config
from gridsight.contracts.schemas import validate
from gridsight.grid.network import PandapowerGrid
from gridsight.planning import finance
from gridsight.planning.site_scoring import WEIGHTS, SitePlanner
from gridsight.synthetic.generate import generate

TS = pd.date_range("2025-05-20", periods=24, freq="h", tz="UTC")


def _forecast(entity: str, p50: float, spread: float = 0.2, fallback: bool = False) -> pd.DataFrame:
    return pd.DataFrame({"entity_id": entity, "ts": TS, "p10": p50 * (1 - spread), "p50": p50,
                         "p90": p50 * (1 + spread), "model_version": "t", "is_fallback": fallback})


def _cell(h3_id: str, dist: float = 100.0, power: float = 0.0) -> dict:
    return dict(h3_id=h3_id, city="bucharest", population=5000.0, poi_retail=5.0, poi_office=5.0,
                poi_restaurant=5.0, poi_parking=2.0, road_density=5.0, dist_main_road_m=dist,
                existing_chargers=0, existing_power_kw=power, label_kwh=np.nan)


@pytest.fixture(scope="module")
def setup():
    zones = pd.DataFrame({
        "h3_id": ["big", "tiny", "far"], "transformer_id": ["TB", "TS", "TB"],
        "rated_kva": [1000.0, 100.0, 1000.0], "base_load_profile_id": ["synthetic_mixed"] * 3})
    grid = PandapowerGrid()
    grid.build(zones)
    cells = pd.DataFrame([_cell("big"), _cell("tiny"), _cell("far", dist=1900.0, power=180.0)])
    fc = pd.concat([_forecast("big", 20.0), _forecast("tiny", 20.0), _forecast("far", 20.0)])
    return SitePlanner(), cells, fc, grid


def test_output_matches_contract_and_covers_all_pairs(setup):
    planner, cells, fc, grid = setup
    out = planner.score(cells, fc, grid)
    validate("site_assessment", out)
    assert len(out) == 3 * len(load_config()["financial"]["charger_types"])
    assert out.confidence.between(0, 1).all()
    for raw in out.score_breakdown:
        assert set(json.loads(raw)["components"]) == set(WEIGHTS)


def test_infeasible_site_flagged_from_grid_headroom(setup):
    planner, cells, fc, grid = setup
    out = planner.score(cells, fc, grid).set_index(["h3_id", "charger_type"])
    assert not out.loc[("tiny", "DC150"), "feasible"]
    assert out.loc[("big", "DC150"), "feasible"]
    assert json.loads(out.loc[("tiny", "DC150"), "score_breakdown"])["components"]["grid"] == 0.0


def test_unknown_grid_zone_is_infeasible(setup):
    planner, _, _, grid = setup
    out = planner.score(pd.DataFrame([_cell("ghost")]), _forecast("ghost", 10.0), grid, ["AC22"])
    assert not out.feasible.iloc[0]
    assert json.loads(out.score_breakdown.iloc[0])["note"] == "no_grid_zone"


def test_cell_without_forecast_is_skipped(setup):
    planner, cells, fc, grid = setup
    out = planner.score(cells, fc[fc.entity_id == "big"], grid)
    assert set(out.h3_id) == {"big"}


def test_score_ranks_better_site_higher(setup):
    planner, cells, fc, grid = setup
    out = planner.score(cells, fc, grid, ["DC50"]).set_index("h3_id")
    assert out.loc["big", "score"] > out.loc["far", "score"]


def test_confidence_drops_with_wide_interval_and_fallback(setup):
    planner, cells, _, grid = setup
    one = cells.iloc[[0]]
    narrow = planner.score(one, _forecast("big", 20.0, 0.1), grid, ["AC22"]).confidence.iloc[0]
    wide = planner.score(one, _forecast("big", 20.0, 0.9), grid, ["AC22"]).confidence.iloc[0]
    fb = planner.score(one, _forecast("big", 20.0, 0.1, True), grid, ["AC22"]).confidence.iloc[0]
    assert wide < narrow and fb < narrow


def test_payback_null_when_never_pays_back(setup):
    planner, cells, _, grid = setup
    out = planner.score(cells.iloc[[0]], _forecast("big", 0.01), grid, ["DC150"])
    assert np.isnan(out.payback_years.iloc[0])
    assert out.npv_eur.iloc[0] < 0


def test_finance_reads_config_and_math():
    fin = load_config()["financial"]
    charger = fin["charger_types"]["DC50"]
    flows = finance.cash_flows(50_000.0, charger, fin)
    assert len(flows) == fin["horizon_years"] + 1 and flows[0] == -charger["capex_eur"]
    margin = fin["tariff_eur_per_kwh"] - finance.DEFAULTS["energy_cost_eur_per_kwh"]
    opex = charger["capex_eur"] * finance.DEFAULTS["opex_fraction_of_capex"]
    assert flows[1] == pytest.approx(50_000.0 * margin - opex)
    assert finance.npv(np.array([-100.0, 110.0]), 0.10) == pytest.approx(0.0)
    assert finance.payback_years(np.array([-100.0, 50.0, 100.0])) == pytest.approx(1.5)
    rich = {**fin, "tariff_eur_per_kwh": 0.9}
    assert finance.npv(finance.cash_flows(50_000.0, charger, rich), 0.08) > finance.npv(flows, 0.08)


def test_works_with_synthetic_generator_grid():
    d = generate()
    grid = PandapowerGrid()
    grid.build(d["grid_zones"])
    h3 = d["cells"].h3_id.iloc[0]
    out = SitePlanner().score(d["cells"].iloc[[0]], _forecast(h3, 15.0), grid, ["AC22"])
    validate("site_assessment", out)


def test_rescore_financials_matches_planner_and_reacts_to_capex(setup):
    """Dashboard what-if: unchanged assumptions reproduce the planner; higher capex lowers NPV."""
    import copy

    from gridsight.contracts.config import load_config
    from gridsight.planning.site_scoring import rescore_financials

    planner, cells, fc, grid = setup
    sa = planner.score(cells, fc, grid)
    fin = copy.deepcopy(load_config()["financial"])
    same = rescore_financials(sa, fin)
    pd.testing.assert_frame_equal(same, sa, check_exact=False, rtol=1e-9)
    fin["charger_types"]["DC50"]["capex_eur"] *= 2
    dearer = rescore_financials(sa, fin)
    dc = sa.charger_type == "DC50"
    assert (dearer.npv_eur[dc] < sa.npv_eur[dc]).all()
    assert (dearer.npv_eur[~dc] == sa.npv_eur[~dc]).all()
    assert (dearer.feasible == sa.feasible).all()


def test_zero_capex_can_be_scored_and_rescored(setup):
    from gridsight.planning.site_scoring import rescore_financials

    _, cells, fc, grid = setup
    cfg = load_config()
    cfg["financial"]["charger_types"]["AC22"]["capex_eur"] = 0.0
    sa = SitePlanner(cfg).score(cells, fc, grid, ["AC22"])
    assert np.isfinite(sa.score).all()
    assert (sa.payback_years == 0).all()
    pd.testing.assert_frame_equal(rescore_financials(sa, cfg["financial"]), sa)
