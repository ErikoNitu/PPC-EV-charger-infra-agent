import json

import h3
import pandas as pd
import pytest

from gridsight.contracts.config import load_config
from gridsight.contracts.schemas import validate
from gridsight.planning.portfolio import _distance_matrix_m, compare, greedy_select, ilp_select

TYPES = load_config()["financial"]["charger_types"]


def _row(cell, ctype, score, npv, feasible=True, headroom=1000.0):
    return dict(h3_id=cell, charger_type=ctype, score=score,
                score_breakdown=json.dumps({"min_headroom_kw": headroom}), npv_eur=npv,
                payback_years=3.0, feasible=feasible, confidence=0.8)


ORIGIN = h3.latlng_to_cell(44.43, 26.10, 8)
NEIGH = sorted(h3.grid_ring(ORIGIN, 1))[0]
FAR1 = sorted(h3.grid_ring(ORIGIN, 4))[0]
FAR2 = sorted(h3.grid_ring(ORIGIN, 8))[0]


def _df(rows):
    df = pd.DataFrame(rows)
    validate("site_assessment", df)
    return df


def test_budget_binds_and_ilp_beats_greedy():
    # Greedy takes the top score (DC50) and cannot afford a second site; ILP picks the two AC22.
    df = _df([_row(ORIGIN, "DC50", 90, 100_000), _row(FAR1, "AC22", 80, 60_000), _row(FAR2, "AC22", 70, 60_000)])
    dc50, ac22 = TYPES["DC50"]["capex_eur"], TYPES["AC22"]["capex_eur"]
    budget = dc50 + 0.5 * ac22   # DC50 alone fits, DC50 plus any AC22 does not, two AC22 fit
    assert 2 * ac22 <= budget
    g, i = greedy_select(df, budget, 3), ilp_select(df, budget, 3)
    assert g.npv_eur.sum() == 100_000 and i.npv_eur.sum() == 120_000
    cmp = compare(df, budget, 3).set_index("method")
    assert cmp.loc["ilp", "objective_npv_eur"] > cmp.loc["greedy", "objective_npv_eur"]
    assert (cmp.runtime_s >= 0).all()
    assert (cmp.capex_eur <= budget).all()
    for sel in (g, i):
        assert sum(TYPES[t]["capex_eur"] for t in sel.charger_type) <= budget


def test_infeasible_site_never_selected_even_with_top_score():
    df = _df([_row(ORIGIN, "DC50", 99, 500_000, feasible=False), _row(FAR1, "DC50", 50, 10_000)])
    for fn in (ilp_select, greedy_select):
        assert list(fn(df, 1e9, 5).h3_id) == [FAR1]


def test_min_distance_and_one_type_per_cell():
    df = _df([_row(ORIGIN, "DC50", 90, 90_000), _row(ORIGIN, "AC22", 85, 20_000),
              _row(NEIGH, "DC50", 80, 80_000), _row(FAR1, "AC22", 10, 5_000)])
    cfg = {**load_config(), "planning": {"min_site_distance_m": 2000.0}}
    for fn in (ilp_select, greedy_select):
        sel = fn(df, 1e9, 5, config=cfg)
        assert len(sel) == len(set(sel.h3_id))
        cells = list(sel.h3_id)
        d = _distance_matrix_m(cells)
        assert all(d[a, b] >= 2000 for a in range(len(cells)) for b in range(a))
    assert set(ilp_select(df, 1e9, 5, config=cfg).h3_id) == {ORIGIN, FAR1}


def test_transformer_capacity_limits_total_power():
    # headroom before new load = min_headroom_kw + power_kw = 60 + 50 = 110 kW; two DC50 need 100 kW
    df = _df([_row(ORIGIN, "DC50", 90, 90_000, headroom=60.0), _row(FAR1, "DC50", 80, 80_000, headroom=60.0)])
    shared = {ORIGIN: "T1", FAR1: "T1"}
    for fn in (ilp_select, greedy_select):
        assert len(fn(df, 1e9, 5, transformer_of=shared)) == 2
    tight = _df([_row(ORIGIN, "DC50", 90, 90_000, headroom=10.0), _row(FAR1, "DC50", 80, 80_000, headroom=10.0)])
    for fn in (ilp_select, greedy_select):   # 60 kW available per transformer: one DC50 only
        assert len(fn(tight, 1e9, 5, transformer_of=shared)) == 1
        assert len(fn(tight, 1e9, 5)) == 2


def test_n_sites_cap_and_determinism():
    df = _df([_row(ORIGIN, "AC22", 5, 10_000), _row(FAR1, "AC22", 5, 10_000), _row(FAR2, "AC22", 5, 10_000)])
    shuffled = df.sample(frac=1, random_state=3)
    a, b = ilp_select(df, 1e9, 2), ilp_select(shuffled, 1e9, 2)
    assert len(a) == 2
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(greedy_select(df, 1e9, 2), greedy_select(shuffled, 1e9, 2))


def test_empty_when_nothing_feasible():
    df = _df([_row(ORIGIN, "AC22", 5, 10_000, feasible=False)])
    assert ilp_select(df, 1e9, 3).empty and greedy_select(df, 1e9, 3).empty
    with pytest.raises(Exception):
        ilp_select(df.drop(columns="score"), 1e9, 3)


@pytest.mark.parametrize("select", [ilp_select, greedy_select])
def test_zero_spacing_still_allows_only_one_type_per_cell(select):
    df = _df([_row(ORIGIN, "AC22", 90, 20_000), _row(ORIGIN, "DC50", 80, 30_000)])
    cfg = {**load_config(), "planning": {"min_site_distance_m": 0.0}}
    assert len(select(df, 1e9, 3, config=cfg)) == 1


@pytest.mark.parametrize("select", [ilp_select, greedy_select])
def test_manual_selection_is_included_and_cannot_bypass_constraints(select):
    df = _df([_row(ORIGIN, "AC22", 90, 20_000), _row(FAR1, "AC22", 10, 1_000)])
    required = [(FAR1, "AC22")]
    sel = select(df, 1e9, 1, required=required)
    assert list(sel.h3_id) == [FAR1]
    with pytest.raises(ValueError, match="budget|constraints"):
        select(df, 1.0, 1, required=required)
