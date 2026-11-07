"""Schema tests for the Phase 1 contracts (GRI-29).

The expected tables below are transcribed from gridsight/contracts/README.md. These tests fail when the
code-side `CONTRACTS` drifts from the documented contract. They do not change the contract.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gridsight.contracts.schemas import ALLOWED, CONTRACTS, ContractError, validate

# name -> ({column: kind}, nullable columns), from contracts/README.md
README_CONTRACTS = {
    "sessions": ({"session_id": "s", "source": "s", "city": "s", "site_id": "s", "station_id": "s",
                  "connect_ts": "t", "disconnect_ts": "t", "done_charging_ts": "t", "kwh_delivered": "f",
                  "kwh_requested": "f", "requested_departure_ts": "t"},
                 {"done_charging_ts", "kwh_requested", "requested_departure_ts"}),
    "site_hourly": ({"site_id": "s", "ts": "t", "energy_kwh": "f", "n_sessions": "i",
                     "data_quality_flag": "s"}, set()),
    "stations": ({"station_id": "s", "city": "s", "lat": "f", "lon": "f", "max_power_kw": "f",
                  "n_connectors": "i", "operator": "s", "source": "s"}, {"operator"}),
    "cells": ({"h3_id": "s", "city": "s", "population": "f", "poi_retail": "f", "poi_office": "f",
               "poi_restaurant": "f", "poi_parking": "f", "road_density": "f", "dist_main_road_m": "f",
               "existing_chargers": "i", "existing_power_kw": "f", "label_kwh": "f"}, {"label_kwh"}),
    "weather": ({"ts": "t", "temp_c": "f", "precip_mm": "f"}, set()),
    "prices": ({"ts": "t", "eur_per_mwh": "f"}, set()),
    "pv_profile": ({"ts": "t", "pv_kw_per_kwp": "f"}, set()),
    "grid_zones": ({"h3_id": "s", "transformer_id": "s", "rated_kva": "f", "base_load_profile_id": "s"}, set()),
    "forecast": ({"entity_id": "s", "ts": "t", "p10": "f", "p50": "f", "p90": "f", "model_version": "s",
                  "is_fallback": "b"}, set()),
    "grid_check_result": ({"transformer_id": "s", "ts": "t", "loading_pct": "f", "min_voltage_pu": "f",
                           "max_voltage_pu": "f", "headroom_kw": "f", "overload": "b",
                           "voltage_violation": "b"}, set()),
    "site_assessment": ({"h3_id": "s", "charger_type": "s", "score": "f", "score_breakdown": "s",
                         "npv_eur": "f", "payback_years": "f", "feasible": "b", "confidence": "f"},
                        {"payback_years"}),
    "schedule": ({"hub_id": "s", "charger_id": "s", "ts": "t", "power_kw": "f", "binding_constraint": "s"}, set()),
    "decision_record": ({"decision_id": "s", "ts": "t", "type": "s", "action": "s", "input_refs": "s",
                         "forecast_refs": "s", "binding_constraint": "s", "confidence": "f", "status": "s",
                         "explanation": "s"}, set()),
}


def test_code_defines_exactly_the_documented_contracts():
    assert set(CONTRACTS) == set(README_CONTRACTS) and len(CONTRACTS) == 13


@pytest.mark.parametrize("name", sorted(README_CONTRACTS))
def test_contract_columns_kinds_and_nullability_match_readme(name):
    cols, nullable = README_CONTRACTS[name]
    code_cols, code_nullable = CONTRACTS[name]
    assert code_cols == cols
    assert code_nullable == nullable


def test_decision_status_allows_only_auto_and_human_review():
    assert ALLOWED["decision_record"]["status"] == {"auto", "human_review"}


def test_every_timestamp_column_is_a_utc_timestamp_kind():
    for name, (cols, _) in CONTRACTS.items():
        for col, kind in cols.items():
            if col == "ts" or col.endswith("_ts"):
                assert kind == "t", f"{name}.{col}"


# --- kind enforcement -----------------------------------------------------------------------

def _schedule(**over):
    base = dict(hub_id=["h"], charger_id=["c"], ts=[pd.Timestamp("2025-06-12", tz="UTC")], power_kw=[1.0],
                binding_constraint=["none"])
    base.update(over)
    return pd.DataFrame(base)


def test_valid_schedule_row_passes():
    validate("schedule", _schedule())


def test_int_kind_rejects_float_column():
    df = pd.DataFrame({"site_id": ["s"], "ts": [pd.Timestamp("2025-06-12", tz="UTC")], "energy_kwh": [1.0],
                       "n_sessions": [1.5], "data_quality_flag": ["ok"]})
    with pytest.raises(ContractError, match="n_sessions"):
        validate("site_hourly", df)


def test_bool_kind_rejects_integer_flags():
    df = pd.DataFrame({"entity_id": ["s"], "ts": [pd.Timestamp("2025-06-12", tz="UTC")], "p10": [0.0],
                       "p50": [1.0], "p90": [2.0], "model_version": ["v"], "is_fallback": [1]})
    with pytest.raises(ContractError, match="is_fallback"):
        validate("forecast", df)


def test_float_kind_rejects_bool_column():
    with pytest.raises(ContractError, match="power_kw"):
        validate("schedule", _schedule(power_kw=[True]))


def test_timestamp_in_local_zone_is_rejected():
    local = pd.Timestamp("2025-06-12 06:00", tz="Europe/Bucharest")
    with pytest.raises(ContractError, match="ts"):
        validate("schedule", _schedule(ts=[local]))


def test_forecast_quantile_order_is_enforced_per_row():
    df = pd.DataFrame({"entity_id": ["s", "s"], "ts": pd.date_range("2025-06-12", periods=2, freq="h", tz="UTC"),
                       "p10": [0.0, 2.0], "p50": [1.0, 1.0], "p90": [2.0, 3.0], "model_version": ["v", "v"],
                       "is_fallback": [True, True]})
    with pytest.raises(ContractError, match="p10 <= p50 <= p90"):
        validate("forecast", df)


def test_decision_record_rejects_unknown_status():
    df = pd.DataFrame({"decision_id": ["d0"], "ts": [pd.Timestamp("2025-06-12", tz="UTC")], "type": ["schedule"],
                       "action": ["a"], "input_refs": ["[]"], "forecast_refs": ["[]"],
                       "binding_constraint": ["none"], "confidence": [0.5], "status": ["approved"],
                       "explanation": ["{}"]})
    with pytest.raises(ContractError, match="status"):
        validate("decision_record", df)


def test_site_assessment_payback_may_be_null_but_other_fields_may_not():
    row = dict(h3_id=["8a1"], charger_type=["AC22"], score=[0.5], score_breakdown=["{}"], npv_eur=[1.0],
               payback_years=[np.nan], feasible=[True], confidence=[0.7])
    validate("site_assessment", pd.DataFrame(row))
    with pytest.raises(ContractError, match="npv_eur"):
        validate("site_assessment", pd.DataFrame({**row, "npv_eur": [np.nan]}))
