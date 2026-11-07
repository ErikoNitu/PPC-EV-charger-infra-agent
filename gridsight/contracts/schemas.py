"""Frozen data contracts (Phase 0). Change only via a `contract-change` PR approved by the lead.

Each contract = required columns + dtype kind + simple validators. Tables are pandas DataFrames.
Kinds: s=string, i=int, f=float, t=tz-aware UTC timestamp, b=bool. Nullable columns listed separately.
"""
from __future__ import annotations

import pandas as pd

# name -> (columns {col: kind}, nullable cols)
CONTRACTS: dict[str, tuple[dict[str, str], set[str]]] = {
    "sessions": (
        {"session_id": "s", "source": "s", "city": "s", "site_id": "s", "station_id": "s",
         "connect_ts": "t", "disconnect_ts": "t", "done_charging_ts": "t",
         "kwh_delivered": "f", "kwh_requested": "f", "requested_departure_ts": "t"},
        {"kwh_requested", "requested_departure_ts", "done_charging_ts"},
    ),
    "site_hourly": (
        {"site_id": "s", "ts": "t", "energy_kwh": "f", "n_sessions": "i", "data_quality_flag": "s"},
        set(),
    ),
    "stations": (
        {"station_id": "s", "city": "s", "lat": "f", "lon": "f", "max_power_kw": "f",
         "n_connectors": "i", "operator": "s", "source": "s"},
        {"operator"},
    ),
    "cells": (
        {"h3_id": "s", "city": "s", "population": "f", "poi_retail": "f", "poi_office": "f",
         "poi_restaurant": "f", "poi_parking": "f", "road_density": "f", "dist_main_road_m": "f",
         "existing_chargers": "i", "existing_power_kw": "f", "label_kwh": "f"},
        {"label_kwh"},
    ),
    "weather": ({"ts": "t", "temp_c": "f", "precip_mm": "f"}, set()),
    "prices": ({"ts": "t", "eur_per_mwh": "f"}, set()),
    "pv_profile": ({"ts": "t", "pv_kw_per_kwp": "f"}, set()),
    "grid_zones": (
        {"h3_id": "s", "transformer_id": "s", "rated_kva": "f", "base_load_profile_id": "s"}, set()),
    "forecast": (
        {"entity_id": "s", "ts": "t", "p10": "f", "p50": "f", "p90": "f",
         "model_version": "s", "is_fallback": "b"}, set()),
    "grid_check_result": (
        {"transformer_id": "s", "ts": "t", "loading_pct": "f", "min_voltage_pu": "f",
         "max_voltage_pu": "f", "headroom_kw": "f", "overload": "b", "voltage_violation": "b"},
        set()),
    "site_assessment": (
        {"h3_id": "s", "charger_type": "s", "score": "f", "score_breakdown": "s", "npv_eur": "f",
         "payback_years": "f", "feasible": "b", "confidence": "f"}, {"payback_years"}),
    "schedule": (
        {"hub_id": "s", "charger_id": "s", "ts": "t", "power_kw": "f", "binding_constraint": "s"},
        set()),
    "decision_record": (
        {"decision_id": "s", "ts": "t", "type": "s", "action": "s", "input_refs": "s",
         "forecast_refs": "s", "binding_constraint": "s", "confidence": "f", "status": "s",
         "explanation": "s"}, set()),
}

ALLOWED = {
    "decision_record": {"status": {"auto", "human_review"}},
    "sessions": {},
}


class ContractError(ValueError):
    pass


def _check_kind(series: pd.Series, kind: str) -> bool:
    s = series.dropna()
    if kind == "s":
        return all(isinstance(v, str) for v in s)
    if kind == "t":
        return s.empty or (pd.api.types.is_datetime64_any_dtype(s) and str(s.dt.tz) == "UTC")
    if kind == "i":
        return pd.api.types.is_integer_dtype(s)
    if kind == "f":
        return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
    if kind == "b":
        return pd.api.types.is_bool_dtype(s)
    raise ContractError(f"unknown kind {kind}")


def validate(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Raise ContractError if df violates the contract; return df unchanged otherwise."""
    cols, nullable = CONTRACTS[name]
    missing = set(cols) - set(df.columns)
    if missing:
        raise ContractError(f"{name}: missing columns {sorted(missing)}")
    for c, kind in cols.items():
        if c not in nullable and df[c].isna().any():
            raise ContractError(f"{name}.{c}: nulls not allowed")
        if not _check_kind(df[c], kind):
            raise ContractError(f"{name}.{c}: expected kind '{kind}', got {df[c].dtype}")
    for c, allowed in ALLOWED.get(name, {}).items():
        bad = set(df[c].unique()) - allowed
        if bad:
            raise ContractError(f"{name}.{c}: invalid values {sorted(bad)}")
    if name == "forecast" and not ((df.p10 <= df.p50) & (df.p50 <= df.p90)).all():
        raise ContractError("forecast: quantiles must satisfy p10 <= p50 <= p90")
    if name == "sessions":
        if (df.kwh_delivered < 0).any():
            raise ContractError("sessions: negative kwh_delivered")
        if (df.disconnect_ts < df.connect_ts).any():
            raise ContractError("sessions: disconnect before connect")
    return df
