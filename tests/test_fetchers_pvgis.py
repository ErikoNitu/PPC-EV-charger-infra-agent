"""PVGIS fetcher tests (GRI-14). Inline synthetic fixtures only; no network access."""
from __future__ import annotations

import pandas as pd
import pytest

from gridsight.contracts.schemas import ContractError
from gridsight.data.pvgis import parse_seriescalc_csv, request_params

FIXTURE = """Latitude (decimal degrees):\t44.440
Longitude (decimal degrees):\t26.100
Radiation database:\tPVGIS-SARAH3

Nominal power of the PV system (c-Si) (kWp):\t1.0
System losses (%):\t14.0
time,P,G(i),H_sun,T2m,WS10m,Int
20990101:0010,0.0,0.0,0.0,-2.71,1.45,0.0
20990101:0110,0.0,0.0,0.0,-3.03,1.52,0.0
20990101:0610,1.58,9.0,1.92,-2.36,2.28,0.0
20990101:0710,93.63,149.01,9.99,-1.0,2.0,0.0


PVGIS (c) European Union, 2001-2026
"""


def test_request_params_enable_pv_output_in_csv():
    params = request_params(44.44, 26.10, 2020, 2020, peakpower_kw=1.0, loss_pct=14.0)
    assert params["pvcalculation"] == 1
    assert params["peakpower"] == 1.0
    assert params["loss"] == 14.0
    assert params["outputformat"] == "csv"
    assert params["startyear"] == 2020 and params["endyear"] == 2020


def test_parse_fixture_maps_watts_to_kw_per_kwp():
    df = parse_seriescalc_csv(FIXTURE, peakpower_kw=1.0)
    assert list(df.columns) == ["ts", "pv_kw_per_kwp"]
    assert len(df) == 4
    assert str(df["ts"].dt.tz) == "UTC"
    assert df["ts"].iloc[2] == pd.Timestamp("2099-01-01 06:00", tz="UTC")
    assert df["pv_kw_per_kwp"].iloc[3] == pytest.approx(0.09363)


def test_peakpower_scaling_divides_by_installed_kw():
    df = parse_seriescalc_csv(FIXTURE, peakpower_kw=2.0)
    assert df["pv_kw_per_kwp"].iloc[3] == pytest.approx(0.09363 / 2)


def test_footer_is_not_parsed_as_data():
    df = parse_seriescalc_csv(FIXTURE)
    assert len(df) == 4


def test_missing_header_raises():
    with pytest.raises(ContractError):
        parse_seriescalc_csv("no header here\n1,2,3\n")


def test_response_without_rows_raises():
    with pytest.raises(ContractError):
        parse_seriescalc_csv("time,P,G(i)\n\n")
