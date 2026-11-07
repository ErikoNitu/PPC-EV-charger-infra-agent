"""City time-series CLI tests: source modules are patched; no network."""
from __future__ import annotations

import pandas as pd

from gridsight.data import fetch_city_series as fcs


def _series(col):
    ts = pd.date_range("2099-01-01", periods=3, freq="h", tz="UTC")
    return pd.DataFrame({"ts": ts, col: [1.0, 2.0, 3.0]})


def _patch(monkeypatch, calls):
    monkeypatch.setattr(fcs, "fetch_weather", lambda *a, **k: calls.append("wx") or
                        _series("temp_c").assign(precip_mm=0.0))
    monkeypatch.setattr(fcs, "fetch_pv_profile", lambda *a, **k: calls.append("pv") or _series("pv_kw_per_kwp"))
    monkeypatch.setattr(fcs, "fetch_opcom_day_ahead", lambda *a, **k: calls.append("px") or _series("eur_per_mwh"))


def test_bbox_centre():
    assert fcs.bbox_centre([44.33, 25.97, 44.55, 26.23]) == (44.44, 26.1)


def test_opcom_is_opt_in(tmp_path, monkeypatch):
    calls: list[str] = []
    _patch(monkeypatch, calls)
    fcs.main(["--out", str(tmp_path)])
    assert calls == ["wx", "pv"]
    assert {p.name for p in tmp_path.iterdir()} == {"weather_bucharest.parquet", "pv_profile_bucharest.parquet"}


def test_opcom_env_switch(tmp_path, monkeypatch):
    calls: list[str] = []
    _patch(monkeypatch, calls)
    monkeypatch.setenv(fcs.OPCOM_ENV, "1")
    fcs.main(["--out", str(tmp_path)])
    assert calls == ["wx", "pv", "px"]


def test_with_opcom_writes_prices(tmp_path, monkeypatch):
    calls: list[str] = []
    _patch(monkeypatch, calls)
    fcs.main(["--out", str(tmp_path), "--with-opcom"])
    assert calls == ["wx", "pv", "px"]
    assert len(pd.read_parquet(tmp_path / "prices_opcom.parquet")) == 3
