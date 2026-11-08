"""Partial model responses cannot silently remove demand or double-count a site/hour."""
import numpy as np
import pandas as pd
import pytest

from gridsight.agent.validation import repair_forecast


@pytest.fixture
def forecasts():
    timestamps = pd.date_range("2025-06-12", periods=2, freq="h", tz="UTC")
    baseline = pd.DataFrame([{"entity_id": site, "ts": ts, "p10": 4.0, "p50": 5.0, "p90": 6.0,
                              "model_version": "baseline", "is_fallback": True}
                             for site in ("a", "b") for ts in timestamps])
    model = baseline.assign(p10=9.0, p50=10.0, p90=11.0, model_version="model", is_fallback=False)
    return baseline, model


def test_complete_valid_model_output_is_preserved(forecasts):
    baseline, model = forecasts
    original = model.copy(deep=True)
    repaired, issues = repair_forecast(model, baseline)
    pd.testing.assert_frame_equal(repaired, original)
    pd.testing.assert_frame_equal(model, original)
    assert issues == []


@pytest.mark.parametrize("rows", [[], [0], [0, 2, 3]])
def test_missing_hours_or_sites_get_explicit_baseline_rows(forecasts, rows):
    baseline, model = forecasts
    repaired, issues = repair_forecast(model.iloc[rows], baseline)
    assert repaired[["entity_id", "ts"]].equals(baseline[["entity_id", "ts"]])
    assert repaired.p50.tolist() == [10.0 if row in rows else 5.0 for row in range(len(baseline))]
    assert repaired.is_fallback.tolist() == [row not in rows for row in range(len(baseline))]
    assert issues[0]["kind"] == "forecast_rows_replaced"
    assert issues[0]["rows"] == len(baseline) - len(rows)


def test_duplicate_keys_replace_the_ambiguous_prediction_once(forecasts):
    baseline, model = forecasts
    duplicated = pd.concat([model, model.iloc[[0]].assign(p50=10.5)])
    repaired, issues = repair_forecast(duplicated, baseline)
    assert not repaired.duplicated(["entity_id", "ts"]).any()
    assert len(repaired) == len(baseline)
    assert repaired.p50.tolist() == [5.0, 10.0, 10.0, 10.0]
    assert repaired.is_fallback.tolist() == [True, False, False, False]
    assert issues[0]["rows"] == 1


@pytest.mark.parametrize("change", [
    lambda frame: frame.assign(entity_id="unknown"),
    lambda frame: frame.assign(ts=frame.ts + pd.Timedelta(days=1)),
    lambda frame: frame.assign(ts=frame.ts.dt.tz_localize(None)),
    lambda frame: frame.assign(ts=frame.ts.astype(str)),
    lambda frame: frame.assign(ts=pd.NaT),
    lambda frame: frame.assign(entity_id=None),
])
def test_unexpected_or_malformed_keys_reject_response_to_complete_baseline(forecasts, change):
    baseline, model = forecasts
    repaired, issues = repair_forecast(change(model), baseline)
    pd.testing.assert_frame_equal(repaired, baseline)
    assert issues[0]["kind"] == "forecast_contract"


def test_invalid_quantiles_replace_only_affected_known_rows(forecasts):
    baseline, model = forecasts
    model.loc[1, "p90"] = np.inf
    repaired, issues = repair_forecast(model, baseline)
    assert repaired.p50.tolist() == [10.0, 5.0, 10.0, 10.0]
    assert repaired.is_fallback.tolist() == [False, True, False, False]
    assert issues[0]["rows"] == 1


def test_invalid_prediction_metadata_gets_consistent_contract_fallback(forecasts):
    baseline, model = forecasts
    repaired, issues = repair_forecast(model.assign(is_fallback="false"), baseline)
    pd.testing.assert_frame_equal(repaired, baseline)
    assert issues[0]["kind"] == "forecast_contract"
