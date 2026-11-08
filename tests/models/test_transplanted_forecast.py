"""A replay changes output timestamps, not the trained model's calendar features."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gridsight.agent.real_data import shift_offset
from gridsight.explain.shap_explainer import LGBMExplainer
from gridsight.models.lgbm import LGBMQuantile, as_run_model
from gridsight.run import _load_model


class _CalendarSensitiveBooster:
    """An exact additive predictor makes clock and attribution mismatches visible."""

    def __init__(self, bias):
        self.bias = bias

    def predict(self, features, *, pred_contrib=False):
        coefficients = {"hour": 2.0, "dow": 3.0, "is_weekend": 7.0, "lag_24h": 0.1,
                        "temp_c": 0.2, "is_holiday": 11.0}
        values = features.fillna(0.0).to_numpy(dtype=float)
        weights = np.asarray([coefficients.get(name, 0.0) for name in features.columns])
        contributions = np.column_stack([values * weights, np.full(len(features), self.bias)])
        return contributions if pred_contrib else contributions.sum(axis=1)


def _model():
    model = LGBMQuantile(features="calendar_us", version="source-clock-fixture")
    model.models = {quantile: _CalendarSensitiveBooster(bias)
                    for quantile, bias in (("p10", 5.0), ("p50", 10.0), ("p90", 20.0))}
    return model


def _history(target):
    analogue = pd.Timestamp("2019-09-26T00:00:00Z")
    offset = shift_offset(target, analogue)
    source_start = target - offset
    hours = pd.date_range(source_start - pd.Timedelta(days=10), source_start - pd.Timedelta(hours=1), freq="h")
    history = pd.DataFrame({"site_id": "fixture", "ts": hours, "energy_kwh": hours.hour.astype(float),
                            "n_sessions": 1, "data_quality_flag": "ok"})
    weather = pd.DataFrame({"ts": pd.date_range(source_start, periods=24, freq="h"),
                            "temp_c": np.arange(24, dtype=float), "precip_mm": 0.0})
    return source_start, offset, history, weather


@pytest.mark.parametrize("target", ["2025-06-12T00:00:00Z", "2025-12-25T00:00:00Z"])
def test_transferred_prediction_and_shap_match_direct_source_clock(target):
    target = pd.Timestamp(target)
    source_start, offset, history, weather = _history(target)
    model = _model()
    model.update_history(history, weather)
    expected = model.predict(["fixture"], source_start)
    expected["ts"] += offset
    expected_shap = LGBMExplainer(model).explain_entity("fixture", source_start)
    shifted = history.assign(ts=history.ts + offset)
    before = shifted.copy(deep=True)
    adapter = as_run_model(model, time_offset=offset)
    targets = pd.date_range(target, periods=24, freq="h")
    for _ in range(2):
        pd.testing.assert_frame_equal(adapter(shifted, ["fixture"], targets), expected)
        assert LGBMExplainer(model, time_offset=offset).explain_entity("fixture", target) == expected_shap
    pd.testing.assert_frame_equal(shifted, before)
    pd.testing.assert_frame_equal(model._weather, weather)
    assert model._hist.ts.max() < source_start


def test_real_loader_restores_source_history_weather_and_explanation_clock(tmp_path, monkeypatch):
    target = pd.Timestamp("2025-06-12T00:00:00Z")
    source_start, offset, history, weather = _history(target)
    model = _model()
    model.update_history(history, weather)
    expected = model.predict(["fixture"], source_start)
    expected["ts"] += offset
    expected_shap = LGBMExplainer(model).explain_entity("fixture", source_start)
    data = {"site_hourly": history.assign(ts=history.ts + offset),
            "weather": weather.assign(ts=weather.ts + offset), "ops": SimpleNamespace(offset=offset)}
    history_before, weather_before = data["site_hourly"].copy(), data["weather"].copy()
    (tmp_path / "model_meta.json").write_text("{}")
    monkeypatch.setattr(LGBMQuantile, "load", lambda _: model)
    adapter, explainer, note = _load_model(tmp_path, data, None)
    actual = adapter(data["site_hourly"], ["fixture"], pd.date_range(target, periods=24, freq="h"))
    pd.testing.assert_frame_equal(actual, expected)
    assert explainer.explain_entity("fixture", target) == expected_shap
    assert "original source UTC calendar" in note
    pd.testing.assert_frame_equal(data["site_hourly"], history_before)
    pd.testing.assert_frame_equal(data["weather"], weather_before)


def test_zero_offset_retains_existing_adapter_and_explainer_behavior(tmp_path, monkeypatch):
    source_start, _, history, weather = _history(pd.Timestamp("2025-06-12T00:00:00Z"))
    model = _model()
    model.update_history(history, weather)
    expected = model.predict(["fixture"], source_start)
    expected_shap = LGBMExplainer(model).explain_entity("fixture", source_start)
    (tmp_path / "model_meta.json").write_text("{}")
    monkeypatch.setattr(LGBMQuantile, "load", lambda _: model)
    adapter, explainer, note = _load_model(tmp_path, {"site_hourly": history, "weather": weather}, None)
    pd.testing.assert_frame_equal(adapter(history, ["fixture"], pd.date_range(source_start, periods=24, freq="h")), expected)
    assert explainer.explain_entity("fixture", source_start) == expected_shap
    assert note == f"model: source-clock-fixture loaded from {tmp_path}"
