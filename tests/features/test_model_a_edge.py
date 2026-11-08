"""Edge-case tests for the Model A feature pipeline (GRI-29). Inline synthetic history only; no network."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from gridsight.features.model_a import FEATURE_COLUMNS, build_features, build_training_frame

START = pd.Timestamp("2025-05-20 00:00", tz="UTC")  # Tuesday


def _hourly(site, start, periods, value_fn):
    ts = pd.date_range(start, periods=periods, freq="h", tz="UTC")
    return pd.DataFrame({"site_id": site, "ts": ts, "energy_kwh": [value_fn(t) for t in ts],
                         "n_sessions": 1, "data_quality_flag": "ok"})


@pytest.fixture()
def history():
    # 30 days of hourly energy for two sites; energy depends on the hour so lags are checkable.
    fn = lambda t: float(t.hour + 100 * (t.dayofyear % 7))  # noqa: E731
    return pd.concat([
        _hourly("s0", "2025-04-21", 24 * 30, fn),
        _hourly("s1", "2025-04-21", 24 * 30, lambda t: 2.0 * fn(t)),
    ], ignore_index=True)


@pytest.fixture()
def weather():
    ts = pd.date_range("2025-05-19", periods=24 * 5, freq="h", tz="UTC")
    return pd.DataFrame({"ts": ts, "temp_c": np.arange(len(ts), dtype=float), "precip_mm": 0.0})


# --- output shape ------------------------------------------------------------------------

def test_columns_are_entity_ts_plus_feature_columns(history, weather):
    f = build_features(history, weather, ["s0"], START, 24)
    assert list(f.columns) == ["entity_id", "ts"] + FEATURE_COLUMNS


def test_one_row_per_site_and_horizon_hour(history, weather):
    f = build_features(history, weather, ["s0", "s1"], START, 6)
    assert len(f) == 12
    assert f.groupby("entity_id").size().to_dict() == {"s0": 6, "s1": 6}
    assert f.ts.min() == START and f.ts.max() == START + pd.Timedelta(hours=5)


def test_calendar_features_for_a_saturday_start(history, weather):
    sat = pd.Timestamp("2025-05-17 00:00", tz="UTC")
    f = build_features(history, weather, ["s0"], sat, 1)
    assert f.dow.iloc[0] == 5 and f.is_weekend.iloc[0] == 1 and f.hour.iloc[0] == 0


def test_tuesday_start_is_not_weekend(history, weather):
    f = build_features(history, weather, ["s0"], START, 1)
    assert f.dow.iloc[0] == 1 and f.is_weekend.iloc[0] == 0


# --- weather -----------------------------------------------------------------------------

def test_weather_none_gives_nan_weather_features(history):
    f = build_features(history, None, ["s0"], START, 24)
    assert f.temp_c.isna().all() and f.precip_mm.isna().all()
    assert f.lag_24h.notna().all()  # the rest of the features are still computed


def test_weather_is_joined_on_target_hours(history, weather):
    f = build_features(history, weather, ["s0"], START, 24)
    expected = weather.set_index("ts").temp_c.reindex(f.ts).to_numpy()
    np.testing.assert_allclose(f.temp_c.to_numpy(), expected)


def test_duplicate_weather_rows_keep_the_first(history, weather):
    dup = pd.concat([weather, weather.iloc[[0]].assign(temp_c=999.0)], ignore_index=True)
    f = build_features(history, dup, ["s0"], START, 24)
    assert 999.0 not in set(f.temp_c)


# --- lags and history ---------------------------------------------------------------------

def test_lag_values_match_the_source_hours(history, weather):
    f = build_features(history, weather, ["s0"], START, 24)
    s = history[history.site_id == "s0"].set_index("ts").energy_kwh
    np.testing.assert_allclose(f.lag_24h.to_numpy(), s.reindex(f.ts - pd.Timedelta(hours=24)).to_numpy())
    np.testing.assert_allclose(f.lag_168h.to_numpy(), s.reindex(f.ts - pd.Timedelta(hours=168)).to_numpy())


def test_mean_same_hour_7d_is_nanmean_of_the_previous_seven_days(history, weather):
    f = build_features(history, weather, ["s0"], START, 1)
    s = history[history.site_id == "s0"].set_index("ts").energy_kwh
    prev = [s.get(START - pd.Timedelta(days=d)) for d in range(1, 8)]
    assert f.mean_same_hour_7d.iloc[0] == pytest.approx(np.nanmean(np.array(prev, dtype=float)))


def test_mixed_missing_same_hour_history_preserves_nan_without_warning():
    history = _hourly("s0", "2025-05-19", 1, lambda _: 12.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        features = build_features(history, None, ["s0"], START, horizon_h=2)
    assert features.mean_same_hour_7d.iloc[0] == 12.0
    assert pd.isna(features.mean_same_hour_7d.iloc[1])


def test_recent_24h_mean_uses_only_history_before_start(history, weather):
    f = build_features(history, weather, ["s0"], START, 1)
    s = history[history.site_id == "s0"].set_index("ts").energy_kwh
    window = s[(s.index >= START - pd.Timedelta(hours=24)) & (s.index < START)]
    assert f.recent_24h_mean.iloc[0] == pytest.approx(window.mean())


def test_unknown_site_has_nan_history_features(history, weather):
    f = build_features(history, weather, ["ghost"], START, 3)
    for col in ("lag_24h", "lag_168h", "mean_same_hour_7d", "recent_24h_mean"):
        assert f[col].isna().all(), col


def test_duplicate_history_rows_do_not_change_the_features(history, weather):
    dup = pd.concat([history, history.iloc[[5]].assign(energy_kwh=1e6)], ignore_index=True)
    a = build_features(history, weather, ["s0"], START, 24)
    b = build_features(dup, weather, ["s0"], START, 24)
    pd.testing.assert_frame_equal(a, b)


# --- training frame ----------------------------------------------------------------------

def test_training_target_is_nan_beyond_available_truth(history, weather):
    short = history[history.ts < pd.Timestamp("2025-05-20 12:00", tz="UTC")]
    t = build_training_frame(short, weather, [START], horizon_h=24)
    assert len(t) == 2 * 24
    assert t.y.notna().sum() == 2 * 12  # only the first 12 hours of the day have truth


def test_training_frame_row_count_is_issues_times_sites_times_horizon(history, weather):
    issues = [START, START + pd.Timedelta(days=1), START + pd.Timedelta(days=2)]
    t = build_training_frame(history, weather, issues, horizon_h=24)
    assert len(t) == 3 * 2 * 24
    assert set(t.entity_id) == {"s0", "s1"}


# --- regression for GRI-43 ------------------------------------------------------

def test_training_frame_is_one_row_per_entity_and_hour_even_with_duplicate_history(history, weather):
    # Duplicate the row for START + 3 h (a target hour of the issue time), which history index 29 * 24 + 3 holds.
    dup = pd.concat([history, history.iloc[[29 * 24 + 3]].assign(energy_kwh=1e6)], ignore_index=True)
    assert dup.iloc[29 * 24 + 3].ts == START + pd.Timedelta(hours=3)
    t = build_training_frame(dup, weather, [START], horizon_h=24)
    assert not t.duplicated(["entity_id", "ts"]).any()


def test_training_frame_duplicate_history_keeps_first_row_as_target(history, weather):
    """GRI-43: duplicates are deduped keep-first (same rule as build_features); y is the first value."""
    i = 29 * 24 + 3
    first = float(history.iloc[i].energy_kwh)
    dup = pd.concat([history, history.iloc[[i]].assign(energy_kwh=1e6)], ignore_index=True)
    t = build_training_frame(dup, weather, [START], horizon_h=24)
    clean = build_training_frame(history, weather, [START], horizon_h=24)
    assert len(t) == len(clean)
    row = t[(t.entity_id == history.iloc[i].site_id) & (t.ts == START + pd.Timedelta(hours=3))]
    assert len(row) == 1 and row.y.iloc[0] == first
