import json

import numpy as np
import pandas as pd
import pytest
import yaml

from gridsight.contracts.schemas import validate
from gridsight.extra.session_model import ENERGY_LABEL, SessionModel, train_sessions


@pytest.fixture
def sessions():
    rows = []
    for day in range(28):
        for site in ("site_a", "site_b"):
            for hour, duration, energy in ((8, 1.0, 2.0), (12, 2.0, 10.0), (17, 3.0, 18.0)):
                connect = pd.Timestamp("2025-01-01", tz="UTC") + pd.Timedelta(days=day, hours=hour)
                rows.append({"session_id": f"{site}:{day}:{hour}", "source": "synthetic", "city": "Test City",
                             "site_id": site, "station_id": f"{site}:charger", "connect_ts": connect,
                             "disconnect_ts": connect + pd.Timedelta(hours=duration), "done_charging_ts": pd.NaT,
                             "kwh_delivered": energy, "kwh_requested": np.nan, "requested_departure_ts": pd.NaT})
    frame = pd.DataFrame(rows)
    for column in ("done_charging_ts", "requested_departure_ts"):
        frame[column] = pd.to_datetime(frame[column], utc=True)
    return validate("sessions", frame)


def _fit(sessions, **kwargs):
    return SessionModel.fit(sessions, train_start="2025-01-01", train_end="2025-01-22", rounds=8, **kwargs)


def test_fit_excludes_later_connections_and_outcomes_known_after_cutoff(sessions):
    crossing = sessions.iloc[[0]].copy()
    crossing["session_id"] = "crossing"
    crossing["connect_ts"] = pd.Timestamp("2025-01-21T23:00:00Z")
    crossing["disconnect_ts"] = pd.Timestamp("2025-01-22T01:00:00Z")
    crossing["kwh_delivered"] = 9999.0
    at_cutoff = crossing.copy()
    at_cutoff["session_id"] = "at-cutoff"
    at_cutoff["disconnect_ts"] = pd.Timestamp("2025-01-22T00:00:00Z")
    model = _fit(pd.concat([sessions, crossing, at_cutoff], ignore_index=True))
    clean = _fit(sessions[sessions.connect_ts < pd.Timestamp("2025-01-22T00:00:00Z")])
    pd.testing.assert_frame_equal(model.joint, clean.joint)
    pd.testing.assert_frame_equal(model.predict_arrivals("2025-01-22T00:00:00Z", "site_a"),
                                  clean.predict_arrivals("2025-01-22T00:00:00Z", "site_a"))
    assert model.metadata["excluded_unfinished_sessions"] == 2
    assert model.metadata["latest_training_disconnect"] < model.metadata["train_end"]
    assert model.metadata["training_sessions"] == 21 * 2 * 3


def test_future_labels_and_site_vocabulary_are_not_inspected(sessions):
    baseline = _fit(sessions)
    later = sessions.connect_ts >= pd.Timestamp("2025-01-22T00:00:00Z")
    sessions.loc[later, "kwh_delivered"] = np.inf
    sessions.loc[later, "site_id"] = "held_out_site"
    model = _fit(sessions)
    assert model.sites == ["site_a", "site_b"]
    pd.testing.assert_frame_equal(model.joint, baseline.joint)


def test_predictions_are_hourly_finite_and_have_seasonal_comparator(sessions):
    model = _fit(sessions)
    forecast = model.predict_behavior("2025-01-22T00:00:00Z", "site_a", horizon_h=24)
    assert len(forecast) == 24 and str(forecast.ts.dt.tz) == "UTC"
    assert (forecast.ts.diff().dropna() == pd.Timedelta(hours=1)).all()
    assert np.isfinite(forecast[["expected_arrivals", "seasonal_baseline", "dwell_hours", "energy_proxy_kwh"]]).all().all()
    assert (forecast.expected_arrivals >= 0).all()
    assert forecast.seasonal_baseline.sum() == pytest.approx(3.0)
    assert model.metadata["source_is_synthetic"] is True
    assert model.metadata["energy_label"] == ENERGY_LABEL
    assert "outages" in model.metadata["coverage_assumption"]


def test_selected_baseline_retains_raw_model_rates_and_reuses_joint_pools(sessions):
    model = _fit(sessions)
    before = model.predict_behavior("2025-01-22T00:00:00Z", "site_a")
    cached = dict(model._donor_pools)
    model.metadata["arrival_selection"] = "seasonal_baseline"
    after = model.predict_behavior("2025-01-22T00:00:00Z", "site_a")
    pd.testing.assert_series_equal(after.expected_arrivals, after.seasonal_baseline, check_names=False)
    pd.testing.assert_series_equal(before.model_arrivals, after.model_arrivals)
    assert set(model._donor_pools) == set(cached)
    assert all(model._donor_pools[key] is pool for key, pool in cached.items())


def test_sampling_is_deterministic_preserves_joint_pairs_and_labels(sessions):
    model = _fit(sessions)
    first = model.sample_scenarios("2025-01-22T00:00:00Z", "site_a", horizon_h=168, seed=7)
    second = model.sample_scenarios("2025-01-22T00:00:00Z", "site_a", horizon_h=168, seed=7)
    pd.testing.assert_frame_equal(first, second)
    validate("sessions", first)
    assert len(first) > 0 and first.session_id.is_unique
    assert first.kwh_requested.isna().all()
    assert first.requested_departure_ts.isna().all()
    assert first.is_proxy.all() and (first.source == "synthetic").all()
    assert (first.energy_label == ENERGY_LABEL).all()
    assert (first.energy_proxy_kwh == first.kwh_delivered).all()
    dwell = (first.disconnect_ts - first.connect_ts).dt.total_seconds() / 3600
    assert set(zip(dwell.round(9), first.energy_proxy_kwh)) <= {(1.0, 2.0), (2.0, 10.0), (3.0, 18.0)}
    assert first.connect_ts.min() >= pd.Timestamp("2025-01-22T00:00:00Z")
    assert first.connect_ts.max() < pd.Timestamp("2025-01-29T00:00:00Z")


def test_partial_hours_scale_rates_and_keep_sample_inside_window(sessions):
    model = _fit(sessions)
    full = model.predict_arrivals("2025-01-22T08:00:00Z", "site_a", horizon_h=1)
    partial = model.predict_arrivals("2025-01-22T08:15:00Z", "site_a", horizon_h=0.5)
    assert partial.exposure_h.iloc[0] == 0.5
    assert partial.expected_arrivals.iloc[0] == pytest.approx(full.expected_arrivals.iloc[0] * 0.5)
    assert partial.seasonal_baseline.iloc[0] == pytest.approx(full.seasonal_baseline.iloc[0] * 0.5)


def test_empty_poisson_scenario_still_satisfies_sessions_contract(sessions, monkeypatch):
    model = _fit(sessions)
    monkeypatch.setattr(model.arrivals, "predict", lambda frame, **kwargs: np.zeros(len(frame)))
    scenario = model.sample_scenarios("2025-01-22T00:00:00Z", "site_a", seed=4)
    assert scenario.empty
    validate("sessions", scenario)
    assert {"energy_proxy_kwh", "is_proxy", "energy_label"} <= set(scenario)


def test_zero_energy_and_duration_policy_is_explicit(sessions):
    sessions.loc[0, ["disconnect_ts", "kwh_delivered"]] = [sessions.connect_ts.iloc[0], 0.0]
    sessions.loc[1, "disconnect_ts"] = sessions.connect_ts.iloc[1]  # impossible positive energy at zero dwell
    model = _fit(sessions)
    assert model.metadata["zero_energy_sessions"] == 1
    assert model.metadata["zero_duration_zero_energy_sessions"] == 1
    assert model.metadata["excluded_zero_duration_positive_energy"] == 1
    sessions["kwh_delivered"] = 0.0
    assert _fit(sessions).joint.energy_proxy_kwh.eq(0).all()


def test_portable_artifacts_preserve_forecasts_and_samples(sessions, tmp_path):
    model = _fit(sessions)
    model.save(tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {"arrivals.txt", "joint_sessions.parquet", "behavior_model.json"}
    loaded = SessionModel.load(tmp_path)
    pd.testing.assert_frame_equal(loaded.predict_arrivals("2025-01-22T00:00:00Z", "site_b"),
                                  model.predict_arrivals("2025-01-22T00:00:00Z", "site_b"))
    pd.testing.assert_frame_equal(loaded.sample_scenarios("2025-01-22T00:00:00Z", "site_a", seed=9),
                                  model.sample_scenarios("2025-01-22T00:00:00Z", "site_a", seed=9))
    meta = json.loads((tmp_path / "behavior_model.json").read_text())
    meta["version"] = -1
    (tmp_path / "behavior_model.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="incompatible"):
        SessionModel.load(tmp_path)


def test_train_helper_uses_train_parquet_filters_and_refuses_overwrite(sessions, tmp_path, monkeypatch):
    data_path = tmp_path / "sessions.parquet"
    sessions.to_parquet(data_path, index=False)
    cfg = {"splits": {"train": ["2025-01-01", "2025-01-21"], "val": ["2025-01-22", "2025-01-28"]},
           "seeds": {"global": 3}}
    cfg_path = tmp_path / "training.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    original, observed = pd.read_parquet, []

    def filtered(path, **kwargs):
        observed.append(kwargs["filters"])
        result = original(path, **kwargs)
        assert result.connect_ts.max() < pd.Timestamp("2025-01-22T00:00:00Z")
        assert result.disconnect_ts.max() < pd.Timestamp("2025-01-22T00:00:00Z")
        return result

    monkeypatch.setattr(pd, "read_parquet", filtered)
    out = tmp_path / "model"
    model = train_sessions(data_path, out, config_path=cfg_path, rounds=3)
    assert observed == [[("connect_ts", ">=", pd.Timestamp("2025-01-01T00:00:00Z")),
                          ("connect_ts", "<", pd.Timestamp("2025-01-22T00:00:00Z")),
                          ("disconnect_ts", "<", pd.Timestamp("2025-01-22T00:00:00Z"))]]
    assert model.metadata["source_path"] == str(data_path)
    with pytest.raises(ValueError, match="already contains"):
        train_sessions(data_path, out, config_path=cfg_path)


@pytest.mark.parametrize("kwargs", [{"site_id": "unknown"}, {"horizon_h": -1}, {"horizon_h": np.inf},
                                    {"start": "2025-01-22"}])
def test_forecasts_reject_unsupported_inputs(sessions, kwargs):
    args = {"start": "2025-01-22T00:00:00Z", "site_id": "site_a"}
    args.update(kwargs)
    with pytest.raises(ValueError):
        _fit(sessions).predict_arrivals(**args)


def test_nonfinite_training_energy_is_rejected(sessions):
    sessions.loc[0, "kwh_delivered"] = np.inf
    with pytest.raises(ValueError, match="finite"):
        _fit(sessions)
