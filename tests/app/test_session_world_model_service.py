import json

import numpy as np
import pandas as pd
import pytest

from app import world_model as service
from gridsight.extra.world_model import HubSpec, PhysicsOracle, features
from gridsight.grid.profiles import base_load_kw


class Grid:
    spec = HubSpec()
    metadata = {"grid_limits": {"max_loading_pct": 100.0, "voltage_pu": [0.95, 1.05]}}

    def predict(self, base, charge, power_factor=0.95, supply_voltage_pu=1.0):
        features(self.spec, base, charge)  # use the real model's strict input domain checks
        total = np.asarray(base, dtype=float) + np.asarray(charge, dtype=float)
        return pd.DataFrame({"loading_pct": total / 0.8, "voltage_pu": 1.0 - total * 0.0003})


class Forecast:
    metadata = {"train_end": "2025-01-01T00:00:00Z"}

    def __init__(self):
        self.calls = 0

    def sample_scenarios(self, start, site_id, horizon_h=24, seed=42):
        self.calls += 1
        return pd.DataFrame({"session_id": ["a", "b"],
                             "connect_ts": [start + pd.Timedelta(minutes=5), start + pd.Timedelta(minutes=30)],
                             "disconnect_ts": [start + pd.Timedelta(minutes=25), start + pd.Timedelta(minutes=50)],
                             "energy_proxy_kwh": [2.0, 2.0], "energy_label": "historical_delivered_energy_proxy",
                             "is_proxy": True})


def test_single_shared_scenario_respects_departures_and_caps():
    forecast = Forecast()
    start = pd.Timestamp("2025-01-02T00:00:00Z")
    rollouts, summary, details, generated = service.compare_predicted_sessions(
        Grid(), forecast, site_id="site0", start=start, horizon_h=1.0, seed=42,
        base_kw=np.full(4, 20.0), caps_kw=(0.0, 6.6))
    assert forecast.calls == 1
    assert len(generated) == 2
    assert summary.arrived_proxy_kwh.tolist() == [4.0, 4.0]
    assert summary.delivered_kwh.tolist() == pytest.approx([0.0, 4.0])
    assert summary.unmet_departure_kwh.tolist() == pytest.approx([4.0, 0.0])
    assert summary.pending_kwh.tolist() == [0.0, 0.0]
    assert rollouts.ts.min() == start
    assert details.is_proxy.all()
    assert (details.loc[details.delivered_kwh > 0, "last_charge_ts"] <=
            details.loc[details.delivered_kwh > 0, "disconnect_ts"]).all()


def test_mismatched_background_or_past_forecast_rejected_before_sampling():
    forecast = Forecast()
    background = pd.Series([20.0] * 4, index=pd.date_range("2025-01-03", periods=4, freq="15min", tz="UTC"))
    with pytest.raises(ValueError, match="timestamps must match"):
        service.compare_predicted_sessions(Grid(), forecast, site_id="site0", start="2025-01-02T00:00:00Z",
                                           horizon_h=1, seed=42, base_kw=background)
    with pytest.raises(ValueError, match="training cutoff"):
        service.compare_predicted_sessions(Grid(), forecast, site_id="site0", start="2024-12-31T00:00:00Z",
                                           horizon_h=1, seed=42, base_kw=[20.0] * 4)
    assert forecast.calls == 0


def test_future_profile_uses_effective_rating_and_selected_future_times(tmp_path):
    (tmp_path / "ops_meta.json").write_text(json.dumps({"rated_kva": 80.0, "transformer_id": "1"}))
    pd.DataFrame({"transformer_id": ["1"], "rated_kva": [400.0],
                  "base_load_profile_id": ["synthetic_commercial"]}).to_csv(tmp_path / "grid_zones.csv", index=False)
    result = service.future_hub_background(Grid(), tmp_path, "2026-05-02T12:15:00Z", 1.0)
    expected = base_load_kw("synthetic_commercial", 80.0, result.index)
    pd.testing.assert_series_equal(result, expected)
    assert result.index[0] == pd.Timestamp("2026-05-02T12:15:00Z")
    assert len(result) == 4


def test_physics_checks_intra_interval_peak_rather_than_average():
    frame = pd.DataFrame({"scenario": ["A"], "base_load_kw": [50.0], "applied_power_kw": [4.0],
                          "grid_query_power_kw": [60.0], "power_factor": [0.95], "supply_voltage_pu": [1.0],
                          "loading_pct": [150.0], "voltage_pu": [0.95]})
    checked, _ = service.verify_rollouts(Grid(), frame)
    truth = PhysicsOracle(Grid.spec).predict(50.0, 60.0)
    assert checked.actual_loading_pct.iloc[0] == pytest.approx(truth.loading_pct.iloc[0])
    assert checked.actual_overload.iloc[0]
    frame["grid_query_power_kw"] = 2.0
    with pytest.raises(ValueError, match="below the interval-average"):
        service.verify_rollouts(Grid(), frame)


def test_session_artifact_override_and_signature(tmp_path, monkeypatch):
    monkeypatch.delenv("GRIDSIGHT_SESSION_MODEL_DIR", raising=False)
    assert service.find_session_model_dir(tmp_path) == tmp_path / "session_world_model"
    override = tmp_path / "experiment"
    monkeypatch.setenv("GRIDSIGHT_SESSION_MODEL_DIR", str(override))
    assert service.find_session_model_dir(tmp_path) == override
    with pytest.raises(ValueError, match="No complete trained session model"):
        service.session_artifact_signature(override)
    override.mkdir()
    for name in ("behavior_model.json", "arrivals.txt", "joint_sessions.parquet"):
        (override / name).write_text("fixture")
    old = service.session_artifact_signature(override)
    (override / "joint_sessions.parquet").write_text("changed donors")
    assert service.session_artifact_signature(override) != old


def test_full_cap_remains_in_real_grid_input_domain():
    from gridsight.extra.session_rollout import compare_session_caps

    index = pd.date_range("2025-01-01", periods=1, freq="15min", tz="UTC")
    sessions = pd.DataFrame({"session_id": [str(i) for i in range(30)], "connect_ts": index[0],
                             "disconnect_ts": index[0] + pd.Timedelta(hours=1), "energy_proxy_kwh": 10.0})
    rollouts, _, _ = compare_session_caps(Grid(), sessions, pd.Series([20.0], index=index), caps_kw=(80.0, 80.0))
    assert (rollouts.grid_query_power_kw <= 80.0).all()
