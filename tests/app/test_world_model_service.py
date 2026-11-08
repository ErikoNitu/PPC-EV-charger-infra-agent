import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from app import world_model as service
from gridsight.extra.world_model import HubSpec, PhysicsOracle, WorldModel, simulation_data
from gridsight.grid.profiles import base_load_kw


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    spec = HubSpec()
    train = simulation_data(spec, days=2, seed=17)
    val = simulation_data(spec, days=1, seed=17, first_day=2)
    model = WorldModel.fit(train, val, spec, seed=17)
    directory = tmp_path_factory.mktemp("ui-world-model")
    model.save(directory)
    return model, directory


def _hub_outputs(directory, *, rating=80.0, timestamps=None):
    if timestamps is None:
        timestamps = pd.date_range("2025-06-12", periods=8, freq="15min", tz="UTC")
    pd.DataFrame({"ts": timestamps, "pv_kw": 500.0, "loading_base_pct": 999.0}).to_csv(
        directory / "ops_timeseries.csv", index=False)
    (directory / "ops_meta.json").write_text(json.dumps({"transformer_id": "hub", "rated_kva": rating}))
    # The original catalog rating is intentionally different from the demo's effective rating.
    pd.DataFrame({"transformer_id": ["hub", "other"], "rated_kva": [400.0, 250.0],
                  "base_load_profile_id": ["synthetic_commercial", "synthetic_mixed"]}).to_csv(
        directory / "grid_zones.csv", index=False)


def test_model_directory_prefers_gpu_but_keeps_explicit_override(tmp_path, monkeypatch):
    monkeypatch.delenv("GRIDSIGHT_WORLD_MODEL_DIR", raising=False)
    assert service.find_model_dir(tmp_path) == tmp_path / "world_model"
    gpu = tmp_path / "world_model_gpu"
    gpu.mkdir()
    (gpu / "model.json").write_text("{}")
    assert service.find_model_dir(tmp_path) == gpu
    explicit = tmp_path / "missing_explicit"
    monkeypatch.setenv("GRIDSIGHT_WORLD_MODEL_DIR", str(explicit))
    assert service.find_model_dir(tmp_path) == explicit
    with pytest.raises(ValueError, match="No trained world model"):
        service.load_model(service.find_model_dir(tmp_path))


def test_signature_tracks_metadata_and_both_backends(tmp_path):
    with pytest.raises(ValueError, match="Train one first"):
        service.artifact_signature(tmp_path)
    (tmp_path / "model.json").write_text("{}")
    previous = service.artifact_signature(tmp_path)
    for filename in ("ensemble.pt", "loading_pct.txt", "voltage_pu.txt", "model.json"):
        (tmp_path / filename).write_text("changed artifact")
        updated = service.artifact_signature(tmp_path)
        assert updated != previous
        previous = updated


def test_load_actual_saved_model_and_report_bad_artifacts(trained, tmp_path):
    model, directory = trained
    loaded = service.load_model(directory)
    pd.testing.assert_frame_equal(loaded.predict([20, 50], [0, 30]), model.predict([20, 50], [0, 30]))
    (tmp_path / "model.json").write_text("broken JSON")
    with pytest.raises(ValueError, match="Cannot load world model"):
        service.load_model(tmp_path)
    model.save(tmp_path)
    (tmp_path / "loading_pct.txt").unlink()
    with pytest.raises(ValueError, match="Cannot load world model"):
        service.load_model(tmp_path)


def test_hub_background_uses_effective_rating_profile_and_gross_load(trained, tmp_path):
    _hub_outputs(tmp_path)
    result = service.hub_background(trained[0], tmp_path)
    expected = base_load_kw("synthetic_commercial", 80.0, result.index)
    pd.testing.assert_series_equal(result, expected)
    assert str(result.index.tz) == "UTC"
    assert (result > 0).all()  # the separate 500 kW PV figure must never be subtracted


def test_hub_background_rejects_mismatched_rating_and_ambiguous_profile(trained, tmp_path):
    _hub_outputs(tmp_path, rating=400.0)
    with pytest.raises(ValueError, match="does not match"):
        service.hub_background(trained[0], tmp_path)
    _hub_outputs(tmp_path)
    zones = pd.read_csv(tmp_path / "grid_zones.csv")
    zones.loc[1, "transformer_id"] = "hub"
    zones.to_csv(tmp_path / "grid_zones.csv", index=False)
    with pytest.raises(ValueError, match="unambiguous"):
        service.hub_background(trained[0], tmp_path)


@pytest.mark.parametrize("timestamps", [
    ["2025-06-12T00:00:00Z", "2025-06-12T00:00:00Z"],
    ["2025-06-12T00:15:00Z", "2025-06-12T00:00:00Z"],
    ["2025-06-12T00:00:00Z", "2025-06-12T00:30:00Z"],
    ["2025-06-12T00:01:00Z", "2025-06-12T00:16:00Z"],
    ["2025-06-12T00:00:00", "2025-06-12T00:15:00"],
])
def test_hub_background_rejects_invalid_time_grid(trained, tmp_path, timestamps):
    _hub_outputs(tmp_path, timestamps=timestamps)
    with pytest.raises(ValueError, match="timestamps"):
        service.hub_background(trained[0], tmp_path)


def test_hub_background_rejects_unsupported_profile_load(tmp_path):
    _hub_outputs(tmp_path)
    model = SimpleNamespace(spec=HubSpec(max_base_kw=1.0))
    with pytest.raises(ValueError, match="supported load domain"):
        service.hub_background(model, tmp_path)


def test_compare_runs_saved_model_conserves_queue_and_preserves_context(trained, monkeypatch):
    model = trained[0]
    original = model.rollout
    calls = []

    def with_disagreement(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs).assign(loading_pct_std=0.3, voltage_pu_std=0.001)

    monkeypatch.setattr(model, "rollout", with_disagreement)
    index = pd.date_range("2025-06-12", periods=4, freq="15min", tz="UTC")
    background = pd.Series([20.0, 30.0, 40.0, 50.0], index=index)
    rollouts, summary = service.compare_caps(model, initial_kwh=12.0, base_kw=background)
    assert len(calls) == 2
    assert summary.scenario.tolist() == ["A", "B"]
    assert summary.delivered_kwh.tolist() == [12.0, 12.0]
    assert summary.remaining_kwh.tolist() == [0.0, 0.0]
    assert rollouts.loc[rollouts.scenario == "A", "delivered_kwh"].tolist() == [5.0, 5.0, 2.0, 0.0]
    assert rollouts.loc[rollouts.scenario == "B", "delivered_kwh"].tolist() == [12.0, 0.0, 0.0, 0.0]
    assert (rollouts.loading_pct_std == 0.3).all()
    assert rollouts.loc[rollouts.scenario == "A", "ts"].tolist() == list(index)
    for scenario, frame in rollouts.groupby("scenario"):
        row = summary.set_index("scenario").loc[scenario]
        assert row.overload_hours == frame.overload.sum() * 0.25
        assert row.voltage_violation_hours == frame.voltage_violation.sum() * 0.25


@pytest.mark.parametrize("caps", [(-1, 60), (20, 81), (np.nan, 60), (20, np.inf), (20,)])
def test_compare_rejects_invalid_caps_without_silently_clipping(trained, caps):
    with pytest.raises(ValueError, match="two finite caps"):
        service.compare_caps(trained[0], initial_kwh=20, base_kw=[30, 40], caps_kw=caps)


def test_compare_rejects_nonfinite_model_predictions(trained, monkeypatch):
    model = trained[0]
    original = model.rollout
    monkeypatch.setattr(model, "rollout", lambda *args: original(*args).assign(loading_pct=np.nan))
    with pytest.raises(ValueError, match="finite"):
        service.compare_caps(model, initial_kwh=12, base_kw=[20, 20])


def test_verification_uses_applied_actions_and_counts_missed_violations(trained):
    model = trained[0]
    rollouts, _ = service.compare_caps(model, initial_kwh=1.0, base_kw=[20.0, 80.0], caps_kw=(20.0, 60.0))
    expected = PhysicsOracle(model.spec).predict(rollouts.base_load_kw, rollouts.applied_power_kw,
                                                rollouts.power_factor, rollouts.supply_voltage_pu)
    assert rollouts.applied_power_kw.tolist() == [4.0, 0.0, 4.0, 0.0]
    # Deliberately introduce missed overloads and false alarms into predictions.
    rollouts["loading_pct"] = [150.0, 0.0, 150.0, 0.0]
    rollouts["voltage_pu"] = 1.0
    detailed, summary = service.verify_rollouts(model, rollouts)
    np.testing.assert_allclose(detailed.actual_loading_pct, expected.loading_pct)
    np.testing.assert_allclose(detailed.actual_voltage_pu, expected.voltage_pu)
    assert (summary.missed_overload_steps == 1).all()
    assert (summary.false_unsafe_steps == 1).all()
    assert (summary.loading_mae > 0).all()
    assert "actual_loading_pct" not in rollouts  # verification leaves the comparison untouched


def test_verification_preserves_context_and_uses_saved_limits():
    model = SimpleNamespace(spec=HubSpec(), metadata={"grid_limits": {
        "max_loading_pct": 50.0, "voltage_pu": [0.99, 1.01]}})
    rollouts = pd.DataFrame({"scenario": ["A", "A"], "base_load_kw": [60.0, 20.0],
                             "applied_power_kw": [0.0, 0.0], "power_factor": [0.85, 1.0],
                             "supply_voltage_pu": [0.97, 1.03], "loading_pct": [0.0, 0.0],
                             "voltage_pu": [1.0, 1.0]})
    detailed, summary = service.verify_rollouts(model, rollouts)
    assert detailed.actual_overload.tolist() == [True, False]
    assert detailed.actual_voltage_violation.tolist() == [True, True]
    assert summary.missed_overload_steps.iloc[0] == 1
    assert summary.missed_voltage_steps.iloc[0] == 2
