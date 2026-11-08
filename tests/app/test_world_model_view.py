"""The charging preview uses saved models and never exports stale comparisons."""
import io
import json
import shutil
import sys

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from app.views.world_model_view import _load, _load_sessions  # noqa: E402
from gridsight.extra.world_model import HubSpec, WorldModel, simulation_data  # noqa: E402


def _component():
    import json
    import os
    from pathlib import Path

    import streamlit as st

    from app.views import Ctx
    from app.views.world_model_view import render

    output = Path(os.environ["GRIDSIGHT_OUTPUT_DIR"])
    metadata_path = output / "run_meta.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    render(Ctx(out=output, sa=None, run_meta=metadata))
    st.write("Existing Operations remains available")


def _run():
    return AppTest.from_function(_component, default_timeout=60).run()


@pytest.fixture(autouse=True)
def isolated_paths(tmp_path, monkeypatch):
    # AppTest installs its temporary script as __main__. Restore the entry point
    # afterward so later multiprocessing workers do not execute that UI script.
    monkeypatch.setitem(sys.modules, "__main__", sys.modules["__main__"])
    monkeypatch.setenv("GRIDSIGHT_OUTPUT_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("GRIDSIGHT_WORLD_MODEL_DIR", str(tmp_path / "missing-model"))
    monkeypatch.setenv("GRIDSIGHT_SESSION_MODEL_DIR", str(tmp_path / "missing-behavior"))
    _load.clear()
    _load_sessions.clear()
    yield
    _load.clear()
    _load_sessions.clear()


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    spec = HubSpec()
    train = simulation_data(spec, days=3, seed=29)
    val = simulation_data(spec, days=1, seed=29, first_day=3)
    model = WorldModel.fit(train, val, spec, seed=29)
    directory = tmp_path_factory.mktemp("app-world-model")
    model.save(directory)
    return directory


@pytest.fixture(scope="module")
def session_trained(tmp_path_factory):
    from gridsight.extra.session_model import SessionModel
    from gridsight.synthetic.generate import generate

    sessions = generate(seed=31, n_sites=2, days=14, n_cells=1)["sessions"]
    model = SessionModel.fit(sessions, train_start="2025-05-20", train_end="2025-06-03",
                             calendar="RO", seed=31, rounds=5)
    directory = tmp_path_factory.mktemp("app-session-model")
    model.save(directory)
    return directory


@pytest.fixture
def downloads(monkeypatch):
    from streamlit.delta_generator import DeltaGenerator

    captured = {}
    original = DeltaGenerator.download_button

    def capture(self, label, data, *args, **kwargs):
        captured[kwargs.get("key")] = data
        return original(self, label, data, *args, **kwargs)

    monkeypatch.setattr(DeltaGenerator, "download_button", capture)
    return captured


def test_missing_world_model_preserves_operations(tmp_path):
    at = _run()
    assert not at.exception
    assert any("Train a world model" in message.value for message in at.info)
    assert any(str(tmp_path / "missing-model") in message.value for message in at.info)
    assert any("Existing Operations" in message.value for message in at.markdown)
    assert not any(button.key == "wm_compare" for button in at.button)


def test_corrupt_world_model_preserves_operations(tmp_path, monkeypatch):
    directory = tmp_path / "broken"
    directory.mkdir()
    (directory / "model.json").write_text("{broken")
    monkeypatch.setenv("GRIDSIGHT_WORLD_MODEL_DIR", str(directory))
    at = _run()
    assert not at.exception
    assert any("Could not load the world model" in message.value for message in at.error)
    assert any("Existing Operations" in message.value for message in at.markdown)


def test_real_model_predictions_and_download_follow_cap_controls(trained, monkeypatch, downloads):
    monkeypatch.setenv("GRIDSIGHT_WORLD_MODEL_DIR", str(trained))
    at = _run()
    at.button(key="wm_compare").click().run()
    assert not at.exception and not at.error
    before = downloads["wm_download_rollouts"]
    frame = pd.read_csv(io.StringIO(before))
    assert set(frame.cap_kw) == {20.0, 60.0}
    assert frame.groupby("scenario").loading_pct.max()["B"] > frame.groupby("scenario").loading_pct.max()["A"]
    at.number_input(key="wm_cap_b").set_value(40.0).run()
    assert not at.exception and not at.dataframe  # old predictions and downloads disappear until recomputed
    assert not any(button.key == "wm_verify" for button in at.button)
    at.button(key="wm_compare").click().run()
    assert not at.exception and not at.error
    after = downloads["wm_download_rollouts"]
    assert after != before
    changed = pd.read_csv(io.StringIO(after))
    assert set(changed.cap_kw) == {20.0, 40.0}
    assert changed.groupby("scenario").delivered_kwh.sum().to_dict() == {"A": 120.0, "B": 120.0}


def test_physics_verification_is_explicit_and_invalidated_by_inputs(trained, monkeypatch, downloads):
    monkeypatch.setenv("GRIDSIGHT_WORLD_MODEL_DIR", str(trained))
    at = _run()
    at.button(key="wm_compare").click().run()
    assert "actual_loading_pct" not in pd.read_csv(io.StringIO(downloads["wm_download_rollouts"]))
    at.button(key="wm_verify").click().run()
    assert not at.exception and not at.error
    checked = pd.read_csv(io.StringIO(downloads["wm_download_rollouts"]))
    assert {"actual_loading_pct", "actual_voltage_pu"} <= set(checked)
    summary = pd.read_csv(io.StringIO(downloads["wm_download_summary"]))
    assert {"missed_overload_steps", "missed_voltage_steps", "false_unsafe_steps"} <= set(summary)
    at.number_input(key="wm_energy").set_value(40.0).run()
    assert not at.exception and not at.dataframe
    at.button(key="wm_compare").click().run()
    changed = pd.read_csv(io.StringIO(downloads["wm_download_rollouts"]))
    assert "actual_loading_pct" not in changed
    assert changed.groupby("scenario").delivered_kwh.sum().to_dict() == {"A": 40.0, "B": 40.0}


def test_checkpoint_change_invalidates_preview(trained, tmp_path, monkeypatch):
    directory = tmp_path / "copied-model"
    shutil.copytree(trained, directory)
    monkeypatch.setenv("GRIDSIGHT_WORLD_MODEL_DIR", str(directory))
    at = _run()
    at.button(key="wm_compare").click().run()
    assert at.dataframe
    metadata_path = directory / "model.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["artifact_revision"] = 1
    metadata_path.write_text(json.dumps(metadata))
    at.run()
    assert not at.exception and not at.error
    assert not at.dataframe
    assert not any(button.key == "wm_verify" for button in at.button)


def test_incompatible_hub_uses_explicit_synthetic_background(trained, tmp_path, monkeypatch):
    output = tmp_path / "run"
    output.mkdir()
    (output / "ops_meta.json").write_text(json.dumps({"rated_kva": 400.0, "transformer_id": "T0"}))
    monkeypatch.setenv("GRIDSIGHT_WORLD_MODEL_DIR", str(trained))
    at = _run()
    assert not at.exception and not at.error
    assert at.selectbox(key="wm_background").options == ["Synthetic background"]
    assert any("Saved hub background is unavailable" in caption.value for caption in at.caption)
    assert any("arrivals and departure deadlines" in caption.value for caption in at.caption)


def test_fractional_step_horizon_is_rejected_and_clears_preview(trained, monkeypatch):
    monkeypatch.setenv("GRIDSIGHT_WORLD_MODEL_DIR", str(trained))
    at = _run()
    at.button(key="wm_compare").click().run()
    assert at.dataframe
    at.number_input(key="wm_horizon").set_value(0.3).run()
    assert not at.exception and not at.dataframe
    assert any("15-minute increments" in message.value for message in at.error)


def test_matching_hub_profile_preserves_times_and_bounds_horizon(trained, tmp_path, monkeypatch, downloads):
    output = tmp_path / "run"
    output.mkdir()
    (output / "ops_meta.json").write_text(json.dumps({"rated_kva": 80.0, "transformer_id": "T0"}))
    timestamps = pd.date_range("2025-06-12", periods=8, freq="15min", tz="UTC")
    pd.DataFrame({"ts": timestamps}).to_csv(output / "ops_timeseries.csv", index=False)
    pd.DataFrame({"transformer_id": ["T0"], "base_load_profile_id": ["synthetic_mixed"]}).to_csv(
        output / "grid_zones.csv", index=False)
    monkeypatch.setenv("GRIDSIGHT_WORLD_MODEL_DIR", str(trained))
    at = _run()
    at.selectbox(key="wm_background").set_value("Saved hub background").run()
    assert not at.exception and not at.error
    assert at.number_input(key="wm_horizon").value == 2.0
    at.button(key="wm_compare").click().run()
    assert not at.exception and not at.error
    frame = pd.read_csv(io.StringIO(downloads["wm_download_rollouts"]))
    for _, group in frame.groupby("scenario"):
        assert pd.to_datetime(group.ts, utc=True).tolist() == timestamps.tolist()


def test_new_run_invalidates_prior_preview(trained, tmp_path, monkeypatch):
    output = tmp_path / "run"
    output.mkdir()
    metadata_path = output / "run_meta.json"
    metadata_path.write_text(json.dumps({"started": "2025-06-12T00:00:00Z"}))
    monkeypatch.setenv("GRIDSIGHT_WORLD_MODEL_DIR", str(trained))
    at = _run()
    at.button(key="wm_compare").click().run()
    assert at.dataframe
    metadata_path.write_text(json.dumps({"started": "2025-06-12T01:00:00Z"}))
    at.run()
    assert not at.exception and not at.error
    assert not at.dataframe


def test_missing_session_model_preserves_aggregate_mode_and_operations(trained, monkeypatch):
    monkeypatch.setenv("GRIDSIGHT_WORLD_MODEL_DIR", str(trained))
    at = _run()
    at.radio(key="wm_demand_mode").set_value("Predicted vehicle sessions").run()
    assert not at.exception
    assert any("Train a session model" in message.value for message in at.info)
    assert any("Existing Operations" in message.value for message in at.markdown)
    assert not any(button.key == "wm_compare" for button in at.button)
    at.radio(key="wm_demand_mode").set_value("Aggregate energy queue").run()
    at.button(key="wm_compare").click().run()
    assert not at.exception and not at.error
    assert at.dataframe


def test_corrupt_session_model_preserves_operations(trained, tmp_path, monkeypatch):
    directory = tmp_path / "broken-behavior"
    directory.mkdir()
    (directory / "behavior_model.json").write_text("{broken")
    monkeypatch.setenv("GRIDSIGHT_WORLD_MODEL_DIR", str(trained))
    monkeypatch.setenv("GRIDSIGHT_SESSION_MODEL_DIR", str(directory))
    at = _run()
    at.radio(key="wm_demand_mode").set_value("Predicted vehicle sessions").run()
    assert not at.exception
    assert any("Could not load the session model" in message.value for message in at.error)
    assert any("Existing Operations" in message.value for message in at.markdown)


def test_predicted_sessions_share_arrivals_and_follow_departures(
    trained, session_trained, monkeypatch, downloads,
):
    from gridsight.extra.session_model import SessionModel

    monkeypatch.setenv("GRIDSIGHT_WORLD_MODEL_DIR", str(trained))
    monkeypatch.setenv("GRIDSIGHT_SESSION_MODEL_DIR", str(session_trained))
    original = SessionModel.sample_scenarios
    calls = []

    def sample(self, *args, **kwargs):
        calls.append((args, kwargs))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(SessionModel, "sample_scenarios", sample)
    at = _run()
    at.radio(key="wm_demand_mode").set_value("Predicted vehicle sessions").run()
    assert not at.exception and not at.error
    assert at.number_input(key="wm_session_horizon").value == 24.0
    assert not any(number.key == "wm_energy" for number in at.number_input)
    assert any("synthetic demo sessions" in caption.value for caption in at.caption)
    assert any("proxy for charging need" in caption.value for caption in at.caption)
    assert any("Validation is unavailable" in caption.value for caption in at.caption)
    at.number_input(key="wm_cap_a").set_value(0.0).run()
    at.button(key="wm_compare").click().run()
    assert not at.exception and not at.error
    assert len(calls) == 1
    arrivals_csv = downloads["wm_download_arrivals"]
    arrivals = pd.read_csv(io.StringIO(arrivals_csv))
    assert len(arrivals) > 0 and arrivals.is_proxy.all()
    assert arrivals.kwh_requested.isna().all()
    outcomes = pd.read_csv(io.StringIO(downloads["wm_download_sessions"]))
    for _, group in outcomes.groupby("scenario"):
        assert set(group.session_id) == set(arrivals.session_id)
    summary = pd.read_csv(io.StringIO(downloads["wm_download_summary"])).set_index("scenario")
    assert summary.loc["A", "delivered_kwh"] == 0.0
    assert summary.loc["B", "delivered_kwh"] > 0.0
    assert summary.loc["A", "unmet_departure_kwh"] > 0.0
    assert {"pending_kwh", "served_share"} <= set(summary)
    at.number_input(key="wm_cap_b").set_value(40.0).run()
    assert not at.dataframe
    at.button(key="wm_compare").click().run()
    assert not at.exception and not at.error
    assert len(calls) == 2
    assert downloads["wm_download_arrivals"] == arrivals_csv
    changed = pd.read_csv(io.StringIO(downloads["wm_download_rollouts"]))
    assert set(changed.cap_kw) == {0.0, 40.0}


def test_session_physics_and_seed_invalidation(trained, session_trained, monkeypatch, downloads):
    monkeypatch.setenv("GRIDSIGHT_WORLD_MODEL_DIR", str(trained))
    monkeypatch.setenv("GRIDSIGHT_SESSION_MODEL_DIR", str(session_trained))
    at = _run()
    at.radio(key="wm_demand_mode").set_value("Predicted vehicle sessions").run()
    at.button(key="wm_compare").click().run()
    first_arrivals = downloads["wm_download_arrivals"]
    at.button(key="wm_verify").click().run()
    assert not at.exception and not at.error
    frame = pd.read_csv(io.StringIO(downloads["wm_download_rollouts"]))
    assert {"actual_loading_pct", "grid_query_power_kw"} <= set(frame)
    assert (frame.grid_query_power_kw >= frame.applied_power_kw - 1e-9).all()
    assert any("whole intervals" in caption.value for caption in at.caption)
    at.number_input(key="wm_session_seed").set_value(43).run()
    assert not at.exception and not at.dataframe
    assert not any(button.key == "wm_verify" for button in at.button)
    at.button(key="wm_compare").click().run()
    assert not at.exception and not at.error
    assert downloads["wm_download_arrivals"] != first_arrivals
    fresh = pd.read_csv(io.StringIO(downloads["wm_download_rollouts"]))
    assert "actual_loading_pct" not in fresh


def test_session_cutoff_and_invalid_start_preserve_operations(trained, session_trained, monkeypatch):
    monkeypatch.setenv("GRIDSIGHT_WORLD_MODEL_DIR", str(trained))
    monkeypatch.setenv("GRIDSIGHT_SESSION_MODEL_DIR", str(session_trained))
    at = _run()
    at.radio(key="wm_demand_mode").set_value("Predicted vehicle sessions").run()
    at.button(key="wm_compare").click().run()
    assert at.dataframe
    at.text_input(key="wm_session_start").set_value("2025-06-02T23:45:00Z").run()
    assert not at.exception and not at.dataframe
    assert any("training cutoff" in error.value for error in at.error)
    assert any("Existing Operations" in message.value for message in at.markdown)
    at.text_input(key="wm_session_start").set_value("not a date").run()
    assert not at.exception
    assert any("Invalid forecast start" in error.value for error in at.error)
    at.text_input(key="wm_session_start").set_value("2025-06-03T00:00:00Z").run()
    assert not at.exception and not at.error
    assert at.button(key="wm_compare")


def test_session_artifact_change_invalidates_preview(trained, session_trained, tmp_path, monkeypatch):
    directory = tmp_path / "copied-behavior"
    shutil.copytree(session_trained, directory)
    monkeypatch.setenv("GRIDSIGHT_WORLD_MODEL_DIR", str(trained))
    monkeypatch.setenv("GRIDSIGHT_SESSION_MODEL_DIR", str(directory))
    at = _run()
    at.radio(key="wm_demand_mode").set_value("Predicted vehicle sessions").run()
    at.button(key="wm_compare").click().run()
    assert not at.exception and at.dataframe
    path = directory / "behavior_model.json"
    metadata = json.loads(path.read_text())
    metadata["artifact_revision"] = 1
    metadata["arrival_selection"] = "seasonal_baseline"
    metadata["validation_status"] = "evaluated"
    path.write_text(json.dumps(metadata))
    at.run()
    assert not at.exception and not at.error
    assert not at.dataframe
    assert any("seasonal baseline" in caption.value and "held-out" in caption.value for caption in at.caption)


def test_site_change_invalidates_preview_and_generates_selected_site(
    trained, session_trained, monkeypatch, downloads,
):
    monkeypatch.setenv("GRIDSIGHT_WORLD_MODEL_DIR", str(trained))
    monkeypatch.setenv("GRIDSIGHT_SESSION_MODEL_DIR", str(session_trained))
    at = _run()
    at.radio(key="wm_demand_mode").set_value("Predicted vehicle sessions").run()
    at.button(key="wm_compare").click().run()
    assert at.dataframe
    at.selectbox(key="wm_session_site").set_value("site1").run()
    assert not at.exception and not at.dataframe
    at.button(key="wm_compare").click().run()
    assert not at.exception and not at.error
    arrivals = pd.read_csv(io.StringIO(downloads["wm_download_arrivals"]))
    assert len(arrivals) > 0 and set(arrivals.site_id) == {"site1"}


def test_session_saved_background_projects_selected_future_timestamps(
    trained, session_trained, tmp_path, monkeypatch, downloads,
):
    output = tmp_path / "run"
    output.mkdir()
    (output / "ops_meta.json").write_text(json.dumps({"rated_kva": 80.0, "transformer_id": "T0"}))
    timestamps = pd.date_range("2025-06-12", periods=8, freq="15min", tz="UTC")
    pd.DataFrame({"ts": timestamps}).to_csv(output / "ops_timeseries.csv", index=False)
    pd.DataFrame({"transformer_id": ["T0"], "base_load_profile_id": ["synthetic_mixed"]}).to_csv(
        output / "grid_zones.csv", index=False)
    monkeypatch.setenv("GRIDSIGHT_WORLD_MODEL_DIR", str(trained))
    monkeypatch.setenv("GRIDSIGHT_SESSION_MODEL_DIR", str(session_trained))
    at = _run()
    at.radio(key="wm_demand_mode").set_value("Predicted vehicle sessions").run()
    at.text_input(key="wm_session_start").set_value("2025-07-01T08:00:00Z").run()
    at.selectbox(key="wm_background").set_value("Saved hub background").run()
    at.number_input(key="wm_session_horizon").set_value(4.0).run()
    at.button(key="wm_compare").click().run()
    assert not at.exception and not at.error
    frame = pd.read_csv(io.StringIO(downloads["wm_download_rollouts"]))
    expected = pd.date_range("2025-07-01T08:00:00Z", periods=16, freq="15min")
    for _, group in frame.groupby("scenario"):
        assert pd.to_datetime(group.ts, utc=True).tolist() == expected.tolist()
    assert any("assumed scenario" in caption.value for caption in at.caption)
