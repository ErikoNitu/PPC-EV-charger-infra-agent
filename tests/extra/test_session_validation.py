import json

import numpy as np
import pandas as pd
import pytest
import yaml

from gridsight.extra.session_model import SessionModel, train_sessions
from gridsight.extra.session_validation import validate_session_model
from gridsight.extra.world_model import main


def _session(ts, identifier, site="site0", energy=6.0, duration=2):
    ts = pd.Timestamp(ts)
    return {"session_id": identifier, "source": "synthetic", "city": "Fixture city", "site_id": site,
            "station_id": identifier, "connect_ts": ts, "disconnect_ts": ts + pd.Timedelta(hours=duration),
            "done_charging_ts": pd.NaT, "kwh_delivered": energy, "kwh_requested": np.nan,
            "requested_departure_ts": pd.NaT}


@pytest.fixture
def source(tmp_path):
    rows = [_session(ts + pd.Timedelta(hours=9), f"s{i}")
            for i, ts in enumerate(pd.date_range("2025-01-01", periods=18, freq="D", tz="UTC"))]
    rows.append(_session("2025-01-15T13:00:00Z", "new-site", site="unseen"))
    # This future fixture row must never reach training or validation readers.
    rows[-2]["kwh_delivered"] = np.inf
    frame = pd.DataFrame(rows)
    for name in ("connect_ts", "disconnect_ts", "done_charging_ts", "requested_departure_ts"):
        frame[name] = pd.to_datetime(frame[name], utc=True)
    path = tmp_path / "sessions.parquet"
    frame.to_parquet(path, index=False)
    cfg = {"splits": {"train": ["2025-01-01", "2025-01-14"], "val": ["2025-01-15", "2025-01-16"],
                      "test": ["2025-01-17", "2025-01-18"]}, "seeds": {"global": 42}}
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg))
    return path, config, tmp_path / "trained"


def test_validation_reads_only_val_and_keeps_train_donors(source, monkeypatch):
    path, config, out = source
    model = train_sessions(path, out, config, rounds=5)
    donors = model.joint.copy(deep=True)
    calls = []
    original_read = pd.read_parquet

    def capture(*args, **kwargs):
        calls.append(kwargs)
        return original_read(*args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", capture)
    report = validate_session_model(model, path, out, config)
    assert report["status"] == "evaluated"
    assert report["n_validation_arrivals"] == 3
    assert report["n_known_site_arrivals"] == 2
    assert report["n_forecast_hours"] == 48
    assert report["unknown_sites"] == ["unseen"]
    assert report["n_completed_validation_sessions"] == 2
    assert np.isfinite(report["model_arrival_mae"])
    assert np.isfinite(report["dwell_mae_h"])
    pd.testing.assert_frame_equal(model.joint, donors)
    assert len(calls) == 2
    for call in calls:
        assert ("connect_ts", ">=", pd.Timestamp("2025-01-15", tz="UTC")) in call["filters"]
        assert ("connect_ts", "<", pd.Timestamp("2025-01-17", tz="UTC")) in call["filters"]
    assert calls[0]["columns"] == ["site_id", "connect_ts"]
    assert ("disconnect_ts", "<", pd.Timestamp("2025-01-17", tz="UTC")) in calls[1]["filters"]
    assert json.loads((out / "validation_metrics.json").read_text())["energy_label"] == "historical_delivered_energy_proxy"
    assert "not a held-out test score" in (out / "validation_report.md").read_text()


def test_validation_selects_better_baseline_without_refitting(source, monkeypatch):
    path, config, out = source
    model = train_sessions(path, out, config, rounds=5)
    original = model.predict_behavior
    before = (out / "arrivals.txt").read_bytes()
    monkeypatch.setattr(model, "predict_behavior", lambda *a, **kw: original(*a, **kw).assign(model_arrivals=1000.0))
    report = validate_session_model(model, path, out, config)
    assert report["selected_arrival_predictor"] == "seasonal_baseline"
    loaded = SessionModel.load(out)
    future = loaded.predict_arrivals("2025-02-01T00:00:00Z", "site0")
    np.testing.assert_array_equal(future.expected_arrivals, future.seasonal_baseline)
    assert loaded.metadata["validation_status"] == "evaluated"
    assert (out / "arrivals.txt").read_bytes() == before


def test_no_validation_data_is_reported_as_unvalidated(source):
    path, config, out = source
    model = train_sessions(path, out, config, rounds=5)
    cfg = yaml.safe_load(config.read_text())
    cfg["splits"]["val"] = ["2025-02-01", "2025-02-02"]
    config.write_text(yaml.safe_dump(cfg))
    report = validate_session_model(model, path, out, config)
    assert report["status"] == "unavailable"
    assert report["n_validation_arrivals"] == 0
    assert model.metadata["validation_status"] == "unavailable"
    assert "remains unvalidated" in (out / "validation_report.md").read_text()


def test_rejects_validation_overlap_before_reading_data(source):
    path, config, out = source
    model = train_sessions(path, out, config, rounds=5)
    cfg = yaml.safe_load(config.read_text())
    cfg["splits"]["val"][0] = "2025-01-14"
    config.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="after the training cutoff"):
        validate_session_model(model, path / "missing", out, config)


def test_training_cli_writes_portable_model_and_validation_report(source, monkeypatch, capsys):
    path, config, out = source
    monkeypatch.setattr("sys.argv", ["world-model", "train-sessions", "--sessions", str(path),
                                    "--out", str(out), "--config", str(config), "--rounds", "5"])
    main()
    assert "Saved session model" in capsys.readouterr().out
    assert (out / "behavior_model.json").exists()
    assert (out / "joint_sessions.parquet").exists()
    assert (out / "validation_metrics.json").exists()
    loaded = SessionModel.load(out)
    assert loaded.metadata["sites"] == ["site0"]
    assert loaded.metadata["training_sessions"] == 14
