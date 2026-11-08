import numpy as np
import pandas as pd
import pytest
import yaml

from gridsight.models import datasets
from gridsight.models import train as training

SPLITS = {"train": ["2025-01-01", "2025-01-21"], "val": ["2025-01-22", "2025-01-28"],
          "test": ["2025-01-29", "2025-01-31"]}
STOP = pd.Timestamp("2025-01-29T00:00:00Z")


def test_real_parquet_cutoff_filters_labels_and_weather_before_validation(tmp_path, monkeypatch):
    data = datasets.synthetic_history("2025-01-01", "2025-01-31", seed=2, n_sites=1)
    # Rows beyond the cutoff deliberately violate the contract. Filtering after
    # loading/validation would inspect them and fail this training-only read.
    data["site_hourly"].loc[data["site_hourly"].ts >= STOP, "energy_kwh"] = -1.0
    data["weather"].loc[data["weather"].ts >= STOP, "temp_c"] = np.inf
    for name, frame in data.items():
        frame.to_parquet(tmp_path / f"{name}.parquet", index=False)
    original, seen = pd.read_parquet, []

    def read(path, **kwargs):
        seen.append((path.name, kwargs))
        frame = original(path, **kwargs)
        assert (frame.ts < STOP).all()
        return frame

    monkeypatch.setattr(pd, "read_parquet", read)
    loaded = datasets.load_data(str(tmp_path), SPLITS, cutoff=STOP)
    assert seen == [("site_hourly.parquet", {"filters": [("ts", "<", STOP)]}),
                    ("weather.parquet", {"filters": [("ts", "<", STOP)]})]
    assert loaded["site_hourly"].ts.max() == STOP - pd.Timedelta(hours=1)
    assert loaded["weather"].ts.max() == STOP - pd.Timedelta(hours=1)


def test_evaluation_default_read_remains_unrestricted(tmp_path, monkeypatch):
    data = datasets.synthetic_history("2025-01-01", "2025-01-31", seed=2, n_sites=1)
    for name, frame in data.items():
        frame.to_parquet(tmp_path / f"{name}.parquet", index=False)
    original, seen = pd.read_parquet, []

    def read(path, **kwargs):
        seen.append(kwargs)
        return original(path, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", read)
    loaded = datasets.load_data(str(tmp_path), SPLITS)
    assert seen == [{}, {}]
    assert loaded["site_hourly"].ts.max() == pd.Timestamp("2025-01-31T23:00:00Z")


@pytest.mark.parametrize("source", ["synthetic", "real"])
def test_training_entry_passes_validation_stop_and_saves_train_only_model(tmp_path, monkeypatch, source):
    config = tmp_path / "training.yaml"
    config.write_text(yaml.safe_dump({"splits": SPLITS, "seeds": {"global": 2}}))
    if source == "real":
        directory = tmp_path / "data"
        directory.mkdir()
        for name, frame in datasets.synthetic_history("2025-01-01", "2025-01-31", seed=2, n_sites=1).items():
            frame.to_parquet(directory / f"{name}.parquet", index=False)
        source = str(directory)
    original, seen = training.load_data, []

    def read(*args, **kwargs):
        seen.append(kwargs["cutoff"])
        loaded = original(*args, **kwargs)
        assert (loaded["site_hourly"].ts < STOP).all()
        assert (loaded["weather"].ts < STOP).all()
        return loaded

    monkeypatch.setattr(training, "load_data", read)
    result = training.train(source, tmp_path / "model_a", config_path=config,
                            grid={"num_leaves": [3], "learning_rate": [0.1], "n_estimators": [3]})
    assert seen == [STOP]
    assert set(result["val"].index) == {"seasonal_naive", "hour_of_week_mean", "lgbm_quantile"}
    assert (result["val"].n > 0).all()
    assert (tmp_path / "model_a" / "model" / "model_meta.json").exists()


@pytest.mark.parametrize("source", ["synthetic", "synthetic_stress"])
def test_synthetic_cutoff_preserves_the_shared_history_prefix(source):
    complete = datasets.load_data(source, SPLITS, seed=2)
    bounded = datasets.load_data(source, SPLITS, seed=2, cutoff=STOP)
    for name in ("site_hourly", "weather"):
        expected = complete[name].loc[complete[name].ts < STOP].reset_index(drop=True)
        pd.testing.assert_frame_equal(bounded[name], expected)


def test_missing_weather_is_still_optional_and_invalid_cutoff_is_rejected(tmp_path):
    datasets.synthetic_history("2025-01-01", "2025-01-31", n_sites=1)["site_hourly"].to_parquet(
        tmp_path / "site_hourly.parquet", index=False)
    assert datasets.load_data(str(tmp_path), SPLITS, cutoff=STOP)["weather"] is None
    with pytest.raises(ValueError, match="cutoff"):
        datasets.load_data(str(tmp_path), SPLITS, cutoff=pd.NaT)


def test_error_analysis_entry_reads_only_through_validation(tmp_path, monkeypatch):
    from gridsight.models import error_analysis

    directory = tmp_path / "data"
    directory.mkdir()
    for name, frame in datasets.synthetic_history("2025-01-01", "2025-01-31", seed=2, n_sites=1).items():
        if name == "site_hourly":
            frame.loc[frame.ts >= STOP, "energy_kwh"] = -1.0
        frame.to_parquet(directory / f"{name}.parquet", index=False)
    monkeypatch.setattr(error_analysis, "load_config", lambda: {"splits": SPLITS, "seeds": {"global": 2}})
    monkeypatch.setattr(error_analysis, "GRID", {"num_leaves": [3], "learning_rate": [0.1], "n_estimators": [3]})
    original, seen = error_analysis.load_data, []

    def read(*args, **kwargs):
        seen.append(kwargs["cutoff"])
        return original(*args, **kwargs)

    monkeypatch.setattr(error_analysis, "load_data", read)
    result = error_analysis.analyse(str(directory), tmp_path / "analysis")
    assert seen == [STOP]
    assert (result["sh"].ts < STOP).all()
    assert result["tables"]["before"].loc["overall", "n"] == 7 * 24
