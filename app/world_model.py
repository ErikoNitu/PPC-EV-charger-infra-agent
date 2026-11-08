"""World-model previews for an aggregate queue or forecast vehicle sessions."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

_ARTIFACTS = ("model.json", "ensemble.pt", "loading_pct.txt", "voltage_pu.txt")


def find_model_dir(out: Path) -> Path:
    override = os.environ.get("GRIDSIGHT_WORLD_MODEL_DIR")
    if override is not None:
        if not override.strip():
            raise ValueError("GRIDSIGHT_WORLD_MODEL_DIR must name a trained model directory")
        return Path(override).expanduser()
    gpu = Path(out) / "world_model_gpu"
    return gpu if (gpu / "model.json").is_file() else Path(out) / "world_model"


def artifact_signature(directory: Path) -> tuple:
    """Cache key changes when metadata or either backend's weights change."""
    directory = Path(directory)
    if not (directory / "model.json").is_file():
        raise ValueError(f"No trained world model in {directory}. Train one first, or set "
                         "GRIDSIGHT_WORLD_MODEL_DIR to its directory; see docs/world_model.md.")
    try:
        signature = []
        for name in _ARTIFACTS:
            path = directory / name
            stat = path.stat() if path.is_file() else None
            signature.append((name, stat.st_mtime_ns if stat else None, stat.st_size if stat else None))
        return tuple(signature)
    except OSError as exc:
        raise ValueError(f"Cannot inspect world-model artifacts in {directory}: {exc}") from exc


def _limits(model):
    try:
        limits = model.metadata["grid_limits"]
        loading = float(limits["max_loading_pct"])
        voltage = np.asarray(limits["voltage_pu"], dtype=float)
        if (not np.isfinite(loading) or loading <= 0 or voltage.shape != (2,)
                or not np.isfinite(voltage).all() or not 0 < voltage[0] <= voltage[1]):
            raise ValueError("invalid grid thresholds")
        return loading, voltage
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("World-model metadata has missing or invalid grid limits; retrain the model") from exc


def load_model(directory: Path):
    """Load either saved backend on CPU without importing it during app startup."""
    artifact_signature(directory)
    try:
        from gridsight.extra.world_model import WorldModel

        model = WorldModel.load(directory, device="cpu")
        _limits(model)
        probe = model.predict(0.0, 0.0)
        if not np.isfinite(probe[["loading_pct", "voltage_pu"]].to_numpy()).all():
            raise ValueError("the saved weights or normalization produce nonfinite predictions")
        return model
    except Exception as exc:
        raise ValueError(f"Cannot load world model from {directory}: {exc}. "
                         "Check the saved artifacts and install the [world] extra for a neural model.") from exc


def _time_index(values) -> pd.DatetimeIndex:
    try:
        if any(pd.Timestamp(value).tzinfo is None for value in values):
            raise ValueError("timestamps must include a timezone")
        index = pd.DatetimeIndex(pd.to_datetime(values, utc=True))
        if (not len(index) or index.hasnans or not index.is_unique or not index.is_monotonic_increasing
                or not (index == index.floor("15min")).all()
                or (len(index) > 1 and not (index[1:] - index[:-1] == pd.Timedelta(minutes=15)).all())):
            raise ValueError("timestamps must be nonempty, unique, sorted and spaced every 15 minutes")
        return index
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid operations timestamps: {exc}") from exc


def hub_background(model, out: Path) -> pd.Series:
    """Rebuild the hub's gross base load from its effective rating and zone profile.

    The catalog rating may differ from the operations demo rating. PV is reported
    separately by operations and is deliberately absent from this grid profile.
    """
    try:
        out = Path(out)
        meta = json.loads((out / "ops_meta.json").read_text())
        rated = float(meta["rated_kva"])
        if not np.isfinite(rated) or not np.isclose(rated, model.spec.rated_kva, rtol=1e-9, atol=0):
            raise ValueError(f"hub transformer rating {rated:g} kVA does not match the model's "
                             f"{model.spec.rated_kva:g} kVA; use a matching model or a hypothetical profile")
        timeseries = pd.read_csv(out / "ops_timeseries.csv")
        index = _time_index(timeseries["ts"])
        zones = pd.read_csv(out / "grid_zones.csv")
        profiles = zones.loc[zones.transformer_id == meta["transformer_id"], "base_load_profile_id"]
        if profiles.empty or profiles.isna().any() or profiles.nunique() != 1:
            raise ValueError("the hub transformer needs one unambiguous base_load_profile_id in grid_zones.csv")
        from gridsight.grid.profiles import base_load_kw

        background = base_load_kw(profiles.iloc[0], rated, index)
        values = background.to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or (values > model.spec.max_base_kw).any():
            raise ValueError("the hub background is outside the model's supported load domain")
        return background
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"Cannot use the current hub background: {exc}") from exc


def _finite_columns(frame: pd.DataFrame, columns) -> None:
    try:
        values = frame[list(columns)].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("values must be finite")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid world-model results ({', '.join(columns)}): {exc}") from exc


def compare_caps(model, *, initial_kwh: float, base_kw, caps_kw=(20.0, 60.0),
                 power_factor=0.95, supply_voltage_pu=1.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare two constant caps with all requested energy available initially."""
    from gridsight.ops.simulator import STEP_H

    caps = np.asarray(caps_kw, dtype=float)
    if caps.shape != (2,) or not np.isfinite(caps).all() or (caps < 0).any() or (caps > model.spec.max_charge_kw).any():
        raise ValueError(f"Choose two finite caps within 0–{model.spec.max_charge_kw:g} kW")
    if not np.isfinite(initial_kwh) or initial_kwh < 0:
        raise ValueError("Initial queue energy must be finite and nonnegative")
    base = np.asarray(base_kw, dtype=float)
    if (base.ndim != 1 or not len(base) or not np.isfinite(base).all()
            or (base < 0).any() or (base > model.spec.max_base_kw).any()):
        raise ValueError(f"Background load must be a nonempty sequence within 0–{model.spec.max_base_kw:g} kW")
    index = _time_index(base_kw.index) if isinstance(base_kw, pd.Series) and isinstance(base_kw.index, pd.DatetimeIndex) else None
    loading_limit, voltage_limits = _limits(model)
    rollouts, summary = [], []
    for scenario, cap in zip(("A", "B"), caps):
        frame = model.rollout(initial_kwh, base, np.full(len(base), cap), power_factor, supply_voltage_pu).copy()
        _finite_columns(frame, ["applied_power_kw", "delivered_kwh", "remaining_kwh", "loading_pct", "voltage_pu"])
        std_columns = [name for name in frame if name.endswith("_std")]
        _finite_columns(frame, std_columns)
        if std_columns and (frame[std_columns] < 0).any().any():
            raise ValueError("World-model disagreement must be nonnegative")
        if len(frame) != len(base):
            raise ValueError("World-model rollout returned an unexpected number of steps")
        frame["overload"] = frame.loading_pct > loading_limit
        frame["voltage_violation"] = ~frame.voltage_pu.between(*voltage_limits)
        frame = frame.assign(scenario=scenario, cap_kw=float(cap))
        if index is not None:
            frame["ts"] = index
        rollouts.append(frame)
        summary.append({"scenario": scenario, "cap_kw": float(cap), "delivered_kwh": float(frame.delivered_kwh.sum()),
                        "remaining_kwh": float(frame.remaining_kwh.iloc[-1]), "peak_loading_pct": float(frame.loading_pct.max()),
                        "min_voltage_pu": float(frame.voltage_pu.min()), "overload_hours": float(frame.overload.sum() * STEP_H),
                        "voltage_violation_hours": float(frame.voltage_violation.sum() * STEP_H)})
    return pd.concat(rollouts, ignore_index=True), pd.DataFrame(summary)


def verify_rollouts(model, rollouts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Check the actual applied actions against the same pandapower topology."""
    from gridsight.extra.world_model import PhysicsOracle

    if rollouts.empty or "scenario" not in rollouts or rollouts.scenario.isna().any():
        raise ValueError("Physics verification needs nonempty, labeled scenario rollouts")
    _finite_columns(rollouts, ["base_load_kw", "applied_power_kw", "power_factor", "supply_voltage_pu", "loading_pct", "voltage_pu"])
    loading_limit, voltage_limits = _limits(model)
    # Session previews preserve exact energy accounting but check grid response at
    # the highest instantaneous power within each quarter hour.
    grid_power = rollouts.get("grid_query_power_kw", rollouts.applied_power_kw)
    if "grid_query_power_kw" in rollouts:
        _finite_columns(rollouts, ["grid_query_power_kw"])
        if (grid_power < rollouts.applied_power_kw - 1e-8).any():
            raise ValueError("Grid-check power cannot be below the interval-average applied power")
    actual = PhysicsOracle(model.spec).predict(rollouts.base_load_kw, grid_power,
                                               rollouts.power_factor, rollouts.supply_voltage_pu)
    _finite_columns(actual, ["loading_pct", "voltage_pu"])
    if len(actual) != len(rollouts):
        raise ValueError("Physics verification returned an unexpected number of steps")
    detailed = rollouts.copy()
    detailed["actual_loading_pct"] = actual.loading_pct.to_numpy()
    detailed["actual_voltage_pu"] = actual.voltage_pu.to_numpy()
    detailed["actual_overload"] = detailed.actual_loading_pct > loading_limit
    detailed["actual_voltage_violation"] = ~detailed.actual_voltage_pu.between(*voltage_limits)
    # Derive flags from the saved thresholds, including when checking a copied table.
    detailed["overload"] = detailed.loading_pct > loading_limit
    detailed["voltage_violation"] = ~detailed.voltage_pu.between(*voltage_limits)
    summary = []
    for scenario, frame in detailed.groupby("scenario", sort=False):
        predicted_unsafe = frame.overload | frame.voltage_violation
        actual_unsafe = frame.actual_overload | frame.actual_voltage_violation
        summary.append({"scenario": scenario,
                        "loading_mae": float((frame.loading_pct - frame.actual_loading_pct).abs().mean()),
                        "voltage_mae": float((frame.voltage_pu - frame.actual_voltage_pu).abs().mean()),
                        "missed_overload_steps": int((frame.actual_overload & ~frame.overload).sum()),
                        "missed_voltage_steps": int((frame.actual_voltage_violation & ~frame.voltage_violation).sum()),
                        "false_unsafe_steps": int((predicted_unsafe & ~actual_unsafe).sum())})
    return detailed, pd.DataFrame(summary)


def find_session_model_dir(out: Path) -> Path:
    override = os.environ.get("GRIDSIGHT_SESSION_MODEL_DIR")
    if override is not None:
        if not override.strip():
            raise ValueError("GRIDSIGHT_SESSION_MODEL_DIR must name a trained session-model directory")
        return Path(override).expanduser()
    return Path(out) / "session_world_model"


def session_artifact_signature(directory: Path) -> tuple:
    directory = Path(directory)
    try:
        signature = []
        for name in ("behavior_model.json", "arrivals.txt", "joint_sessions.parquet"):
            stat = (directory / name).stat()
            signature.append((name, stat.st_mtime_ns, stat.st_size))
        return tuple(signature)
    except OSError as exc:
        raise ValueError(f"No complete trained session model in {directory}. Run the train-sessions command "
                         "or set GRIDSIGHT_SESSION_MODEL_DIR; see docs/world_model.md.") from exc


def load_session_model(directory: Path):
    session_artifact_signature(directory)
    try:
        from gridsight.extra.session_model import SessionModel

        return SessionModel.load(directory)
    except Exception as exc:
        raise ValueError(f"Cannot load session model from {directory}: {exc}") from exc


def _forecast_index(start, horizon_h) -> pd.DatetimeIndex:
    try:
        start = pd.Timestamp(start)
        horizon = float(horizon_h)
        if start.tzinfo is None or pd.isna(start):
            raise ValueError("forecast start must include a timezone")
        start = start.tz_convert("UTC")
        if (not np.isfinite(horizon) or not 0 < horizon <= 24
                or not np.isclose(horizon * 4, round(horizon * 4), rtol=0, atol=1e-8)
                or start != start.floor("15min")):
            raise ValueError("forecast start and horizon must use 15-minute steps, with a horizon up to 24 hours")
        return pd.date_range(start, periods=int(round(horizon * 4)), freq="15min")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid forecast window: {exc}") from exc


def future_hub_background(model, out: Path, start, horizon_h: float) -> pd.Series:
    """Rebuild the saved assumed profile at future times; this is not a learned load forecast."""
    index = _forecast_index(start, horizon_h)
    try:
        out = Path(out)
        meta = json.loads((out / "ops_meta.json").read_text())
        rated = float(meta["rated_kva"])
        if not np.isfinite(rated) or not np.isclose(rated, model.spec.rated_kva, rtol=1e-9, atol=0):
            raise ValueError("hub transformer rating does not match the trained grid model")
        zones = pd.read_csv(out / "grid_zones.csv", dtype={"transformer_id": str})
        profiles = zones.loc[zones.transformer_id == str(meta["transformer_id"]), "base_load_profile_id"]
        if profiles.empty or profiles.isna().any() or profiles.nunique() != 1:
            raise ValueError("the hub needs one unambiguous background profile")
        from gridsight.grid.profiles import base_load_kw

        background = base_load_kw(profiles.iloc[0], rated, index)
        if (not np.isfinite(background).all() or (background < 0).any()
                or (background > model.spec.max_base_kw).any()):
            raise ValueError("the hub background is outside the model's supported load domain")
        return background
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Cannot use the future hub background: {exc}") from exc


def compare_predicted_sessions(grid_model, session_model, *, site_id: str, start, horizon_h: float,
                               seed: int, base_kw, caps_kw=(20.0, 60.0), charger_max_kw=6.6,
                               power_factor=0.95, supply_voltage_pu=1.0):
    """Draw one future session scenario, then compare both caps on that same demand."""
    from gridsight.extra.session_rollout import compare_session_caps

    index = _forecast_index(start, horizon_h)
    if index[0] < pd.Timestamp(session_model.metadata["train_end"]):
        raise ValueError("Forecast start must be at or after the session model's training cutoff")
    if not np.isfinite(charger_max_kw) or not 0 < charger_max_kw <= grid_model.spec.max_charge_kw:
        raise ValueError("Per-vehicle charging power must be positive and within the grid model's charging limit")
    if isinstance(base_kw, pd.Series) and isinstance(base_kw.index, pd.DatetimeIndex):
        if not base_kw.index.equals(index):
            raise ValueError("Background timestamps must match the selected forecast window")
    base = np.asarray(base_kw, dtype=float)
    if base.ndim != 1 or len(base) != len(index):
        raise ValueError("Background needs one value per forecast step")
    background = pd.Series(base, index=index, name="base_load_kw")
    generated = session_model.sample_scenarios(index[0], site_id, horizon_h=horizon_h, seed=seed)
    if (not generated.empty and ((generated.connect_ts < index[0]).any()
                                or (generated.connect_ts >= index[-1] + pd.Timedelta(minutes=15)).any())):
        raise ValueError("Session generator returned arrivals outside the selected forecast window")
    rollouts, summary, session_results = compare_session_caps(
        grid_model, generated, background, caps_kw=caps_kw, charger_max_kw=charger_max_kw,
        power_factor=power_factor, supply_voltage_pu=supply_voltage_pu)
    _finite_columns(rollouts, ["loading_pct", "voltage_pu", "delivered_kwh", "remaining_kwh"])
    return rollouts, summary, session_results, generated
