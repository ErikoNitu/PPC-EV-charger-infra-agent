"""Chronological validation for session forecasts; never reads the configured test split."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from gridsight.contracts.config import load_config


def _utc(value) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError("Validation boundaries cannot be missing")
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def validate_session_model(model, source: Path, out: Path, config_path=None) -> dict:
    """Compare arrival predictions with a seasonal baseline on the configured val window.

    Arrival labels use only site and connection time. Dwell/energy labels additionally
    require a disconnection before validation ends, so outcomes in later windows are
    never inspected. Validation selects the arrival predictor; it never refits trees
    or adds validation rows to the joint training distribution.
    """
    cfg = load_config(config_path) if config_path else load_config()
    start = _utc(cfg["splits"]["val"][0])
    end = _utc(cfg["splits"]["val"][1]) + pd.Timedelta(days=1)
    if (start < _utc(model.metadata["train_end"]) or end <= start
            or start != start.floor("h") or end != end.floor("h")):
        raise ValueError("Validation must be a whole-hour window after the training cutoff")
    path = Path(source)
    if path.is_dir():
        path = path / "sessions.parquet"
    filters = [("connect_ts", ">=", start), ("connect_ts", "<", end)]
    starts = pd.read_parquet(path, columns=["site_id", "connect_ts"], filters=filters)
    report = {"status": "unavailable", "validation_start": start.isoformat(),
              "validation_end_exclusive": end.isoformat(), "energy_label": model.metadata["energy_label"],
              "n_validation_arrivals": int(len(starts)), "n_known_site_arrivals": 0,
              "unknown_sites": sorted(set(starts.site_id) - set(model.sites)),
              "limitations": [model.metadata.get("coverage_assumption", "Observation coverage is assumed"),
                              "Energy is historical delivered energy, not true requested demand.",
                              "Validation of a foreign dataset does not establish accuracy in Bucharest."]}
    if not starts.empty:
        known = starts[starts.site_id.isin(model.sites)]
        report["n_known_site_arrivals"] = int(len(known))
        if not known.empty:
            outcomes = pd.read_parquet(
                path, columns=["site_id", "connect_ts", "disconnect_ts", "kwh_delivered"],
                filters=filters + [("disconnect_ts", "<", end)])
            outcomes = outcomes[outcomes.site_id.isin(model.sites)].copy()
            if (not np.isfinite(outcomes.kwh_delivered).all() or (outcomes.kwh_delivered < 0).any()
                    or (outcomes.disconnect_ts < outcomes.connect_ts).any()):
                raise ValueError("Validation session labels must be finite, nonnegative and chronologically valid")
            hours = int((end - start) / pd.Timedelta(hours=1))
            rows, behavior_errors = [], []
            for site in model.sites:
                forecast = model.predict_behavior(start, site, horizon_h=hours)
                truth = known.loc[known.site_id == site, "connect_ts"].dt.floor("h").value_counts()
                actual = truth.reindex(pd.DatetimeIndex(forecast.ts), fill_value=0).to_numpy(dtype=float)
                raw = forecast.get("model_arrivals", forecast.expected_arrivals).to_numpy(dtype=float)
                baseline = forecast.seasonal_baseline.to_numpy(dtype=float)
                rows.append(pd.DataFrame({"site_id": site, "ts": forecast.ts, "actual_arrivals": actual,
                                          "model_arrivals": raw, "seasonal_baseline": baseline}))
                site_outcomes = outcomes[outcomes.site_id == site].copy()
                if not site_outcomes.empty:
                    site_outcomes["hour"] = site_outcomes.connect_ts.dt.floor("h")
                    predicted = forecast[["ts", "dwell_hours", "energy_proxy_kwh"]].rename(columns={"ts": "hour"})
                    matched = site_outcomes.merge(predicted, on="hour", validate="many_to_one")
                    dwell = (matched.disconnect_ts - matched.connect_ts).dt.total_seconds() / 3600
                    behavior_errors.append(pd.DataFrame({
                        "dwell_absolute_error_h": np.abs(dwell - matched.dwell_hours),
                        "energy_proxy_absolute_error_kwh": np.abs(matched.kwh_delivered - matched.energy_proxy_kwh)}))
            predictions = pd.concat(rows, ignore_index=True)
            model_mae = float((predictions.actual_arrivals - predictions.model_arrivals).abs().mean())
            baseline_mae = float((predictions.actual_arrivals - predictions.seasonal_baseline).abs().mean())
            selected = "lightgbm_poisson" if model_mae < baseline_mae else "seasonal_baseline"
            errors = pd.concat(behavior_errors, ignore_index=True) if behavior_errors else pd.DataFrame()
            report.update(status="evaluated", n_forecast_hours=len(predictions),
                          model_arrival_mae=model_mae, seasonal_arrival_mae=baseline_mae,
                          selected_arrival_predictor=selected, n_completed_validation_sessions=len(outcomes),
                          dwell_mae_h=float(errors.dwell_absolute_error_h.mean()) if len(errors) else None,
                          energy_proxy_mae_kwh=float(errors.energy_proxy_absolute_error_kwh.mean()) if len(errors) else None)
            model.metadata["arrival_selection"] = selected
    model.metadata["validation_status"] = report["status"]
    model.metadata["validation"] = report
    out = Path(out)
    model.save(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "validation_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    lines = ["# Session-world-model validation", "", f"Status: {report['status']}",
             f"Window: {start.isoformat()} through {end.isoformat()} (exclusive).", "",
             "Only validation rows are read. Trees and joint duration/energy donors remain train-only.",
             "Arrival predictor selection uses validation MAE; this report is not a held-out test score.", ""]
    if report["status"] == "evaluated":
        lines.extend([f"Learned arrival MAE: {report['model_arrival_mae']:.4g} sessions/hour.",
                      f"Seasonal baseline MAE: {report['seasonal_arrival_mae']:.4g} sessions/hour.",
                      f"Selected: {report['selected_arrival_predictor']}.",
                      f"Completed validation sessions: {report['n_completed_validation_sessions']}.", ""])
    else:
        lines.extend(["No validation arrivals for trained sites; this artifact remains unvalidated.", ""])
    lines.extend(["Limitations:", "", *[f"- {item}" for item in report["limitations"]]])
    (out / "validation_report.md").write_text("\n".join(lines) + "\n")
    return report
