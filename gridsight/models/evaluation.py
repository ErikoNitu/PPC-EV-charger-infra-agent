"""Metrics and split evaluation for Model A.

This is the ONLY module allowed to read the `test` split (see AGENTS.md). Tuning code calls
`evaluate(..., split="val")`; `split="test"` is used only by `main()` for the final report.

    python -m gridsight.models.evaluation --source synthetic
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gridsight.contracts.config import load_config
from gridsight.models.baselines import HourOfWeekMean, SeasonalNaive
from gridsight.models.datasets import load_data
from gridsight.models.lgbm import LGBMQuantile

QS = {"p10": 0.1, "p50": 0.5, "p90": 0.9}


def pinball(y: np.ndarray, q: np.ndarray, alpha: float) -> float:
    d = y - q
    return float(np.mean(np.maximum(alpha * d, (alpha - 1) * d)))


def metrics(fc: pd.DataFrame, truth: pd.DataFrame) -> dict[str, float]:
    """fc: forecast contract; truth: site_hourly. Rows without truth are ignored."""
    t = truth.drop_duplicates(["site_id", "ts"]).rename(columns={"site_id": "entity_id", "energy_kwh": "y"})
    m = fc.merge(t[["entity_id", "ts", "y"]], on=["entity_id", "ts"], how="inner")
    y = m.y.to_numpy()
    out = {f"pinball_{k}": pinball(y, m[k].to_numpy(), a) for k, a in QS.items()}
    out["mae"] = float(np.mean(np.abs(y - m.p50)))
    out["wape"] = float(np.abs(y - m.p50).sum() / max(np.abs(y).sum(), 1e-9))
    out["coverage_p10_p90"] = float(((y >= m.p10) & (y <= m.p90)).mean())
    out["n"] = int(len(m))
    return out


def evaluate(models: dict, site_hourly: pd.DataFrame, splits: dict, split: str = "val",
             horizon_h: int = 24) -> pd.DataFrame:
    """Rolling daily forecasts (issued 00:00 UTC) over the split range; one metrics row per model."""
    lo, hi = splits[split]
    days = pd.date_range(pd.Timestamp(lo, tz="UTC"), pd.Timestamp(hi, tz="UTC"), freq="D")
    sites = sorted(site_hourly.site_id.unique())
    rows = []
    for name, model in models.items():
        fc = pd.concat([model.predict(sites, d, horizon_h) for d in days], ignore_index=True)
        rows.append({"model": name, **metrics(fc, site_hourly)})
    return pd.DataFrame(rows).set_index("model")


def to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| model | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for name, r in df.iterrows():
        lines.append(f"| {name} | " + " | ".join(str(int(r[c])) if c == "n" else f"{r[c]:.4g}" for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="synthetic")
    ap.add_argument("--out", default="outputs/model_a")
    ap.add_argument("--world-model", type=Path, help="evaluate a saved hub world model instead of Model A")
    ap.add_argument("--world-days", type=int, default=8, help="held-out synthetic days for world-model evaluation")
    ap.add_argument("--world-device", choices=("auto", "cpu", "cuda"), default="cpu")
    ap.add_argument("--world-workers", type=int, default=1)
    a = ap.parse_args()
    if a.world_model is not None:
        try:
            evaluate_world_model(a.world_model, a.world_days, a.world_device, a.world_workers)
        except (ValueError, FileNotFoundError, ImportError) as exc:
            ap.exit(1, f"world-model evaluation: {exc}\n")
        return
    cfg = load_config()
    splits, seed = cfg["splits"], cfg["seeds"]["global"]
    out = Path(a.out)
    params_path = out / "best_params.json"
    if not params_path.exists():
        raise SystemExit(f"evaluation: {params_path} not found. Run `make train SOURCE={a.source}` first "
                         "(it tunes on val and writes the chosen parameters).")
    saved = json.loads(params_path.read_text())  # chosen on val by `make train`
    params, features = saved["params"], saved.get("features", "base")
    d = load_data(a.source, splits, seed)
    sh, wx = d["site_hourly"], d["weather"]
    test_start = pd.Timestamp(splits["test"][0], tz="UTC")
    # final model: train + val only (no test rows); baselines see the same history
    final = LGBMQuantile(params, seed=seed, features=features)
    final.fit(sh, wx, train_end=test_start)
    final.update_history(sh, wx)  # rolling forecasts use observed history before each issue time
    base = {"seasonal_naive": SeasonalNaive(), "hour_of_week_mean": HourOfWeekMean()}
    for b in base.values():
        b.fit(sh, wx)  # predict() only uses ts < issue time
    models = {**base, "lgbm_quantile": final}
    res = evaluate(models, sh, splits, "test")
    res.to_csv(out / "test_metrics.csv")
    text = f"source={a.source} (metrics on {'SYNTHETIC' if a.source.startswith('synthetic') else 'real'} data)\n\n" + to_markdown(res)
    for name, (lo, hi) in (cfg.get("stress_windows") or {}).items():
        res_s = evaluate_window(models, sh, lo, hi)
        if res_s is None:
            continue
        res_s.to_csv(out / f"stress_{name}_metrics.csv")
        text += (f"\n\n### Stress window `{name}` ({lo} to {hi})\n\nSame final model (fit before the test split), "
                 "rolling forecasts with observed history. Reported separately; never used for tuning.\n\n"
                 + to_markdown(res_s))
    (out / "test_metrics.md").write_text(text)
    print(text)


def evaluate_window(models: dict, site_hourly: pd.DataFrame, lo: str, hi: str) -> pd.DataFrame | None:
    """Metrics over an extra date window (e.g. a regime shift); None when the data does not cover it."""
    lo_ts, hi_ts = pd.Timestamp(lo, tz="UTC"), pd.Timestamp(hi, tz="UTC")
    if site_hourly.empty or site_hourly.ts.max() < hi_ts or site_hourly.ts.min() > lo_ts:
        return None
    return evaluate(models, site_hourly, {"window": [lo, hi]}, "window")


def evaluate_world_model(directory: Path, days: int = 8, device: str = "cpu", workers: int = 1) -> pd.DataFrame:
    """Generate unseen synthetic scenarios here only; never feed them back into training.

    The simple reference ignores transformer losses and assumes nominal voltage. This is
    a simulator-emulation evaluation, not evidence about actual Bucharest grid performance.
    """
    from gridsight.extra.world_model import TARGETS, WorldModel, simulation_data
    from gridsight.grid.profiles import POWER_FACTOR

    model = WorldModel.load(directory, device=device)
    seen = model.metadata["train_scenarios"] + model.metadata["val_scenarios"]
    first = max(seen) + 1
    print(f"Evaluating {days} unseen synthetic days starting at scenario {first}...", flush=True)
    rich = model.metadata.get("backend") == "neural"
    test = simulation_data(model.spec, days, model.metadata["seed"], first_day=first, rich=rich, workers=workers)
    pf, vm = test.get("power_factor", POWER_FACTOR), test.get("supply_voltage_pu", 1.0)
    predictions = {
        "lossless_baseline": pd.DataFrame({
            "loading_pct": 100.0 * (test.base_load_kw + test.charge_kw) / (model.spec.rated_kva * pf * vm),
            "voltage_pu": np.broadcast_to(vm, (len(test),))}),
        "world_model": model.predict(test.base_load_kw, test.charge_kw, pf, vm)}
    limits = model.metadata["grid_limits"]

    def unsafe(frame):
        return ((frame.loading_pct > limits["max_loading_pct"])
                | (frame.voltage_pu < limits["voltage_pu"][0]) | (frame.voltage_pu > limits["voltage_pu"][1]))

    actual_unsafe = unsafe(test)
    rows = []
    detailed = test.copy()
    for name, prediction in predictions.items():
        row = {"model": name, "n": len(test)}
        for target in TARGETS:
            error = prediction[target].to_numpy() - test[target].to_numpy()
            row.update({target + "_mae": float(np.abs(error).mean()),
                        target + "_max_error": float(np.abs(error).max())})
            detailed[f"{name}_{target}"] = prediction[target]
            if target + "_std" in prediction:
                detailed[f"{name}_{target}_std"] = prediction[target + "_std"]
        row["unsafe_steps"] = int(actual_unsafe.sum())
        row["missed_unsafe_steps"] = int((actual_unsafe & ~unsafe(prediction)).sum())
        rows.append(row)
    result = pd.DataFrame(rows).set_index("model")
    result.to_csv(directory / "test_metrics.csv")
    detailed.to_csv(directory / "test_predictions.csv", index=False)
    report = ("# Hub world model evaluation\n\nSYNTHETIC: unseen day scenarios from the same fixed pandapower "
              "topology. No real-grid validation. Test scenarios are never used for fitting or early stopping.\n\n"
              f"Scenarios: {first} through {first + days - 1}; seed: {model.metadata['seed']}. "
              "Loading errors are percentage points; voltage errors are p.u.\n\n" + to_markdown(result)
              + "\n\n`missed_unsafe_steps` counts physics violations that the predictor missed. "
              "Predicted limits are not a safety guarantee. Neural ensemble standard deviations in the "
              "prediction file measure disagreement, not calibrated confidence. "
              "The model is not installed as the live controller.\n")
    (directory / "test_metrics.md").write_text(report)
    print(report)
    return result


if __name__ == "__main__":
    main()
