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
    a = ap.parse_args()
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


if __name__ == "__main__":
    main()
