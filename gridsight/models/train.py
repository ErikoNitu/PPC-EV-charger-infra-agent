"""Tune and train Model A (LightGBM quantile) on train, tuning on val. Never reads the test split.

    python -m gridsight.models.train --source synthetic
    python -m gridsight.models.train --source /path/to/dir_with_site_hourly_parquet

Artifacts (chosen params, tuning table, validation metrics) go to outputs/model_a/ (gitignored).
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gridsight.contracts.config import load_config
from gridsight.features.model_a import CALENDAR_OF
from gridsight.models.baselines import HourOfWeekMean, SeasonalNaive
from gridsight.models.datasets import load_data
from gridsight.models.evaluation import evaluate, to_markdown
from gridsight.models.lgbm import LGBMQuantile

GRID = dict(num_leaves=[7, 15], learning_rate=[0.05, 0.1], n_estimators=[200, 400])


def _ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def tune(sh, wx, splits, seed, grid=GRID, features: str = "base") -> tuple[dict, pd.DataFrame]:
    """Pick params by mean validation pinball loss (models fit on train rows only)."""
    best, best_score, table = None, np.inf, []
    frame = LGBMQuantile.training_frame(sh, wx, _ts(splits["val"][0]), CALENDAR_OF[features])
    for vals in itertools.product(*grid.values()):
        params = dict(zip(grid, vals))
        m = LGBMQuantile(params, seed=seed, features=features)
        m.fit(sh, wx, train_end=_ts(splits["val"][0]), frame=frame)
        m.update_history(sh, wx)
        r = evaluate({"lgbm": m}, sh, splits, "val").loc["lgbm"]
        score = float(np.mean([r.pinball_p10, r.pinball_p50, r.pinball_p90]))
        table.append({**params, "val_mean_pinball": score})
        if score < best_score:
            best, best_score = params, score
    return best, pd.DataFrame(table)


def train(source: str = "synthetic", out_dir: str | Path = "outputs/model_a", config_path=None,
          grid: dict | None = None) -> dict:
    cfg = load_config(config_path) if config_path else load_config()
    splits, seed = cfg["splits"], cfg["seeds"]["global"]
    val_stop = _ts(splits["val"][1]) + pd.Timedelta(days=1)
    d = load_data(source, splits, seed, cutoff=val_stop)
    sh, wx = d["site_hourly"], d["weather"]
    params, table = tune(sh, wx, splits, seed, grid or GRID)
    # validation comparison: best LGBM and baselines, all fit on train rows only
    train_end = _ts(splits["val"][0])
    best = LGBMQuantile(params, seed=seed)
    best.fit(sh, wx, train_end=train_end)
    best.update_history(sh, wx)
    base = {"seasonal_naive": SeasonalNaive(), "hour_of_week_mean": HourOfWeekMean()}
    for b in base.values():
        b.fit(sh, wx)  # baselines only use ts < issue time at predict(), like the LGBM history
    val = evaluate({**base, "lgbm_quantile": best}, sh, splits, "val")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "best_params.json").write_text(json.dumps({"params": params, "source": source, "seed": seed}, indent=2))
    # the train-only fit is what the pipeline loads (gridsight.run): it has never seen val or test rows
    best.version = f"lgbm_quantile_v1:{Path(source).name}"
    best.save(out / "model")
    table.to_csv(out / "tuning.csv", index=False)
    (out / "val_metrics.md").write_text(to_markdown(val))
    return dict(params=params, tuning=table, val=val)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="synthetic")
    ap.add_argument("--out", default="outputs/model_a")
    a = ap.parse_args()
    r = train(a.source, a.out)
    print("best params:", r["params"])
    print(to_markdown(r["val"]))


if __name__ == "__main__":
    main()
