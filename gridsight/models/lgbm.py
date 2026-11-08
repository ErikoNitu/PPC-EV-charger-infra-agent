"""Model A: LightGBM quantile regression (p10/p50/p90) on the M1 features. Output: `forecast` contract.

`fit` uses only rows with ts < `train_end` (exclusive) when given. `predict` builds features from
history strictly before `start`. Quantiles are sorted so p10 <= p50 <= p90.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from gridsight.contracts.schemas import validate
from gridsight.features.model_a import CALENDAR_OF, FEATURE_SETS, build_features, build_training_frame

QUANTILES = {"p10": 0.1, "p50": 0.5, "p90": 0.9}
DEFAULT_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20,
                      subsample=0.8, subsample_freq=1, colsample_bytree=0.8)
WARMUP_H = 168  # history needed before the first usable training hour (lag_168h)


class LGBMQuantile:
    description = "LightGBM quantile regression on lag/calendar/weather features."

    def __init__(self, params: dict | None = None, seed: int = 42, version: str = "lgbm_quantile_v1",
                 features: str = "base") -> None:
        self.features = FEATURE_SETS[features]
        self.feature_set = features
        self.calendar = CALENDAR_OF[features]
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.seed = seed
        self.version = version
        self.models: dict[str, object] = {}
        self._hist: pd.DataFrame | None = None
        self._weather: pd.DataFrame | None = None

    @staticmethod
    def training_frame(site_hourly: pd.DataFrame, weather: pd.DataFrame | None,
                       train_end: pd.Timestamp | None = None, calendar: bool | str = False) -> pd.DataFrame:
        """Features + target for daily issue times using rows with ts < train_end (reusable across fits)."""
        sh = site_hourly if train_end is None else site_hourly[site_hourly.ts < pd.Timestamp(train_end)]
        first = (sh.ts.min() + pd.Timedelta(hours=WARMUP_H)).ceil("D")
        days = pd.date_range(first, sh.ts.max().floor("D") - pd.Timedelta(hours=23), freq="D")
        return build_training_frame(sh, weather, days, 24, calendar).dropna(subset=["y"])

    def fit(self, site_hourly: pd.DataFrame, weather: pd.DataFrame | None = None,
            train_end: pd.Timestamp | None = None, frame: pd.DataFrame | None = None) -> None:
        import lightgbm as lgb

        sh = site_hourly if train_end is None else site_hourly[site_hourly.ts < pd.Timestamp(train_end)]
        self._hist, self._weather = sh, weather
        if frame is None:
            frame = self.training_frame(site_hourly, weather, train_end, self.calendar)
        ds = lgb.Dataset(frame[self.features], frame["y"], free_raw_data=False)
        p = dict(self.params)
        rounds = p.pop("n_estimators")
        for name, alpha in QUANTILES.items():
            params = dict(objective="quantile", alpha=alpha, seed=self.seed, deterministic=True,
                          force_row_wise=True, num_threads=1, verbose=-1, bagging_seed=self.seed,
                          feature_fraction_seed=self.seed, **{("bagging_fraction" if k == "subsample" else
                          "bagging_freq" if k == "subsample_freq" else
                          "feature_fraction" if k == "colsample_bytree" else k): v for k, v in p.items()})
            self.models[name] = lgb.train(params, ds, num_boost_round=rounds)

    def update_history(self, site_hourly: pd.DataFrame, weather: pd.DataFrame | None = None) -> None:
        """Provide history for prediction (features use only ts < start). Does not refit."""
        self._hist, self._weather = site_hourly, weather

    def predict(self, site_ids: list[str], start: pd.Timestamp, horizon_h: int = 24) -> pd.DataFrame:
        if not self.models or self._hist is None:
            raise RuntimeError("fit() first")
        f = build_features(self._hist, self._weather, site_ids, pd.Timestamp(start), horizon_h, self.calendar)
        X = f[self.features]
        q = np.sort(np.column_stack([self.models[n].predict(X) for n in QUANTILES]), axis=1)
        q = np.clip(q, 0, None)
        out = pd.DataFrame({"entity_id": f.entity_id, "ts": f.ts, "p10": q[:, 0], "p50": q[:, 1], "p90": q[:, 2],
                            "model_version": self.version, "is_fallback": False})
        return validate("forecast", out)

    def save(self, directory) -> None:
        """Write the three boosters plus metadata (no history: callers supply it via update_history)."""
        import json
        from pathlib import Path

        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        for name, booster in self.models.items():
            booster.save_model(str(d / f"booster_{name}.txt"))
        (d / "model_meta.json").write_text(json.dumps(
            {"params": self.params, "seed": self.seed, "version": self.version, "features": self.feature_set}, indent=2))

    @classmethod
    def load(cls, directory) -> "LGBMQuantile":
        import json
        from pathlib import Path

        import lightgbm as lgb

        d = Path(directory)
        meta = json.loads((d / "model_meta.json").read_text())
        m = cls(meta["params"], seed=meta["seed"], version=meta["version"], features=meta["features"])
        m.models = {name: lgb.Booster(model_file=str(d / f"booster_{name}.txt")) for name in QUANTILES}
        return m

    def explain(self, forecast: pd.DataFrame) -> pd.DataFrame:
        imp = self.models["p50"].feature_importance("gain")
        top = self.features[int(np.argmax(imp))]
        return pd.DataFrame({"entity_id": forecast.entity_id, "ts": forecast.ts,
                             "driver": self.version, "detail": f"{self.description} Top feature: {top}."})


def as_run_model(model: LGBMQuantile, *, time_offset=pd.Timedelta(0)):
    """Adapt a trained model while retaining its source calendar for transferred data.

    ``sh`` and requested timestamps use the replay clock. The model's weather
    history must already use the original source clock, as initialized by the
    real-data loader. Predictions are returned on the requested replay clock.
    """
    offset = pd.Timedelta(time_offset)
    if pd.isna(offset):
        raise ValueError("forecast time offset must be finite")

    def _call(sh: pd.DataFrame, sites: list[str], ts: pd.DatetimeIndex) -> pd.DataFrame:
        history = sh.assign(ts=sh.ts - offset) if offset else sh
        model.update_history(history, model._weather)
        forecast = model.predict(sites, ts[0] - offset, len(ts))
        return forecast.assign(ts=forecast.ts + offset) if offset else forecast
    return _call
