"""Feature attributions. Generic `Explainer` interface; Model A via LightGBM native `pred_contrib`.

`pred_contrib=True` returns exact TreeSHAP values (per feature, plus a bias column), so the `shap`
package is not needed and is not a dependency.

Model B (M3) does not exist yet. `ModelBExplainer` is a documented stub: to add it, implement
`Explainer.explain_rows(X, top_k)` for the Model B feature frame (the same way as `LGBMExplainer`,
e.g. via `pred_contrib` if Model B is a LightGBM booster) and return it from `get_explainer`.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd

from gridsight.features.model_a import build_features


class Explainer(Protocol):
    """Anything that can attribute a prediction to input features."""

    def explain_rows(self, X: pd.DataFrame, top_k: int = 5) -> dict:
        """Aggregate attribution over the rows of X. Returns the `feature_attributions` dict."""
        ...


def top_features(contrib: np.ndarray, X: pd.DataFrame, top_k: int) -> list[dict]:
    """Mean contribution per feature over rows, sorted by |contribution| desc (ties by name)."""
    mean_c = np.nanmean(contrib, axis=0)
    mean_v = X.astype(float).mean(axis=0, skipna=True).to_numpy()
    items = [{"feature": f, "contribution": round(float(c), 6),
              "value": None if np.isnan(v) else round(float(v), 6)}
             for f, c, v in zip(X.columns, mean_c, mean_v)]
    items.sort(key=lambda d: (-abs(d["contribution"]), d["feature"]))
    return items[:top_k]


class LGBMExplainer:
    """Model A (`gridsight.models.lgbm.LGBMQuantile`) explainer on the p50 booster."""

    def __init__(self, model, target: str = "p50", *, time_offset=pd.Timedelta(0)) -> None:
        if target not in model.models:
            raise RuntimeError("model must be fit() before explaining")
        self.model, self.target = model, target
        self.time_offset = pd.Timedelta(time_offset)
        if pd.isna(self.time_offset):
            raise ValueError("explanation time offset must be finite")

    def explain_rows(self, X: pd.DataFrame, top_k: int = 5) -> dict:
        X = X[self.model.features]
        contrib = self.model.models[self.target].predict(X, pred_contrib=True)
        return {"method": "lightgbm_pred_contrib (TreeSHAP)", "model": self.model.version,
                "target": self.target, "base_value": round(float(np.mean(contrib[:, -1])), 6),
                "top_features": top_features(contrib[:, :-1], X, top_k)}

    def explain_entity(self, entity_id: str, start: pd.Timestamp, horizon_h: int = 24, top_k: int = 5) -> dict:
        """Explain the source-clock features behind the requested replay forecast."""
        m = self.model
        f = build_features(m._hist, m._weather, [entity_id], pd.Timestamp(start) - self.time_offset, horizon_h, m.calendar)
        return self.explain_rows(f, top_k)


class ModelBExplainer:
    """Stub for Model B (cell-level demand, plan item M3, not yet implemented)."""

    def explain_rows(self, X: pd.DataFrame, top_k: int = 5) -> dict:
        raise NotImplementedError("Model B (M3) is not implemented yet; see module docstring for the stub path")


def get_explainer(model) -> Explainer:
    """Pick the explainer for a model object. Unknown models (including Model B) raise NotImplementedError."""
    if hasattr(model, "models") and "p50" in getattr(model, "models", {}):
        return LGBMExplainer(model)
    raise NotImplementedError(f"no explainer for {type(model).__name__}; Model B explainer is a pending stub")
