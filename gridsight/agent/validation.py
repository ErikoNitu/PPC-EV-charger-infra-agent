"""Validation layer: input sanitising, forecast checks, fallbacks, confidence routing, review queue.

Nothing here drops data silently: suspect rows are flagged in `data_quality_flag`.
Thresholds come from `configs/default.yaml` (`confidence:`), read-only.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from gridsight.contracts.schemas import ContractError, validate

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
EPS = 1e-6
SITE_HOURLY_COLS = ["site_id", "ts", "energy_kwh", "n_sessions", "data_quality_flag"]
FORECAST_COLS = ["entity_id", "ts", "p10", "p50", "p90", "model_version", "is_fallback"]


def load_confidence(path: str | Path = DEFAULT_CONFIG) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())["confidence"]
    return {k: float(cfg[k]) for k in ("max_interval_width_ratio", "min_history_hours", "max_gap_fraction")}


class InputError(ValueError):
    """Input is unusable even after sanitising."""


def sanitize_site_hourly(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Return (frame, issues). Bad rows are flagged, never dropped. Raises InputError if unusable."""
    if not isinstance(df, pd.DataFrame) or not {"site_id", "ts", "energy_kwh"} <= set(df.columns):
        raise InputError("site_hourly missing required columns")
    out = df.copy()
    if "n_sessions" not in out:
        out["n_sessions"] = 0
    if "data_quality_flag" not in out:
        out["data_quality_flag"] = "ok"
    out["site_id"] = out.site_id.astype(str)
    out["ts"] = pd.to_datetime(out.ts, utc=True, errors="coerce")
    out["energy_kwh"] = pd.to_numeric(out.energy_kwh, errors="coerce")
    out["n_sessions"] = pd.to_numeric(out.n_sessions, errors="coerce").fillna(0).astype(int)
    flag = out.data_quality_flag.fillna("ok").astype(str)
    # later assignments win, so the most severe reason is applied last
    flag = flag.mask(out.energy_kwh < 0, "negative_energy")
    # +/-inf is not a usable energy reading (GRI-47): flag it like NaN, so the baseline never sees it
    flag = flag.mask(np.isinf(out.energy_kwh), "infinite_energy")
    flag = flag.mask(out.duplicated(["site_id", "ts"], keep="first") & out.ts.notna(), "duplicate")
    flag = flag.mask(out.energy_kwh.isna(), "missing_energy")
    flag = flag.mask(out.ts.isna(), "bad_timestamp")
    out["data_quality_flag"] = flag
    # the contract forbids nulls and non-finite values: keep the row (flagged) with a placeholder,
    # excluded from modelling
    out["energy_kwh"] = out.energy_kwh.where(np.isfinite(out.energy_kwh), 0.0)
    out["ts"] = out.ts.fillna(pd.Timestamp("1970-01-01", tz="UTC"))
    issues = [dict(kind="input_quality", reason=str(r), rows=int(n))
              for r, n in flag[flag != "ok"].value_counts().items()]
    if (flag == "ok").sum() == 0:
        raise InputError("site_hourly has no usable rows")
    out = out[SITE_HOURLY_COLS]
    validate("site_hourly", out)
    return out, issues


def history_stats(sh: pd.DataFrame) -> pd.DataFrame:
    """Per-site usable history hours and gap fraction (over the site's observed span)."""
    rows = []
    good = sh[sh.data_quality_flag == "ok"]
    for site in sorted(sh.site_id.unique()):
        gg = good[good.site_id == site]
        n = gg.ts.nunique()
        if n:
            span = int((gg.ts.max() - gg.ts.min()) / pd.Timedelta("1h")) + 1
            gap = max(0.0, 1 - n / span)
        else:
            gap = 1.0
        rows.append(dict(site_id=site, history_hours=n, gap_fraction=gap))
    return pd.DataFrame(rows, columns=["site_id", "history_hours", "gap_fraction"])


def baseline_forecast(sh: pd.DataFrame, sites: list[str], ts: pd.DatetimeIndex,
                      version: str = "baseline-how-0") -> pd.DataFrame:
    """Hour-of-week mean over clean rows; site mean, then global mean, then 0 as deeper fallbacks."""
    good = sh[sh.data_quality_flag == "ok"].copy()
    good["how"] = good.ts.dt.day_of_week * 24 + good.ts.dt.hour
    how_mean = good.groupby(["site_id", "how"]).energy_kwh.mean()
    site_mean = good.groupby("site_id").energy_kwh.mean()
    glob = float(good.energy_kwh.mean()) if len(good) else 0.0
    rows = []
    for s in sites:
        for t in ts:
            p50 = how_mean.get((s, t.day_of_week * 24 + t.hour), site_mean.get(s, glob))
            p50 = max(float(p50), 0.0) if np.isfinite(p50) else 0.0
            rows.append(dict(entity_id=s, ts=t, p10=p50 * 0.6, p50=p50, p90=p50 * 1.5,
                             model_version=version, is_fallback=True))
    df = pd.DataFrame(rows, columns=FORECAST_COLS)
    return df.astype({"p10": float, "p50": float, "p90": float, "is_fallback": bool,
                      "entity_id": str, "model_version": str}).assign(ts=pd.to_datetime(df.ts, utc=True))


def repair_forecast(fc: pd.DataFrame, baseline: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Return exactly the expected site/hour grid, repairing missing or ambiguous rows.

    Baseline keys define the request. Unexpected or malformed model keys reject
    the model response; missing keys, duplicated keys and invalid quantiles use
    their corresponding baseline rows, retaining explicit fallback flags.
    """
    keys = ["entity_id", "ts"]
    validate("forecast", baseline)
    if baseline.duplicated(keys).any():
        raise ValueError("baseline forecast keys must be unique")
    if not isinstance(fc, pd.DataFrame) or not set(FORECAST_COLS) <= set(fc.columns):
        return baseline.copy(), [dict(kind="forecast_contract", reason="forecast missing columns")]
    expected = pd.MultiIndex.from_frame(baseline[keys])
    candidate = fc.copy().reset_index(drop=True)
    if not candidate.empty:
        valid_time_type = isinstance(candidate.ts.dtype, pd.DatetimeTZDtype) and str(candidate.ts.dt.tz) == "UTC"
        valid_entities = candidate.entity_id.map(lambda value: isinstance(value, str)).all()
        if not valid_time_type or candidate.ts.isna().any() or not valid_entities:
            return baseline.copy(), [dict(kind="forecast_contract", reason="forecast has malformed site/hour keys")]
        if not pd.MultiIndex.from_frame(candidate[keys]).isin(expected).all():
            return baseline.copy(), [dict(kind="forecast_contract", reason="forecast contains unexpected site/hour keys")]
    vals = candidate[["p10", "p50", "p90"]].apply(pd.to_numeric, errors="coerce")
    bad = (vals.isna().any(axis=1) | ~((vals.p10 <= vals.p50) & (vals.p50 <= vals.p90)) | (vals.p10 < 0)
           | ~np.isfinite(vals.to_numpy(dtype=float)).all(axis=1))
    bad |= candidate.duplicated(keys, keep=False)
    good = candidate.loc[~bad, FORECAST_COLS]
    good_keys = pd.MultiIndex.from_frame(good[keys])
    missing = ~expected.isin(good_keys)
    if not bad.any() and not missing.any():
        try:
            validate("forecast", fc)
        except ContractError as exc:
            return baseline.copy(), [dict(kind="forecast_contract", reason=str(exc))]
        return fc.copy(), []
    replacement = baseline.loc[missing, FORECAST_COLS].copy()
    replacement["is_fallback"] = True
    repaired = pd.concat([good, replacement], ignore_index=True)
    repaired = repaired.set_index(keys).reindex(expected).reset_index()
    try:
        validate("forecast", repaired)
    except ContractError as exc:
        return baseline.copy(), [dict(kind="forecast_contract", reason=str(exc))]
    issues = [dict(kind="forecast_rows_replaced", reason="missing, duplicated or invalid forecast rows",
                   rows=int(missing.sum()))]
    return repaired, issues


def entity_confidence(fc: pd.DataFrame, stats: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per-entity confidence in [0,1] and review reasons, driven by config thresholds."""
    st = stats.set_index("site_id")
    rows = []
    for ent, g in fc.groupby("entity_id"):
        # energy-weighted over the horizon: hours with p50 near 0 (nights) cannot blow the ratio up
        ratio = float((g.p90 - g.p10).sum() / max(float(g.p50.sum()), EPS))
        hist = float(st.history_hours.get(ent, 0))
        gap = float(st.gap_fraction.get(ent, 1.0))
        reasons = []
        if ratio > cfg["max_interval_width_ratio"]:
            reasons.append(f"interval_width_ratio {ratio:.2f} > {cfg['max_interval_width_ratio']}")
        if hist < cfg["min_history_hours"]:
            reasons.append(f"history_hours {hist:.0f} < {cfg['min_history_hours']:.0f}")
        if gap > cfg["max_gap_fraction"]:
            reasons.append(f"gap_fraction {gap:.2f} > {cfg['max_gap_fraction']}")
        if bool(g.is_fallback.any()):
            reasons.append("fallback forecast used")
        score = min(1 - min(1.0, ratio / (2 * cfg["max_interval_width_ratio"])),
                    min(1.0, hist / cfg["min_history_hours"]),
                    1 - min(1.0, gap / (2 * cfg["max_gap_fraction"])))
        score = float(np.clip(score, 0, 1))
        if reasons:
            score = min(score, 0.49)
        rows.append(dict(entity_id=ent, confidence=score, reasons=reasons,
                         status="human_review" if reasons else "auto"))
    return pd.DataFrame(rows, columns=["entity_id", "confidence", "reasons", "status"])


@dataclass
class ReviewQueue:
    """Human-review queue; each entry points at the decision it came from."""
    entries: list[dict] = field(default_factory=list)

    def add(self, decision_id: str, entity: str, reasons: list[str], confidence: float) -> None:
        self.entries.append(dict(decision_id=decision_id, entity_id=entity, reasons=reasons,
                                 confidence=confidence, resolution=None))

    def __len__(self) -> int:
        return len(self.entries)

    def write(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.entries, indent=2, default=str))
