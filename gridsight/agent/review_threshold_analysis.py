"""GRI-53: distribution of the interval-width ratio on real forecasts (VALIDATION split only).

A pipeline "decision" is one per site per run: `entity_confidence` takes the 24 h forecast issued at the run hour
(00:00 UTC) and aggregates it energy-weighted, ratio = sum(p90 - p10) / sum(p50). This script replays that for every
(site, day) of the val split with the saved Model A (trained on train only) and compares alternative definitions.
Analysis only: it changes neither the threshold nor the definition.

    python -m gridsight.agent.review_threshold_analysis --source data/processed/palo_alto --model outputs/model_a/model
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from gridsight.agent.validation import EPS
from gridsight.contracts.config import load_config
from gridsight.models.datasets import load_data
from gridsight.models.evaluation import metrics
from gridsight.models.lgbm import LGBMQuantile

THRESHOLDS = (1.5, 2, 3, 4, 5, 6, 7, 8, 10)
QUANTILES = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
ACTIVE_FRACTION = 0.1   # "active" hour: p50 >= this fraction of the window's mean p50
PIPE = "energy_weighted_24h (pipeline)"


def decision_ratios(g: pd.DataFrame) -> dict[str, float]:
    """Ratio per definition for one decision window (one site, 24 h forecast)."""
    width, p50 = g.p90 - g.p10, g.p50
    active = p50 >= ACTIVE_FRACTION * max(float(p50.mean()), EPS)
    return {
        "per_hour_mean": float((width / np.maximum(p50, EPS)).mean()),
        "per_hour_median (site_scoring)": float((width / np.maximum(p50, 1e-6)).median()),
        PIPE: float(width.sum() / max(float(p50.sum()), EPS)),
        "active_hours_only": float(width[active].sum() / max(float(p50[active].sum()), EPS)),
    }


def collect(model: LGBMQuantile, sh: pd.DataFrame, lo: str, hi: str) -> pd.DataFrame:
    days = pd.date_range(pd.Timestamp(lo, tz="UTC"), pd.Timestamp(hi, tz="UTC"), freq="D")
    sites = sorted(sh.site_id.unique())
    model.update_history(sh, model._weather)
    fcs = []
    for d in days:
        f = model.predict(sites, d, 24)
        f["day"] = d
        fcs.append(f)
    fc = pd.concat(fcs, ignore_index=True)
    rows = []
    for (s, d), g in fc.groupby(["entity_id", "day"]):
        if g.p50.sum() <= EPS:
            continue
        rows.append(dict(site_id=s, day=d, mean_p50=float(g.p50.mean()), **decision_ratios(g)))
    out = pd.DataFrame(rows)
    out.attrs["metrics"] = metrics(fc, sh)  # val-split calibration of the same forecasts
    # 7-day energy-weighted ratio: a longer decision window
    fc["week"] = fc.day.dt.tz_localize(None).dt.to_period("W").astype(str)
    agg = fc.assign(w=fc.p90 - fc.p10).groupby(["entity_id", "week"])[["w", "p50"]].sum()
    out.attrs["weekly"] = (agg.w / agg.p50)[agg.p50 > EPS]
    return out


def report(res: pd.DataFrame) -> str:
    cols = [c for c in res.columns if c not in ("site_id", "day", "mean_p50")]
    series = {c: res[c] for c in cols} | {"energy_weighted_7d": res.attrs["weekly"]}
    lines = [f"Decisions (site x day, val split): {len(res)}, sites: {res.site_id.nunique()}", "",
             "### Ratio quantiles", "", "| definition | " + " | ".join(f"q{int(q * 100)}" for q in QUANTILES) + " |",
             "|" + "---|" * (len(QUANTILES) + 1)]
    for c, s in series.items():
        lines.append(f"| {c} (n={len(s)}) | " + " | ".join(f"{s.quantile(q):.2f}" for q in QUANTILES) + " |")
    lines += ["", "### Share of decisions sent to review (ratio > threshold)", "",
              "| definition | " + " | ".join(f"> {t}" for t in THRESHOLDS) + " |", "|" + "---|" * (len(THRESHOLDS) + 1)]
    for c, s in series.items():
        lines.append(f"| {c} | " + " | ".join(f"{(s > t).mean():.1%}" for t in THRESHOLDS) + " |")
    lines += ["", "### Pipeline definition per site", "",
              "| site | n | mean p50 kWh/h | median | q90 | review@1.5 | @4 | @6 |", "|---|---|---|---|---|---|---|---|"]
    for s, g in res.groupby("site_id"):
        r = g[PIPE]
        lines.append(f"| {s} | {len(g)} | {g.mean_p50.mean():.2f} | {r.median():.2f} | {r.quantile(.9):.2f} | "
                     f"{(r > 1.5).mean():.0%} | {(r > 4).mean():.0%} | {(r > 6).mean():.0%} |")
    m = res.attrs["metrics"]
    lines += ["", f"Val calibration of the same forecasts: coverage P10-P90 = {m['coverage_p10_p90']:.1%} (nominal 80%), "
                  f"WAPE = {m['wape']:.3f}, n = {m['n']}"]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/processed/palo_alto")
    ap.add_argument("--model", default="outputs/model_a/model")
    a = ap.parse_args()
    cfg = load_config()
    lo, hi = cfg["splits"]["val"]  # validation only: the test split is never used here
    d = load_data(a.source, cfg["splits"], cfg["seeds"]["global"])
    sh = d["site_hourly"]
    sh = sh[sh.ts < pd.Timestamp(hi, tz="UTC") + pd.Timedelta(days=1)]  # nothing past the val end is used
    m = LGBMQuantile.load(a.model)
    m._weather = d["weather"]
    print(f"current threshold: {cfg['confidence']['max_interval_width_ratio']}, val window {lo}..{hi}\n")
    print(report(collect(m, sh, lo, hi)))


if __name__ == "__main__":
    main()
