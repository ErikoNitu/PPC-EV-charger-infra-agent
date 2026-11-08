"""GRI-30 (M4): validation-split error analysis of Model A by slice, one targeted fix, report.

    python -m gridsight.models.error_analysis --source synthetic_stress --out outputs/error_analysis

Reads ONLY train+val rows (never the test split; `analyse` refuses anything but val). Slices are derived
from the data itself so the same code runs on real data later:
  holiday      target day is a fixed-date public holiday
  low_traffic  site whose train-period mean hourly kWh is < 10% of the median site's
  ramp_up      site first observed > 30 days after the history starts, first 90 days of its life
  gap_adjacent target hour whose lag_24h or lag_168h source hour is missing (data gap) after site start
Fix: holiday-calendar features (is_holiday / pre / post), re-tuned on val with the same grid as the baseline.
Test numbers are produced separately by `gridsight.models.evaluation` and appended with --test-dir.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gridsight.contracts.config import load_config
from gridsight.features.calendar import is_holiday
from gridsight.features.model_a import CALENDAR_OF
from gridsight.models.baselines import HourOfWeekMean, SeasonalNaive
from gridsight.models.datasets import load_data
from gridsight.models.evaluation import metrics, to_markdown
from gridsight.models.lgbm import LGBMQuantile
from gridsight.models.train import GRID, tune

SLICES = ["overall", "holiday", "low_traffic", "ramp_up", "gap_adjacent"]
COLS = ["n", "pinball_p10", "pinball_p50", "pinball_p90", "mae", "wape", "coverage_p10_p90"]


def _ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def rolling_forecast(model, sh: pd.DataFrame, splits: dict, split: str = "val") -> pd.DataFrame:
    if split == "test":
        raise ValueError("error analysis never reads the test split; use gridsight.models.evaluation")
    lo, hi = splits[split]
    sites = sorted(sh.site_id.unique())
    days = pd.date_range(_ts(lo), _ts(hi), freq="D")
    return pd.concat([model.predict(sites, d, 24) for d in days], ignore_index=True)


def slice_masks(fc: pd.DataFrame, sh: pd.DataFrame, train_end: pd.Timestamp,
                country: bool | str = True) -> dict[str, np.ndarray]:
    """Boolean mask per slice over the rows of `fc` (entity_id, ts)."""
    first = sh.groupby("site_id").ts.min()
    tr = sh[sh.ts < train_end]
    site_mean = tr.groupby("site_id").energy_kwh.mean().reindex(first.index).fillna(0.0)
    low_sites = set(site_mean.index[site_mean < 0.10 * site_mean.median()])
    t0 = sh.ts.min()
    ramp_sites = set(first.index[first > t0 + pd.Timedelta(days=30)])
    seen = pd.MultiIndex.from_frame(sh[["site_id", "ts"]].drop_duplicates())
    ent, ts = fc.entity_id, fc.ts
    fidx = fc.entity_id.map(first)
    gap = np.zeros(len(fc), dtype=bool)
    for lag in (24, 168):
        src = ts - pd.Timedelta(hours=lag)
        missing = ~pd.MultiIndex.from_arrays([ent, src]).isin(seen)
        gap |= missing & (src >= fidx).to_numpy()
    ramp = ent.isin(ramp_sites) & (ts < fidx + pd.Timedelta(days=90))
    return {"overall": np.ones(len(fc), dtype=bool), "holiday": is_holiday(pd.DatetimeIndex(ts), country),
            "low_traffic": ent.isin(low_sites).to_numpy(), "ramp_up": ramp.to_numpy(), "gap_adjacent": gap}


def slice_table(fc: pd.DataFrame, truth: pd.DataFrame, masks: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for name in SLICES:
        sub = fc[masks[name]]
        m = metrics(sub, truth) if len(sub) else {}
        rows.append({"slice": name, **m})
    return pd.DataFrame(rows).set_index("slice").reindex(columns=COLS)


def _fit(params, features, sh, wx, train_end, seed):
    m = LGBMQuantile(params, seed=seed, features=features)
    m.fit(sh, wx, train_end=train_end)
    m.update_history(sh, wx)
    return m


def analyse(source: str, out_dir: str | Path, calendar: str = "calendar") -> dict:
    """`calendar` is the feature set of the fix: "calendar" (legacy fixed dates, synthetic) or a country one."""
    cfg = load_config()
    splits, seed = cfg["splits"], cfg["seeds"]["global"]
    val_stop = _ts(splits["val"][1]) + pd.Timedelta(days=1)
    d = load_data(source, splits, seed, cutoff=val_stop)
    sh, wx = d["site_hourly"], d["weather"]
    train_end = _ts(splits["val"][0])
    out = Path(out_dir)
    tables, chosen = {}, {}
    country = CALENDAR_OF[calendar]
    for key, feats in (("before", "base"), ("after", calendar)):
        params, tuning = tune(sh, wx, splits, seed, GRID, features=feats)  # val only
        model = _fit(params, feats, sh, wx, train_end, seed)
        fc = rolling_forecast(model, sh, splits, "val")
        masks = slice_masks(fc, sh, train_end, country)
        tables[key] = slice_table(fc, sh, masks)
        chosen[key] = dict(params=params, features=feats, tuning=tuning)
        (out / key).mkdir(parents=True, exist_ok=True)
        (out / key / "best_params.json").write_text(
            json.dumps({"params": params, "features": feats, "source": source, "seed": seed}, indent=2))
    base_models = {"seasonal_naive": SeasonalNaive(), "hour_of_week_mean": HourOfWeekMean()}
    tables_base = {}
    for name, b in base_models.items():
        b.fit(sh, wx)
        fc = rolling_forecast(b, sh, splits, "val")
        tables_base[name] = slice_table(fc, sh, slice_masks(fc, sh, train_end, country))
    return dict(tables=tables, baselines=tables_base, chosen=chosen, splits=splits, source=source, sh=sh,
                calendar=calendar)


def _md(df: pd.DataFrame) -> str:
    return to_markdown(df)


def build_report(r: dict) -> str:
    synth = r["source"].startswith("synthetic")
    sh = r["sh"]
    cal = r.get("calendar", "calendar")
    cal_text = {"calendar": "fixed-date Romanian holidays (legacy synthetic calendar)",
                "calendar_us": "US + California public holidays (`holidays` package, local Pacific date)",
                "calendar_ro": "Romanian public holidays (`holidays` package, local Bucharest date)"}[cal]
    opening = (pd.Timestamp(r["splits"]["val"][0]) - pd.Timedelta(days=30)).date()
    L = ["# GRI-30 / M4: error analysis and one fix attempt (generated)", "",
         f"Generated by `python -m gridsight.models.error_analysis --source {r['source']}`. All numbers below come from code.", ""]
    if synth:
        L += ["> **SYNTHETIC DATA.** Source `" + r["source"] + "`. No real ACN data was used. The base synthetic generator has "
              "no holidays, ramp-ups, low-traffic sites or data gaps, so the `synthetic_stress` frame INJECTS them "
              "(holiday demand x0.3 on fixed-date holidays, a ~4%-volume sparse site, a site ramping 5% to 100% over 90 days "
              f"from {opening}, 6 random 6-36 h row gaps per site). Slice findings and the fix gain are therefore properties of "
              "this artificial frame, not evidence about real charging demand.", ""]
    L += ["## Setup", f"- Splits (config): {r['splits']}. Analysis uses the **validation** split only; models fit on train rows only.",
          f"- Sites: {sorted(sh.site_id.unique())}",
          f"- Rolling forecasts issued 00:00 UTC, horizon 24 h. Slices: holiday ({cal_text}), low_traffic "
          "(site train-mean < 10% of median site), ramp_up (site first seen >30 d after history start, first 90 d), "
          "gap_adjacent (lag_24h or lag_168h source hour missing). Slices overlap.",
          f"- Fix: holiday-calendar features (`is_holiday`, `is_pre_holiday`, `is_post_holiday`; {cal_text}). Both variants re-tuned on val with the same grid.",
          f"- Chosen params before: `{r['chosen']['before']['params']}`; after: `{r['chosen']['after']['params']}`.", ""]
    L += ["## Validation: per-slice metrics", ""]
    for name in SLICES:
        L += [f"### {name}", ""]
        rows = {"lgbm_before": r["tables"]["before"].loc[name], "lgbm_after_fix": r["tables"]["after"].loc[name]}
        for b, t in r["baselines"].items():
            rows[b] = t.loc[name]
        L += [_md(pd.DataFrame(rows).T[COLS]), ""]
    b, a = r["tables"]["before"], r["tables"]["after"]
    L += ["## Before/after delta (after minus before; negative pinball/MAE/WAPE = better)", "",
          _md((a[COLS[1:]] - b[COLS[1:]]).assign(n=a["n"])[COLS]), ""]
    mean_pin = lambda t: t[["pinball_p10", "pinball_p50", "pinball_p90"]].mean(axis=1)  # noqa: E731
    mb, ma = mean_pin(b), mean_pin(a)
    L += ["## Mean pinball (p10,p50,p90) by slice", "",
          _md(pd.DataFrame({"before": mb, "after": ma, "rel_change_pct": 100 * (ma - mb) / mb})), ""]
    worst = (mb / mb["overall"]).drop("overall").sort_values(ascending=False)
    L += ["## Reading", f"- Slice with the highest baseline mean pinball relative to overall: `{worst.index[0]}` ({worst.iloc[0]:.2f}x).",
          f"- Slices improved by the fix (mean pinball down): {[s for s in SLICES if ma[s] < mb[s]]}.",
          f"- Slices not improved or worse: {[s for s in SLICES if ma[s] >= mb[s]]}.", "",
          "Pinball and MAE are in kWh per site-hour, so slices with very different volumes (low_traffic) are not comparable in absolute "
          "terms; compare WAPE and the before/after change. Holiday slice sample is small (few holiday days in val); treat its deltas as indicative.", ""]
    L += ["## Limitations"]
    if synth:
        L += ["- Synthetic and injected effects: the fix is designed against the same calendar used to inject the effect, so its gain is an upper bound.",
              "- Legacy fixed-date calendar: Easter and other movable holidays are not modelled."]
    else:
        L += [f"- Real data ({r['source']}): holiday calendar is {cal_text}. A validation quarter holds only a few holidays, "
              "so the holiday slice is small; treat its numbers as indicative."]
    L += [
          "- No targeted fix for low-traffic, ramp-up or gap slices was attempted (one fix only); see per-slice results for where error remains.", ""]
    return "\n".join(L)


TEST_MARK = "## Test split"


def append_test_section(report: Path, test_dir: Path) -> None:
    """Append test numbers (written by gridsight.models.evaluation, once per variant) to the report."""
    tb = pd.read_csv(test_dir / "before" / "test_metrics.csv", index_col="model")
    ta = pd.read_csv(test_dir / "after" / "test_metrics.csv", index_col="model")
    head = report.read_text().split(TEST_MARK)[0].rstrip()
    sec = [TEST_MARK + " (final: one run per variant via `gridsight.models.evaluation`; params fixed from validation)", "",
           "Before (base features):", "", _md(tb), "", "After (calendar features):", "", _md(ta), ""]
    report.write_text(head + "\n\n" + "\n".join(sec))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="synthetic_stress")
    ap.add_argument("--out", default="outputs/error_analysis")
    ap.add_argument("--report", default="reports/error_analysis_GRI-30.md")
    ap.add_argument("--calendar", default="calendar", choices=["calendar", "calendar_us", "calendar_ro"],
                    help="feature set of the fix: legacy fixed dates (synthetic) or a country calendar")
    ap.add_argument("--test-dir", default=None, help="dir with before/ and after/ test_metrics.csv from evaluation")
    a = ap.parse_args()
    if a.test_dir:  # append-only mode: no analysis, no tuning
        append_test_section(Path(a.report), Path(a.test_dir))
        return
    r = analyse(a.source, a.out, a.calendar)
    text = build_report(r)
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
