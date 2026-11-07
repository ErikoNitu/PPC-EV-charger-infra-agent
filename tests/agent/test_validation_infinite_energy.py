"""GRI-47: +/-inf energy is flagged like NaN, stays out of the baseline, and is reported as input_quality."""
import numpy as np
import pandas as pd
import pytest

from gridsight.agent.validation import baseline_forecast, sanitize_site_hourly


def _hourly(weeks: int = 3, value: float = 10.0) -> pd.DataFrame:
    ts = pd.date_range("2025-06-02", periods=24 * 7 * weeks, freq="h", tz="UTC")
    return pd.DataFrame({"site_id": "site0", "ts": ts, "energy_kwh": value, "n_sessions": 1,
                         "data_quality_flag": "ok"})


@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_infinite_energy_is_flagged_and_reported(bad):
    df = _hourly()
    df.loc[df.index[10:13], "energy_kwh"] = bad
    out, issues = sanitize_site_hourly(df)
    assert (out.data_quality_flag.iloc[10:13] == "infinite_energy").all()
    assert (out.data_quality_flag.drop(out.index[10:13]) == "ok").all()
    assert {"kind": "input_quality", "reason": "infinite_energy", "rows": 3} in issues


def test_infinite_energy_placeholder_is_finite():
    df = _hourly()
    df.loc[df.index[0], "energy_kwh"] = np.inf
    out, _ = sanitize_site_hourly(df)
    assert np.isfinite(out.energy_kwh).all()
    assert out.energy_kwh.iloc[0] == 0.0


def test_infinite_energy_is_excluded_from_baseline():
    df = _hourly(weeks=3, value=10.0)
    # hour-of-week slot of row 5 gets an infinite value in week 1 only
    df.loc[df.index[5], "energy_kwh"] = np.inf
    out, _ = sanitize_site_hourly(df)
    ts = pd.DatetimeIndex([df.ts.iloc[5]])
    p50 = baseline_forecast(out, ["site0"], ts).p50.iloc[0]
    assert p50 == pytest.approx(10.0)  # from the clean weeks 2 and 3, not a zero from inf
