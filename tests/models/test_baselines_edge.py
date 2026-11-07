"""Edge-case tests for the Model A baselines (GRI-29). Inline synthetic histories; no network; no test split."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gridsight.contracts.schemas import validate
from gridsight.models.baselines import HourOfWeekMean, SeasonalNaive

T0 = pd.Timestamp("2025-05-05 00:00", tz="UTC")  # Monday
BASELINES = (SeasonalNaive, HourOfWeekMean)


def _site(sid, start, periods, value_fn):
    ts = pd.date_range(start, periods=periods, freq="h", tz="UTC")
    return pd.DataFrame({"site_id": sid, "ts": ts, "energy_kwh": [value_fn(t) for t in ts],
                         "n_sessions": 1, "data_quality_flag": "ok"})


def _weekly_ramp():
    """Four weeks; energy equals the week index (0,1,2,3) for every hour of the week."""
    return _site("s0", T0, 28 * 24, lambda t: float((t - T0) // pd.Timedelta(days=7)))


START = T0 + pd.Timedelta(days=28)  # first hour after the four weeks above


# --- contract and fallback flags ---------------------------------------------------------

@pytest.mark.parametrize("cls", BASELINES)
def test_unseen_site_gets_a_zero_fallback_forecast(cls):
    m = cls()
    m.fit(_weekly_ramp())
    f = m.predict(["ghost"], START, 24)
    validate("forecast", f)
    assert (f.entity_id == "ghost").all()
    assert (f[["p10", "p50", "p90"]] == 0.0).all().all()
    assert f.is_fallback.all()


@pytest.mark.parametrize("cls", BASELINES)
def test_predict_before_fit_raises(cls):
    with pytest.raises(RuntimeError, match="fit"):
        cls().predict(["s0"], START, 24)


@pytest.mark.parametrize("cls", BASELINES)
def test_model_version_is_stamped_on_every_row(cls):
    m = cls()
    m.fit(_weekly_ramp())
    f = m.predict(["s0"], START, 24)
    assert (f.model_version == m.version).all()


@pytest.mark.parametrize("cls", BASELINES)
def test_explain_mirrors_the_forecast_rows(cls):
    m = cls()
    m.fit(_weekly_ramp())
    f = m.predict(["s0"], START, 24)
    e = m.explain(f)
    assert len(e) == len(f)
    assert list(e.columns) == ["entity_id", "ts", "driver", "detail"]
    assert (e.driver == m.version).all() and (e.detail == m.description).all()
    assert (e.ts.to_numpy() == f.ts.to_numpy()).all()


# --- values on a controlled history --------------------------------------------------------

def test_hour_of_week_mean_gives_mean_and_empirical_quantiles():
    m = HourOfWeekMean()
    m.fit(_weekly_ramp())
    f = m.predict(["s0"], START, 24)
    # every hour-of-week bucket holds [0, 1, 2, 3]: mean 1.5, numpy linear quantiles 0.3 and 2.7
    assert f.p50.to_numpy() == pytest.approx(np.full(24, 1.5))
    assert f.p10.to_numpy() == pytest.approx(np.full(24, 0.3))
    assert f.p90.to_numpy() == pytest.approx(np.full(24, 2.7))


def test_seasonal_naive_on_a_constant_history_has_zero_width_band():
    h = _site("s0", T0, 14 * 24, lambda t: 4.2)
    m = SeasonalNaive()
    m.fit(h)
    f = m.predict(["s0"], START, 24)
    assert f.p50.to_numpy() == pytest.approx(np.full(24, 4.2))
    assert (f.p10 == f.p50).all() and (f.p90 == f.p50).all()


def test_seasonal_naive_with_less_than_a_week_of_history_uses_the_mean():
    h = _site("s0", T0, 3 * 24, lambda t: float(t.hour))  # three days only
    m = SeasonalNaive()
    m.fit(h)
    f = m.predict(["s0"], T0 + pd.Timedelta(days=3), 24)
    assert f.p50.to_numpy() == pytest.approx(np.full(24, h.energy_kwh.mean()))


def test_hour_of_week_mean_on_constant_history_has_zero_width_band():
    m = HourOfWeekMean()
    m.fit(_site("s0", T0, 14 * 24, lambda t: 2.0))
    f = m.predict(["s0"], START, 24)
    assert (f.p10 == 2.0).all() and (f.p50 == 2.0).all() and (f.p90 == 2.0).all()


def test_negative_history_is_clipped_to_zero_in_the_forecast():
    # Negative energy is not valid input, but the forecast must still satisfy the contract.
    m = SeasonalNaive()
    m.fit(_site("s0", T0, 14 * 24, lambda t: -1.0 if t.hour % 2 else 5.0))
    f = m.predict(["s0"], START, 24)
    validate("forecast", f)
    assert (f[["p10", "p50", "p90"]] >= 0).all().all()


def test_duplicate_history_rows_keep_the_first_value():
    h = _weekly_ramp()
    dup = pd.concat([h, h.iloc[[0]].assign(energy_kwh=999.0)], ignore_index=True)
    m = HourOfWeekMean()
    m.fit(dup)
    f = m.predict(["s0"], START, 24)
    assert f.p90.max() < 999.0


@pytest.mark.parametrize("cls", BASELINES)
def test_quantiles_stay_ordered_on_noisy_history(cls):
    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 3.0, size=28 * 24)
    h = _weekly_ramp()
    h["energy_kwh"] = np.clip(h.energy_kwh.to_numpy() + noise, 0.0, None)
    m = cls()
    m.fit(h)
    f = m.predict(["s0"], START, 24 * 3)
    validate("forecast", f)
    assert ((f.p10 <= f.p50) & (f.p50 <= f.p90)).all()


# --- regression for GRI-46 ------------------------------------------------------

def test_seasonal_naive_p50_is_the_seasonal_value_on_a_steadily_rising_history():
    # Week-over-week error is +1 everywhere, so the p10 and p90 offsets are both +1 and sort_values moves the
    # median. The point forecast of a seasonal naive model should stay the value one week earlier (3.0).
    m = SeasonalNaive()
    m.fit(_weekly_ramp())
    f = m.predict(["s0"], START, 24)
    assert f.p50.to_numpy() == pytest.approx(np.full(24, 3.0))


def test_seasonal_naive_p50_is_the_seasonal_value_on_a_steadily_falling_history():
    """GRI-46: both error offsets negative must not pull p50 down; band stays ordered around p50."""
    h = _weekly_ramp()
    h["energy_kwh"] = 10.0 - h["energy_kwh"]  # weeks 10, 9, 8, 7 -> week-over-week error -1
    m = SeasonalNaive()
    m.fit(h)
    f = m.predict(["s0"], START, 24)
    assert f.p50.to_numpy() == pytest.approx(np.full(24, 7.0))
    assert ((f.p10 <= f.p50) & (f.p50 <= f.p90)).all()


def test_hour_of_week_mean_median_is_the_bucket_mean_on_a_ramp():
    """GRI-46 check: HourOfWeekMean clips its band around the mean (min/max), so p50 is never moved."""
    m = HourOfWeekMean()
    m.fit(_weekly_ramp())
    f = m.predict(["s0"], START, 24)
    assert f.p50.to_numpy() == pytest.approx(np.full(24, 1.5))
    assert ((f.p10 <= f.p50) & (f.p50 <= f.p90)).all()
