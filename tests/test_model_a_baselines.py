import numpy as np
import pandas as pd

from gridsight.contracts.schemas import validate
from gridsight.features.model_a import build_features, build_training_frame
from gridsight.models.baselines import HourOfWeekMean, SeasonalNaive
from gridsight.synthetic.generate import generate

D = generate()
SH, WX = D["site_hourly"], D["weather"]
START = pd.Timestamp("2025-06-01", tz="UTC")
SITES = ["site0", "site1"]


def test_baselines_conform_to_forecast_contract():
    for m in (SeasonalNaive(), HourOfWeekMean()):
        m.fit(SH, WX)
        f = m.predict(SITES, START, 24)
        validate("forecast", f)
        assert len(f) == 48 and f.is_fallback.all() and (f.p10 >= 0).all()
        assert not m.explain(f).empty


def test_seasonal_naive_equals_last_week():
    m = SeasonalNaive()
    m.fit(SH, WX)
    f = m.predict(["site0"], START, 24)
    s = SH[SH.site_id == "site0"].set_index("ts").energy_kwh
    np.testing.assert_allclose(f.p50.to_numpy(), s.reindex(f.ts - pd.Timedelta(days=7)).to_numpy())


def test_no_leakage_future_changes_do_not_alter_forecast():
    mutated = SH.copy()
    mutated.loc[mutated.ts >= START, "energy_kwh"] += 1000.0
    for cls in (SeasonalNaive, HourOfWeekMean):
        a, b = cls(), cls()
        a.fit(SH, WX)
        b.fit(mutated, WX)
        pd.testing.assert_frame_equal(a.predict(SITES, START), b.predict(SITES, START))
    pd.testing.assert_frame_equal(build_features(SH, WX, SITES, START), build_features(mutated, WX, SITES, START))


def test_features_mask_lags_past_forecast_start():
    f = build_features(SH, WX, ["site0"], START, 48)
    assert f.lag_24h.iloc[:24].notna().all()
    assert f.lag_24h.iloc[24:].isna().all()  # source hour >= start: unavailable
    assert f.lag_168h.notna().all()


def test_training_frame_has_target():
    t = build_training_frame(SH, WX, [START, START + pd.Timedelta(days=1)])
    assert len(t) == 3 * 24 * 2 and t.y.notna().all()
