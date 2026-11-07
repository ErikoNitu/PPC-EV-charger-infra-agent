import numpy as np
import pandas as pd
import pytest

from gridsight.features.calendar import calendar_features, is_holiday
from gridsight.features.model_a import EXTENDED_FEATURE_COLUMNS, build_features
from gridsight.models.datasets import synthetic_stress_history
from gridsight.models.error_analysis import SLICES, build_report, rolling_forecast, slice_masks, slice_table
from gridsight.models.lgbm import LGBMQuantile

SPLITS = {"train": ["2019-10-01", "2020-01-20"], "val": ["2020-01-21", "2020-01-27"],
          "test": ["2020-01-28", "2020-02-03"]}


@pytest.fixture(scope="module")
def data():
    return synthetic_stress_history("2019-10-01", "2020-02-03", seed=3)


def test_calendar_features():
    ts = pd.DatetimeIndex(pd.to_datetime(["2020-01-01", "2019-12-31", "2020-01-03", "2020-03-05"], utc=True))
    f = calendar_features(ts)
    assert is_holiday(ts).tolist() == [True, False, False, False]
    assert f["is_pre_holiday"].tolist() == [1, 1, 0, 0] and f["is_post_holiday"].tolist() == [0, 0, 1, 0]


def test_stress_frame_has_injected_effects(data):
    sh = data["site_hourly"]
    assert {"synth_low_traffic", "synth_ramp_up"} <= set(sh.site_id)
    full = len(pd.date_range("2019-10-01", "2020-02-03 23:00", freq="h"))
    assert len(sh[sh.site_id == "synth_site0"]) < full  # gaps removed


def test_calendar_features_do_not_leak(data):
    f = build_features(data["site_hourly"], data["weather"], ["synth_site0"], pd.Timestamp("2020-01-01", tz="UTC"), 24, True)
    assert set(EXTENDED_FEATURE_COLUMNS) <= set(f.columns) and (f.is_holiday == 1).all()


def test_slices_and_no_test_read(data):
    sh = data["site_hourly"]
    m = LGBMQuantile(dict(n_estimators=20, num_leaves=7), features="calendar")
    m.fit(sh, data["weather"], train_end=pd.Timestamp(SPLITS["val"][0], tz="UTC"))
    m.update_history(sh, data["weather"])
    fc = rolling_forecast(m, sh, SPLITS, "val")
    assert fc.ts.max() < pd.Timestamp("2020-01-28", tz="UTC")
    masks = slice_masks(fc, sh, pd.Timestamp(SPLITS["val"][0], tz="UTC"))
    assert set(fc[masks["low_traffic"]].entity_id) == {"synth_low_traffic"}
    assert set(fc[masks["ramp_up"]].entity_id) <= {"synth_ramp_up"}
    t = slice_table(fc, sh, masks)
    assert list(t.index) == SLICES and 0 < t.loc["overall", "n"] <= len(fc)
    with pytest.raises(ValueError):
        rolling_forecast(m, sh, SPLITS, "test")


def test_report_mentions_synthetic():
    t = pd.DataFrame({c: [1.0] * len(SLICES) for c in ["n", "pinball_p10", "pinball_p50", "pinball_p90", "mae", "wape",
                                                       "coverage_p10_p90"]}, index=pd.Index(SLICES, name="slice"))
    r = dict(source="synthetic_stress", splits=SPLITS, sh=pd.DataFrame({"site_id": ["a"]}),
             chosen={"before": {"params": {}}, "after": {"params": {}}}, tables={"before": t, "after": t},
             baselines={"seasonal_naive": t})
    assert "SYNTHETIC DATA" in build_report(r)
    assert np.isfinite(t.values).all()
