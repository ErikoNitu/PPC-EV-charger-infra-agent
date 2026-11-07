from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gridsight.contracts.schemas import validate
from gridsight.models.baselines import HourOfWeekMean
from gridsight.models.datasets import synthetic_history
from gridsight.models.evaluation import evaluate, metrics, pinball
from gridsight.models.lgbm import LGBMQuantile, as_run_model

SPLITS = {"train": ["2019-01-01", "2019-02-28"], "val": ["2019-03-01", "2019-03-07"],
          "test": ["2019-03-08", "2019-03-14"]}
SMALL = dict(n_estimators=30, num_leaves=7)


@pytest.fixture(scope="module")
def data():
    return synthetic_history("2019-01-01", "2019-03-14", seed=1, n_sites=2)


def _fit(data, seed=42):
    m = LGBMQuantile(SMALL, seed=seed)
    m.fit(data["site_hourly"], data["weather"], train_end=pd.Timestamp("2019-03-01", tz="UTC"))
    m.update_history(data["site_hourly"], data["weather"])
    return m


def test_forecast_contract_and_ordering(data):
    m = _fit(data)
    fc = m.predict(["synth_site0", "synth_site1"], pd.Timestamp("2019-03-02", tz="UTC"))
    validate("forecast", fc)
    assert len(fc) == 48 and (fc.p10 <= fc.p50).all() and (fc.p50 <= fc.p90).all()
    assert not fc.is_fallback.any() and (fc.p10 >= 0).all()


def test_reproducible(data):
    a = _fit(data).predict(["synth_site0"], pd.Timestamp("2019-03-02", tz="UTC"))
    b = _fit(data).predict(["synth_site0"], pd.Timestamp("2019-03-02", tz="UTC"))
    pd.testing.assert_frame_equal(a, b)


def test_no_future_leakage(data):
    sh = data["site_hourly"]
    m = _fit(data)
    start = pd.Timestamp("2019-03-03", tz="UTC")
    a = m.predict(["synth_site0"], start)
    changed = sh.copy()
    changed.loc[changed.ts >= start, "energy_kwh"] *= 100
    m.update_history(changed, data["weather"])
    pd.testing.assert_frame_equal(a, m.predict(["synth_site0"], start))


def test_fit_excludes_rows_after_train_end(data):
    sh = data["site_hourly"]
    frame = LGBMQuantile.training_frame(sh, data["weather"], pd.Timestamp("2019-03-01", tz="UTC"))
    assert frame.ts.max() < pd.Timestamp("2019-03-01", tz="UTC")


def test_metrics_known_values():
    assert pinball(np.array([10.0]), np.array([6.0]), 0.9) == pytest.approx(3.6)
    fc = pd.DataFrame(dict(entity_id="a", ts=pd.date_range("2020-01-01", periods=2, freq="h", tz="UTC"),
                           p10=[1.0, 1.0], p50=[5.0, 5.0], p90=[9.0, 9.0], model_version="x", is_fallback=False))
    truth = pd.DataFrame(dict(site_id="a", ts=fc.ts, energy_kwh=[5.0, 20.0], n_sessions=1, data_quality_flag="ok"))
    m = metrics(fc, truth)
    assert m["mae"] == 7.5 and m["coverage_p10_p90"] == 0.5 and m["wape"] == pytest.approx(15 / 25)


def test_evaluate_runs_baseline_and_lgbm(data):
    sh = data["site_hourly"]
    base = HourOfWeekMean()
    base.fit(sh)
    res = evaluate({"how": base, "lgbm": _fit(data)}, sh, SPLITS, "val")
    assert set(res.index) == {"how", "lgbm"} and (res.n > 0).all()


def test_plugs_into_pipeline_run(data, tmp_path):
    from gridsight.run import run
    from gridsight.synthetic.generate import generate

    d = generate()
    d["site_hourly"] = data["site_hourly"]
    m = _fit(data)
    res = run("bucharest", "2019-03-05", out_dir=tmp_path, data=d, model=as_run_model(m))
    assert res is not None


def test_only_evaluation_reads_test_split():
    root = Path(__file__).resolve().parents[2] / "gridsight"
    for p in root.rglob("*.py"):
        if p.name == "evaluation.py" and p.parent.name == "models":
            continue
        txt = p.read_text()
        assert 'splits["test"]' not in txt and "splits['test']" not in txt, p


def test_save_load_roundtrip_predicts_identically(tmp_path):
    """GRI-49: the pipeline loads the model `make train` saved; predictions must not change."""
    from gridsight.models.datasets import synthetic_history
    from gridsight.models.lgbm import LGBMQuantile

    d = synthetic_history("2099-01-01", "2099-02-28", n_sites=2)
    m = LGBMQuantile(dict(n_estimators=20, num_leaves=7), seed=1)
    m.fit(d["site_hourly"], d["weather"], train_end=pd.Timestamp("2099-02-20", tz="UTC"))
    m.update_history(d["site_hourly"], d["weather"])
    m.save(tmp_path / "model")
    m2 = LGBMQuantile.load(tmp_path / "model")
    m2.update_history(d["site_hourly"], d["weather"])
    start = pd.Timestamp("2099-02-21", tz="UTC")
    a = m.predict(["synth_site0", "synth_site1"], start)
    b = m2.predict(["synth_site0", "synth_site1"], start)
    pd.testing.assert_frame_equal(a, b)
