import json

import numpy as np
import pandas as pd
import pytest

from gridsight.agent.validation import load_confidence, sanitize_site_hourly
from gridsight.run import run
from gridsight.synthetic.generate import generate


def _read(tmp, name):
    return json.loads((tmp / name).read_text())


def _data():
    return generate(seed=1)


def _model(p10, p50, p90, fallback=False):
    def m(sh, sites, ts):
        return pd.DataFrame([dict(entity_id=s, ts=t, p10=p10, p50=p50, p90=p90, model_version="m1",
                                  is_fallback=fallback) for s in sites for t in ts])
    return m


def test_thresholds_read_from_config():
    cfg = load_confidence()
    assert cfg["max_interval_width_ratio"] == 8.0 and cfg["min_history_hours"] == 168


def test_corrupted_rows_flagged_not_dropped():
    sh = _data()["site_hourly"].copy()
    sh["energy_kwh"] = sh.energy_kwh.astype(float)
    n = len(sh)
    sh.loc[sh.index[:3], "energy_kwh"] = np.nan
    sh.loc[sh.index[3:6], "energy_kwh"] = -5.0
    sh = pd.concat([sh, sh.iloc[[10]]])
    out, issues = sanitize_site_hourly(sh)
    assert len(out) == n + 1
    assert {"missing_energy", "negative_energy", "duplicate"} <= set(out.data_quality_flag)
    assert issues


@pytest.mark.parametrize("corrupt", ["nan", "missing_col", "none", "empty", "garbage"])
def test_pipeline_survives_corrupt_input(tmp_path, corrupt):
    d = _data()
    sh = d["site_hourly"]
    d["site_hourly"] = {
        "nan": sh.assign(energy_kwh=np.nan),
        "missing_col": sh.drop(columns=["energy_kwh"]),
        "none": None,
        "empty": sh.iloc[0:0],
        "garbage": sh.assign(energy_kwh="x", ts="not a date"),
    }[corrupt]
    r = run("bucharest", "2025-06-12", tmp_path, data=d)
    assert r["review_entries"] >= 1
    assert _read(tmp_path, "review_queue.json")
    assert any(x["status"] == "human_review" for x in _read(tmp_path, "decision_log.json"))
    assert any("input_unusable" in a["message"] for a in _read(tmp_path, "alerts.json"))


def test_partially_corrupt_flags_and_routes(tmp_path):
    d = _data()
    sh = d["site_hourly"].copy()
    sh["energy_kwh"] = sh.energy_kwh.astype(float)
    site = sh.site_id.iloc[0]
    sh.loc[sh.site_id == site, "energy_kwh"] = np.nan   # one site entirely bad
    d["site_hourly"] = sh
    run("bucharest", "2025-06-12", tmp_path, data=d)
    assert any(e["entity_id"] == site for e in _read(tmp_path, "review_queue.json"))
    assert any(a["message"].startswith("input_quality") for a in _read(tmp_path, "alerts.json"))


def test_model_crash_uses_fallback(tmp_path):
    def boom(*a):
        raise RuntimeError("model exploded")
    r = run("bucharest", "2025-06-12", tmp_path, data=_data(), model=boom)
    assert r["review_entries"] >= 1
    msgs = [a["message"] for a in _read(tmp_path, "alerts.json")]
    assert any("model_failure" in m for m in msgs)
    assert any("fallback" in m for m in msgs)


def test_bad_model_quantiles_replaced_with_fallback(tmp_path):
    run("bucharest", "2025-06-12", tmp_path, data=_data(), model=_model(5.0, 1.0, 2.0))
    msgs = [a["message"] for a in _read(tmp_path, "alerts.json")]
    assert any("forecast_rows_replaced" in m for m in msgs)
    assert any("fallback" in m for m in msgs)
    assert _read(tmp_path, "review_queue.json")


def test_good_model_is_auto(tmp_path):
    run("bucharest", "2025-06-12", tmp_path, data=_data(), model=_model(9.0, 10.0, 11.0))
    dec = _read(tmp_path, "decision_log.json")
    assert dec and all(x["status"] == "auto" for x in dec)
    assert _read(tmp_path, "review_queue.json") == []


def test_wide_interval_goes_to_review(tmp_path):
    run("bucharest", "2025-06-12", tmp_path, data=_data(), model=_model(1.0, 10.0, 100.0))
    q = _read(tmp_path, "review_queue.json")
    assert q and any("interval_width_ratio" in r for e in q for r in e["reasons"])
