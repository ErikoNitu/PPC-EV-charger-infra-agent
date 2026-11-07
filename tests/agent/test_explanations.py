"""GRI-31: explanation payloads are filled, sorted, deterministic and land in decision_log.json."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from gridsight.explain import (
    LGBMExplainer,
    ModelBExplainer,
    build_explanation,
    explain_binding_constraints,
    explain_constraint,
    get_explainer,
    similar_stations,
)
from gridsight.models.datasets import synthetic_history
from gridsight.models.lgbm import LGBMQuantile, as_run_model
from gridsight.run import run
from gridsight.synthetic.generate import generate

START = pd.Timestamp("2019-03-02", tz="UTC")


@pytest.fixture(scope="module")
def fitted():
    d = synthetic_history("2019-01-01", "2019-03-14", seed=1, n_sites=2)
    m = LGBMQuantile(dict(n_estimators=30, num_leaves=7))
    m.fit(d["site_hourly"], d["weather"], train_end=pd.Timestamp("2019-03-01", tz="UTC"))
    m.update_history(d["site_hourly"], d["weather"])
    return m


def test_attributions_sorted_filled_deterministic(fitted):
    ex = get_explainer(fitted)
    a = ex.explain_entity("synth_site0", START)
    b = LGBMExplainer(fitted).explain_entity("synth_site0", START)
    assert a == b
    top = a["top_features"]
    assert len(top) == 5 and all(t["feature"] for t in top)
    mags = [abs(t["contribution"]) for t in top]
    assert mags == sorted(mags, reverse=True) and mags[0] > 0
    json.dumps(a)


def test_model_b_is_stub():
    with pytest.raises(NotImplementedError):
        ModelBExplainer().explain_rows(pd.DataFrame())
    with pytest.raises(NotImplementedError):
        get_explainer(object())


def test_similar_stations_deterministic_and_excludes_self():
    cells = generate()["cells"]
    cid = cells.h3_id.iloc[0]
    r1, r2 = similar_stations(cells, cid, k=3), similar_stations(cells, cid, k=3)
    assert r1 == r2 and len(r1["neighbours"]) == 3 and r1["text"]
    assert cid not in [n["h3_id"] for n in r1["neighbours"]]
    d = [n["distance"] for n in r1["neighbours"]]
    assert d == sorted(d)
    with pytest.raises(KeyError):
        similar_stations(cells, "nope")


def test_binding_constraint_text():
    sch = pd.DataFrame({"binding_constraint": ["none", "transformer", "transformer", "price"]})
    e = explain_binding_constraints(sch)
    assert e["dominant"] == "transformer" and e["counts"]["transformer"] == 2 and "transformer" in e["text"]
    assert explain_binding_constraints(sch.iloc[:0])["text"]
    assert "no description" in explain_constraint("weird")
    assert explain_binding_constraints(sch.iloc[:1])["dominant"] == "none"


def test_build_explanation_has_summary():
    e = build_explanation("why", binding={"dominant": "none", "counts": {}, "text": "T."})
    assert e["schema"] == "explanation/v1" and e["summary"] == "why T."


def test_run_records_explanations(tmp_path, fitted):
    data = generate()
    hour_model = fitted
    d = synthetic_history("2019-01-01", "2019-03-14", seed=1, n_sites=2)
    data = {**data, "site_hourly": d["site_hourly"]}
    hour_model.update_history(d["site_hourly"], d["weather"])
    out = tmp_path / "o"
    run("x", "2019-03-02", out, data=data, model=as_run_model(hour_model),
        explainer=get_explainer(hour_model), new_sites=["synthcell00"])
    recs = json.loads((out / "decision_log.json").read_text())
    sched = [r for r in recs if r["type"] == "schedule"]
    # `site` decisions include the portfolio picks (GRI-32); the new-site candidate is the one named "candidate site".
    site = [r for r in recs if r["type"] == "site" and r["action"].startswith("candidate site")]
    assert sched and len(site) == 1
    for r in sched:
        ex = json.loads(r["explanation"])
        assert ex["summary"] and ex["binding_constraint"]["text"]
        top = ex["feature_attributions"]["top_features"]
        assert top and [abs(t["contribution"]) for t in top] == sorted((abs(t["contribution"]) for t in top), reverse=True)
    assert json.loads(site[0]["explanation"])["similar_stations"]["neighbours"]


def test_run_without_explainer_still_fills_explanation(tmp_path):
    out = tmp_path / "o"
    run("x", "2025-06-12", out)
    for r in json.loads((out / "decision_log.json").read_text()):
        assert json.loads(r["explanation"])
