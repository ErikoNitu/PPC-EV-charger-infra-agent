import json
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from app import data  # noqa: E402

COMP = {"financial": 0.8, "demand": 0.5, "grid": 0.6, "access": 0.9, "competition": 1.0}
W = {"financial": 0.4, "demand": 0.25, "grid": 0.2, "access": 0.1, "competition": 0.05}
C1 = h3.latlng_to_cell(44.43, 26.10, 8)
C2 = h3.latlng_to_cell(44.45, 26.12, 8)
BAD = "notacell"
APP = Path(__file__).resolve().parents[2] / "app" / "main.py"


def _row(h3_id, ctype, score, npv, payback, feasible, note=""):
    b = {"components": COMP, "weights": W, "min_headroom_kw": 10.0, "annual_demand_kwh": 1e4}
    if note:
        b["note"] = note
    return dict(h3_id=h3_id, charger_type=ctype, score=score, score_breakdown=json.dumps(b), npv_eur=npv,
                payback_years=payback, feasible=feasible, confidence=0.8)


@pytest.fixture
def sa(tmp_path, monkeypatch):
    df = pd.DataFrame([_row(C1, "AC22", 90.0, 5e4, 2.0, True),
                       _row(C1, "DC50", 70.0, 3e4, 4.0, True),
                       _row(C2, "AC22", 40.0, -2e3, np.nan, False, note="no_grid_zone"),
                       _row(BAD, "AC22", 50.0, 1e3, 9.0, True)])
    p = tmp_path / "site_assessment.csv"
    df.to_csv(p, index=False)
    monkeypatch.setenv("GRIDSIGHT_SITE_ASSESSMENT", str(p))
    return df, p


def _run():
    return AppTest.from_file(str(APP), default_timeout=60).run()


def _metrics(at):
    return {m.label: m.value for m in at.metric}


def test_loader_validates_and_rejects_bad_contract(sa, tmp_path):
    df, p = sa
    assert len(data.load_site_assessment(p)) == len(df)
    bad = tmp_path / "bad.csv"
    df.drop(columns="npv_eur").to_csv(bad, index=False)
    with pytest.raises(Exception):  # noqa: B017 - ContractError
        data.load_site_assessment(bad)


def test_positions_drop_non_h3_ids(sa):
    df, _ = sa
    pos = data.with_positions(df)
    assert BAD not in set(pos.h3_id)
    assert pos.lat.between(-90, 90).all()


def test_best_per_cell_and_colors(sa):
    df, _ = sa
    best = data.best_per_cell(df)
    assert best.h3_id.is_unique
    assert best[best.h3_id == C1].charger_type.iloc[0] == "AC22"
    assert data.score_color(10, 0, 100, False)[:3] == [140, 140, 140]
    assert data.score_color(100, 0, 100, True)[1] > data.score_color(0, 0, 100, True)[1]


def test_app_renders_map_and_investment(sa):
    at = _run()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Map", "Investment"]
    m = _metrics(at)
    assert m["Score"] == "90.0" and m["Payback"] == "2.0 y" and m["Feasible (grid)"] == "yes"
    at.radio(key="ctype").set_value("DC50").run()
    assert _metrics(at)["Payback"] == "4.0 y"


def test_app_shows_infeasible_and_never_payback(sa):
    at = _run()
    at.selectbox(key="cell").set_value(C2).run()
    m = _metrics(at)
    assert m["Payback"] == "never" and m["Feasible (grid)"] == "NO"
    assert any("grid check" in e.value for e in at.error)


def test_app_filter_feasible_only(sa):
    at = _run()
    assert C2 in at.selectbox(key="cell").options
    at.sidebar.checkbox[0].set_value(True).run()
    assert C2 not in at.selectbox(key="cell").options


def test_app_missing_file_shows_message(monkeypatch, tmp_path):
    monkeypatch.setenv("GRIDSIGHT_SITE_ASSESSMENT", str(tmp_path / "nope.parquet"))
    at = _run()
    assert not at.exception
    assert at.error and "make app" in at.error[0].value
