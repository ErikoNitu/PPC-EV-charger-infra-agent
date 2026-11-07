import json

import pandas as pd

from gridsight.contracts.schemas import validate
from gridsight.run import run


def test_run_produces_outputs(tmp_path):
    r = run("bucharest", "2025-06-12", tmp_path)
    assert {"report.md", "schedule.csv", "alerts.json", "decision_log.json"} <= set(r["files"])


def test_outputs_content(tmp_path):
    run("bucharest", "2025-06-12", tmp_path)
    dec = pd.read_json(tmp_path / "decision_log.json", orient="records")
    dec["ts"] = pd.to_datetime(dec.ts, utc=True)
    for col in ("decision_id", "type", "action", "input_refs", "forecast_refs",
                "binding_constraint", "status", "explanation"):
        dec[col] = dec[col].astype(str)
    validate("decision_record", dec)
    assert all(json.loads(e) for e in dec.explanation)
    assert isinstance(json.loads((tmp_path / "alerts.json").read_text()), list)
    assert "report" in (tmp_path / "report.md").read_text().lower()
