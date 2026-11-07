"""Edge-case tests for the decision log (GRI-29). Uses a tmp_path for files; no network."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from gridsight.agent.decision_log import DecisionLog
from gridsight.contracts.schemas import CONTRACTS, ContractError, validate

TS = pd.Timestamp("2025-06-12 06:00", tz="UTC")


def _log_one(log: DecisionLog, **kw) -> str:
    args = dict(input_refs=["synthetic"], forecast_refs=["stub-0"])
    args.update(kw)
    return log.record(TS, "schedule", "stub schedule", **args)


def test_ids_are_sequential_and_zero_padded():
    log = DecisionLog()
    ids = [_log_one(log) for _ in range(3)]
    assert ids == ["d0000", "d0001", "d0002"]


def test_default_status_is_human_review_and_default_confidence_is_zero():
    log = DecisionLog()
    _log_one(log)
    df = log.to_frame()
    assert df.status.iloc[0] == "human_review"
    assert df.confidence.iloc[0] == 0.0
    assert df.binding_constraint.iloc[0] == "none"


def test_frame_conforms_to_decision_record_contract():
    log = DecisionLog()
    _log_one(log, status="auto", confidence=0.9)
    _log_one(log, binding_constraint="transformer")
    validate("decision_record", log.to_frame())


def test_refs_are_stored_as_json_lists_and_round_trip():
    log = DecisionLog()
    _log_one(log, input_refs=["a", "b"], forecast_refs=[])
    df = log.to_frame()
    assert json.loads(df.input_refs.iloc[0]) == ["a", "b"]
    assert json.loads(df.forecast_refs.iloc[0]) == []


def test_explanation_defaults_to_the_action_when_not_given():
    log = DecisionLog()
    _log_one(log)
    assert json.loads(log.to_frame().explanation.iloc[0]) == {"reason": "stub schedule"}


def test_explanation_payload_is_kept_as_given():
    log = DecisionLog()
    _log_one(log, explanation={"reason": "fallback", "driver": "seasonal_naive"})
    assert json.loads(log.to_frame().explanation.iloc[0]) == {"reason": "fallback", "driver": "seasonal_naive"}


def test_status_outside_allowed_values_is_rejected():
    log = DecisionLog()
    _log_one(log, status="approved")
    with pytest.raises(ContractError, match="status"):
        log.to_frame()


def test_naive_timestamp_is_rejected_by_the_contract():
    log = DecisionLog()
    log.record(pd.Timestamp("2025-06-12 06:00"), "alert", "x", input_refs=[], forecast_refs=[])
    with pytest.raises(ContractError, match="ts"):
        log.to_frame()


def test_write_round_trips_the_frame(tmp_path):
    log = DecisionLog()
    _log_one(log, explanation={"reason": "r"})
    written = log.write(tmp_path / "decision_log.json")
    assert (tmp_path / "decision_log.json").exists()
    back = pd.read_json(tmp_path / "decision_log.json", orient="records")
    assert list(back.decision_id) == list(written.decision_id)
    assert list(back.status) == ["human_review"]


def test_recording_does_not_touch_earlier_rows():
    log = DecisionLog()
    first = _log_one(log, status="auto")
    snapshot = log.to_frame()
    _log_one(log, status="human_review")
    later = log.to_frame()
    assert later.iloc[0].to_dict() == snapshot.iloc[0].to_dict()
    assert first == "d0000"


# --- empty log (GRI-42) --------------------------------------------------------------------

def test_empty_log_gives_an_empty_conforming_frame():
    df = DecisionLog().to_frame()
    assert df.empty
    validate("decision_record", df)


def test_empty_log_frame_has_the_decision_record_columns():
    df = DecisionLog().to_frame()
    assert list(df.columns) == list(CONTRACTS["decision_record"][0])


def test_empty_log_write_produces_a_valid_empty_json_file(tmp_path):
    p = tmp_path / "decision_log.json"
    written = DecisionLog().write(p)
    assert written.empty
    assert json.loads(p.read_text()) == []
    back = pd.read_json(p, orient="records")
    assert back.empty
