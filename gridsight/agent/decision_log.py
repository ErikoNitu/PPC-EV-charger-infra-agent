"""Decision log: collects `decision_record` entries and persists them."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from gridsight.contracts.schemas import validate


class DecisionLog:
    def __init__(self) -> None:
        self._rows: list[dict] = []

    def record(self, ts: pd.Timestamp, type: str, action: str, *, input_refs: list[str],
               forecast_refs: list[str], binding_constraint: str = "none", confidence: float = 0.0,
               status: str = "human_review", explanation: dict | None = None) -> str:
        decision_id = f"d{len(self._rows):04d}"
        self._rows.append(dict(
            decision_id=decision_id, ts=ts, type=type, action=action,
            input_refs=json.dumps(input_refs), forecast_refs=json.dumps(forecast_refs),
            binding_constraint=binding_constraint, confidence=confidence, status=status,
            explanation=json.dumps(explanation or {"reason": action})))
        return decision_id

    def __len__(self) -> int:
        return len(self._rows)

    def to_frame(self) -> pd.DataFrame:
        df = pd.DataFrame(self._rows)
        validate("decision_record", df)
        return df

    def write(self, path: str | Path) -> pd.DataFrame:
        df = self.to_frame()
        df.to_json(path, orient="records", date_format="iso")
        return df
