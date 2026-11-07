"""Decision log: collects `decision_record` entries and persists them."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from gridsight.contracts.schemas import CONTRACTS, validate

_COLUMNS = list(CONTRACTS["decision_record"][0])
# Dtypes for the empty frame, so the contract kinds ("t", "f") still hold without rows.
_EMPTY_DTYPES = {"ts": "datetime64[ns, UTC]", "confidence": "float64"}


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
        """Return the log as a decision_record frame.

        An empty log gives a zero-row frame with the contract columns and dtypes, so it
        still validates and `write` produces a valid (empty) decision_log.json.
        """
        if not self._rows:
            df = pd.DataFrame({c: pd.Series(dtype=_EMPTY_DTYPES.get(c, object)) for c in _COLUMNS})
        else:
            df = pd.DataFrame(self._rows)
        validate("decision_record", df)
        return df

    def write(self, path: str | Path) -> pd.DataFrame:
        df = self.to_frame()
        df.to_json(path, orient="records", date_format="iso")
        return df
