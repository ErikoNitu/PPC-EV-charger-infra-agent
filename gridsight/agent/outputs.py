"""Output writers for reports, schedules and alerts."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from gridsight.contracts.schemas import validate


def write_schedule(schedule: pd.DataFrame, path: str | Path) -> None:
    validate("schedule", schedule)
    schedule.to_csv(path, index=False)


def write_alerts(alerts: list[dict], path: str | Path) -> None:
    Path(path).write_text(json.dumps(alerts, indent=2, default=str))


def write_report(city: str, date: str, decisions: pd.DataFrame, alerts: list[dict],
                 path: str | Path) -> None:
    # An empty decisions frame may lack the `status` column entirely; count it as zero.
    statuses = decisions["status"] if "status" in decisions.columns else pd.Series([], dtype=object)
    n_review = int((statuses == "human_review").sum())
    lines = [f"# GridSight report: {city} {date}", "",
             "Stub pipeline on SYNTHETIC data.", "",
             f"- Decisions: {len(decisions)} ({n_review} need human review)",
             f"- Alerts: {len(alerts)}", ""]
    Path(path).write_text("\n".join(lines))
