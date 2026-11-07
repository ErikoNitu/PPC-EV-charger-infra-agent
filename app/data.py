"""Loading and reshaping of pipeline outputs for the UI. No scoring or finance logic lives here."""
from __future__ import annotations

import json
import os
from pathlib import Path

import h3
import pandas as pd

from gridsight.contracts.schemas import CONTRACTS, validate

DEFAULT_PATH = Path("outputs/site_assessment.parquet")
DEFAULT_OUTPUT_DIR = Path("outputs")
REVIEW_KEYS = {"decision_id", "entity_id", "reasons", "confidence"}


def site_assessment_path() -> Path:
    return Path(os.environ.get("GRIDSIGHT_SITE_ASSESSMENT", DEFAULT_PATH))


def output_dir() -> Path:
    """Directory holding the pipeline outputs of `gridsight.run` (schedule, decision log, ...)."""
    return Path(os.environ.get("GRIDSIGHT_OUTPUT_DIR", DEFAULT_OUTPUT_DIR))


def _missing(p: Path) -> FileNotFoundError:
    return FileNotFoundError(f"{p} not found. Run `make app` (creates synthetic demo output) "
                             "or point GRIDSIGHT_OUTPUT_DIR at a pipeline output directory.")


def latest_mtime(directory: str | Path, names: tuple[str, ...]) -> float:
    """Newest modification time among the named files that exist (cache key for the UI); 0 if none."""
    base = Path(directory)
    times = [(base / n).stat().st_mtime for n in names if (base / n).exists()]
    return max(times, default=0.0)


def _read_table(p: Path) -> pd.DataFrame:
    if not p.exists():
        raise _missing(p)
    return pd.read_csv(p) if p.suffix == ".csv" else pd.read_parquet(p)


def load_site_assessment(path: str | Path | None = None) -> pd.DataFrame:
    """Read a saved `site_assessment` table (.parquet or .csv) and validate it against the contract."""
    p = Path(path) if path is not None else site_assessment_path()
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Run `make app` (creates synthetic demo output) "
                                "or point GRIDSIGHT_SITE_ASSESSMENT at a pipeline output.")
    df = pd.read_csv(p) if p.suffix == ".csv" else pd.read_parquet(p)
    validate("site_assessment", df)
    return df


def load_schedule(directory: str | Path | None = None) -> pd.DataFrame:
    """`schedule.csv` written by `gridsight.run`, validated against the `schedule` contract."""
    p = Path(directory or output_dir()) / "schedule.csv"
    df = _read_table(p)
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df.ts, utc=True)
    validate("schedule", df)
    return df


def load_grid_check(directory: str | Path | None = None) -> pd.DataFrame:
    """`grid_check_result` table (.csv or .parquet) in the output directory, validated against its contract."""
    base = Path(directory or output_dir())
    p = base / "grid_check_result.parquet"
    if not p.exists():
        p = base / "grid_check_result.csv"
    df = _read_table(p)
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df.ts, utc=True)
    validate("grid_check_result", df)
    return df


def load_decision_log(directory: str | Path | None = None) -> pd.DataFrame:
    """`decision_log.json` (records) written by `gridsight.run`, validated against `decision_record`."""
    p = Path(directory or output_dir()) / "decision_log.json"
    if not p.exists():
        raise _missing(p)
    records = json.loads(p.read_text())
    if not records:
        return pd.DataFrame(columns=list(CONTRACTS["decision_record"][0]))
    df = pd.DataFrame(records)
    df["ts"] = pd.to_datetime(df.ts, utc=True)
    for col in ("decision_id", "type", "action", "input_refs", "forecast_refs", "binding_constraint",
                "status", "explanation"):
        df[col] = df[col].astype(str)
    validate("decision_record", df)
    return df


def load_review_queue(directory: str | Path | None = None) -> pd.DataFrame:
    """`review_queue.json` (list of entries) written by `gridsight.run`. Entries point at a decision_id."""
    p = Path(directory or output_dir()) / "review_queue.json"
    if not p.exists():
        raise _missing(p)
    entries = json.loads(p.read_text())
    if not entries:
        return pd.DataFrame(columns=sorted(REVIEW_KEYS))
    df = pd.DataFrame(entries)
    missing = REVIEW_KEYS - set(df.columns)
    if missing:
        raise ValueError(f"{p}: review entries lack {sorted(missing)}")
    return df


def parse_json(raw: str):
    """Decode a JSON-text field (explanation, input_refs, ...); non-JSON text is shown as it is."""
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return {"raw": raw}


def breakdown(raw: str) -> dict:
    return json.loads(raw)


def components(raw: str) -> pd.DataFrame:
    """Score components with their weights, as stored by the planner (read, not recomputed)."""
    b = breakdown(raw)
    weights = b.get("weights", {})
    return pd.DataFrame([{"component": k, "value": v, "weight": weights.get(k)}
                         for k, v in b["components"].items()])


def with_positions(df: pd.DataFrame) -> pd.DataFrame:
    """Add lat/lon from the H3 id for plotting; rows whose id is not a valid H3 cell are dropped."""
    lat, lon, keep = [], [], []
    for cid in df.h3_id:
        try:
            la, lo = h3.cell_to_latlng(cid)
        except Exception:  # noqa: BLE001 - not an H3 id, cannot be placed on the map
            la = lo = float("nan")
            keep.append(False)
        else:
            keep.append(True)
        lat.append(la)
        lon.append(lo)
    return df.assign(lat=lat, lon=lon)[keep].reset_index(drop=True)


def best_per_cell(df: pd.DataFrame) -> pd.DataFrame:
    """Highest-scoring charger type for each cell (for the map)."""
    return df.sort_values("score", ascending=False).drop_duplicates("h3_id").reset_index(drop=True)


def score_color(score: float, lo: float, hi: float, feasible: bool) -> list[int]:
    """Red (low) to green (high); infeasible sites are grey."""
    if not feasible:
        return [140, 140, 140, 200]
    t = 0.5 if hi <= lo else min(max((score - lo) / (hi - lo), 0.0), 1.0)
    return [int(220 * (1 - t) + 30 * t), int(60 * (1 - t) + 170 * t), 60, 220]
