"""Loading and reshaping of pipeline outputs for the UI. No scoring or finance logic lives here."""
from __future__ import annotations

import json
import os
from pathlib import Path

import h3
import pandas as pd

from gridsight.contracts.schemas import validate

DEFAULT_PATH = Path("outputs/site_assessment.parquet")


def site_assessment_path() -> Path:
    return Path(os.environ.get("GRIDSIGHT_SITE_ASSESSMENT", DEFAULT_PATH))


def load_site_assessment(path: str | Path | None = None) -> pd.DataFrame:
    """Read a saved `site_assessment` table (.parquet or .csv) and validate it against the contract."""
    p = Path(path) if path is not None else site_assessment_path()
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Run `make app` (creates synthetic demo output) "
                                "or point GRIDSIGHT_SITE_ASSESSMENT at a pipeline output.")
    df = pd.read_csv(p) if p.suffix == ".csv" else pd.read_parquet(p)
    validate("site_assessment", df)
    return df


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
