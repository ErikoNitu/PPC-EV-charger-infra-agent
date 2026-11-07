"""Loading and reshaping of pipeline outputs for the UI. No scoring or finance logic lives here."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import h3
import pandas as pd

from gridsight.contracts.schemas import CONTRACTS, validate

DEFAULT_PATH = Path("outputs/site_assessment.parquet")
DEFAULT_OUTPUT_DIR = Path("outputs")
REVIEW_KEYS = {"decision_id", "entity_id", "reasons", "confidence"}


def site_assessment_path() -> Path:
    return Path(os.environ.get("GRIDSIGHT_SITE_ASSESSMENT", output_dir() / "site_assessment.parquet"))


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


def load_schedule(directory: str | Path | None = None, name: str = "schedule.csv") -> pd.DataFrame:
    """`schedule.csv` written by `gridsight.run`, validated against the `schedule` contract."""
    p = Path(directory or output_dir()) / name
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


# --- extra outputs written by real-data runs (all optional: views degrade when a file is missing) -------------

def read_json(name: str, directory: str | Path | None = None, default=None):
    p = Path(directory or output_dir()) / name
    return json.loads(p.read_text()) if p.exists() else default


def read_table(name: str, directory: str | Path | None = None, ts_cols: tuple[str, ...] = ("ts",)) -> pd.DataFrame | None:
    """Optional table in the output directory (.csv or .parquet); None when absent. Timestamp columns -> UTC."""
    p = Path(directory or output_dir()) / name
    if not p.exists():
        return None
    df = pd.read_csv(p) if p.suffix == ".csv" else pd.read_parquet(p)
    for c in ts_cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], utc=True)
    return df


def tid_labels(ids) -> dict[str, str]:
    """Short display names T-01, T-02, ... for (synthetic) transformer ids, stable by sorted id."""
    return {t: f"T-{i + 1:02d}" for i, t in enumerate(sorted(set(ids)))}


def haversine_km(lat1, lon1, lat2, lon2):
    import numpy as np

    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


_CRITICAL = ("transformer_overload:", "operations_failure", "model_failure", "input_unusable", "planning_unavailable")
_WARNING = ("grid_violation", "low_confidence", "unmet_demand", "input_quality", "explanation_failure",
            "forecast uses fallback", "grid_zone_missing")


def severity(message: str) -> str:
    """critical / warning / info, from the alert's kind prefix (as written by gridsight.run)."""
    if message.startswith(_CRITICAL):
        return "critical"
    if message.startswith(_WARNING):
        return "warning"
    return "info"


def actions_path(directory: str | Path | None = None) -> Path:
    return Path(directory or output_dir()) / "human_actions.json"


def run_id(directory: str | Path | None = None) -> str:
    """Scope human decisions to one run; pipeline decision ids restart at d0000 each run."""
    base = Path(directory or output_dir())
    meta = read_json("run_meta.json", base, {}) or {}
    if meta.get("started"):
        return str(meta["started"])
    log = base / "decision_log.json"
    return hashlib.sha256(log.read_bytes()).hexdigest() if log.exists() else "unversioned"


def load_actions(directory: str | Path | None = None, *, current_run: bool = True) -> list[dict]:
    p = actions_path(directory)
    entries = json.loads(p.read_text()) if p.exists() else []
    if current_run:
        identity = run_id(directory)
        entries = [a for a in entries if a.get("run_id") == identity]
    return entries


def record_action(subject: str, action: str, directory: str | Path | None = None, *, details: dict | None = None) -> dict:
    """Append a human decision (review queue / candidate site) to human_actions.json next to the run outputs."""
    import fcntl

    path = actions_path(directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"ts": pd.Timestamp.now(tz="UTC").isoformat(), "subject": subject, "action": action,
             "run_id": run_id(directory), "details": details or {}}
    # Serialize concurrent sessions and replace atomically so readers never see half a JSON document.
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        entries = load_actions(directory, current_run=False) + [entry]
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
            temporary = Path(tmp.name)
            try:
                json.dump(entries, tmp, indent=2, allow_nan=False)
                tmp.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
    return entry


def planned_sites(directory: str | Path | None = None) -> list[tuple[str, str]]:
    """Latest manually chosen charger per cell, for the current run."""
    chosen = {}
    for entry in load_actions(directory):
        parts = entry["subject"].split(":")
        if len(parts) != 3 or parts[0] != "site":
            continue
        _, cid, ctype = parts
        if entry["action"] == "add_to_plan":
            chosen[cid] = ctype
        elif entry["action"] == "remove_from_plan":
            chosen.pop(cid, None)
    return list(chosen.items())


def resolved_reviews(directory: str | Path | None = None) -> dict[str, str]:
    """Latest review disposition; sending a candidate again reopens its review."""
    resolved = {}
    for entry in load_actions(directory):
        if entry["action"] in {"accepted", "overridden"}:
            resolved[entry["subject"]] = entry["action"]
        elif entry["action"] == "send_to_review":
            resolved.pop("review:manual:" + entry["subject"].removeprefix("site:"), None)
    return resolved


def load_review_state(directory: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Combine pipeline review items with candidate reviews requested from the map."""
    manual = {a["subject"]: a for a in load_actions(directory) if a["action"] == "send_to_review"}
    try:
        dec = load_decision_log(directory)
    except FileNotFoundError:
        if not manual:
            raise
        dec = pd.DataFrame(columns=list(CONTRACTS["decision_record"][0]))
    try:
        queue = load_review_queue(directory)
    except FileNotFoundError:
        if not dec.empty:
            raise
        queue = pd.DataFrame(columns=sorted(REVIEW_KEYS))
    records, entries = [], []
    for subject, a in manual.items():
        _, cid, ctype = subject.split(":", 2)
        did = f"manual:{cid}:{ctype}"
        details = a.get("details", {})
        confidence = float(details.get("confidence", 0.0))
        reason = "Candidate sent to human review from the map"
        records.append(dict(decision_id=did, ts=pd.Timestamp(a["ts"]), type="site",
                            action=f"review {ctype} at {cid}", input_refs=json.dumps([f"site_assessment:{cid}:{ctype}"]),
                            forecast_refs="[]", binding_constraint="human_review", confidence=confidence,
                            status="human_review", explanation=json.dumps({"reason": reason, **details})))
        entries.append(dict(decision_id=did, entity_id=cid, reasons=[reason], confidence=confidence))
    if records:
        dec = pd.concat([dec, pd.DataFrame(records)], ignore_index=True) if len(dec) else pd.DataFrame(records)
        queue = pd.concat([queue, pd.DataFrame(entries)], ignore_index=True) if len(queue) else pd.DataFrame(entries)
    return dec, queue
