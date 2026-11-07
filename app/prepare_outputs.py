"""Fill in the pipeline outputs the dashboard reads, before `make app` starts Streamlit.

- All five outputs present: nothing to do.
- Outputs missing and real data in data/processed/ (REAL_MARKER exists): run the real pipeline, the same command as
  `make run`. That needs the trained Model A (`make train`); without it the script stops and writes nothing.
- Outputs missing and no real data (clean clone, CI): synthetic demo outputs, as before (`python -m app.demo_outputs`).

Usage: python -m app.prepare_outputs     (run from the repository root, as the Makefile does)
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

OUT_DIR = Path("outputs")
REQUIRED = ("site_assessment.parquet", "schedule.csv", "grid_check_result.csv", "decision_log.json",
            "review_queue.json")
DATA_DIR = Path("data/processed")
REAL_MARKER = DATA_DIR / "palo_alto" / "site_hourly.parquet"
MODEL_META = OUT_DIR / "model_a" / "model" / "model_meta.json"
CITY, DATE = "bucharest", "2025-06-12"


def plan(out_dir: Path, real_marker: Path, model_meta: Path, required: tuple[str, ...] = REQUIRED) -> str:
    """'present' (nothing to do), 'real' (run the real pipeline), 'needs_model' (stop) or 'demo' (synthetic)."""
    if all((out_dir / name).exists() for name in required):
        return "present"
    if not real_marker.exists():
        return "demo"
    return "real" if model_meta.exists() else "needs_model"


def command(action: str) -> list[str]:
    if action == "real":
        return [sys.executable, "-m", "gridsight.run", "--city", CITY, "--date", DATE, "--data-dir", str(DATA_DIR)]
    return [sys.executable, "-m", "app.demo_outputs"]


def main() -> int:
    action = plan(OUT_DIR, REAL_MARKER, MODEL_META)
    if action == "present":
        return 0
    if action == "needs_model":
        print(f"make app: real data found in {DATA_DIR}/ but the outputs in {OUT_DIR}/ are missing and there is no "
              f"trained Model A at {MODEL_META.parent}/. Run `make train && make eval` first. Nothing was written.",
              file=sys.stderr)
        return 1
    if action == "real":
        print(f"make app: outputs missing, running the real pipeline on {DATA_DIR}/ (same as make run)")
    else:
        print("make app: outputs missing and no real data in data/processed/, creating synthetic demo outputs")
    return subprocess.run(command(action), check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
