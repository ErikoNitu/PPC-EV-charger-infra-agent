"""Synthetic demo outputs so the app works on a clean clone.

Everything here runs the real modules on synthetic inputs; the UI itself only reads the saved files:
- `site_assessment.parquet` from `SitePlanner.score` (planning view);
- `schedule.csv`, `decision_log.json`, `review_queue.json`, `alerts.json`, `report.md` from the real
  `gridsight.run.run` pipeline (operations and agent log views);
- `grid_check_result.csv` from `PandapowerGrid.check`, loading the scheduled power onto the transformer
  of the first synthetic grid zone (demo assumption: the stub hub sits on that transformer).

Usage: python -m app.demo_outputs [--out outputs/site_assessment.parquet]
All files are written next to `--out`.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h3
import numpy as np
import pandas as pd

from gridsight.contracts.schemas import validate
from gridsight.grid.network import PandapowerGrid
from gridsight.planning.site_scoring import SitePlanner
from gridsight.run import run

CENTER = (44.4268, 26.1025)   # Bucharest
H3_RES = 8
N_TRANSFORMERS = 8
PIPELINE_DATE = "2025-06-12"


def _inputs(seed: int = 7, n_cells: int = 12) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Synthetic cells, grid zones and hourly forecasts around Bucharest."""
    rng = np.random.default_rng(seed)
    disk = sorted(h3.grid_disk(h3.latlng_to_cell(*CENTER, H3_RES), 4))
    ids = [disk[i] for i in sorted(rng.choice(len(disk), size=n_cells, replace=False))]
    cells = pd.DataFrame(dict(
        h3_id=ids, city="bucharest", population=rng.uniform(500, 20000, n_cells),
        poi_retail=rng.integers(0, 30, n_cells).astype(float), poi_office=rng.integers(0, 30, n_cells).astype(float),
        poi_restaurant=rng.integers(0, 30, n_cells).astype(float), poi_parking=rng.integers(0, 10, n_cells).astype(float),
        road_density=rng.uniform(1, 15, n_cells), dist_main_road_m=rng.uniform(10, 2000, n_cells),
        existing_chargers=rng.integers(0, 5, n_cells), existing_power_kw=rng.uniform(0, 200, n_cells),
        label_kwh=np.nan))
    rated = {f"T{i}": float(rng.choice([160, 250, 400, 630, 1000])) for i in range(N_TRANSFORMERS)}
    tids = [f"T{i % N_TRANSFORMERS}" for i in range(n_cells)]
    zones = pd.DataFrame(dict(h3_id=ids, transformer_id=tids, rated_kva=[rated[t] for t in tids],
                              base_load_profile_id="synthetic_residential"))
    ts = pd.date_range("2025-06-12", periods=24, freq="h", tz="UTC")
    shape = 0.5 + 0.5 * np.sin((ts.hour.values - 6) / 24 * 2 * np.pi) ** 2
    parts = []
    for i, cid in enumerate(ids):
        base = rng.uniform(2, 30) * shape
        parts.append(pd.DataFrame(dict(entity_id=cid, ts=ts, p10=base * 0.8, p50=base, p90=base * 1.25,
                                       model_version="synthetic-demo", is_fallback=bool(i % 9 == 0))))
    return cells, zones, pd.concat(parts)


def write_all(site_path: Path, seed: int = 7, n_cells: int = 12) -> list[str]:
    """Write every file the app reads next to `site_path`. Returns the names written.

    Cost is dominated by the site scoring (one grid check per cell and charger type); the pipeline run and
    the demo grid check take about a second. No network access.
    """
    out_dir = site_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    cells, zones, forecasts = _inputs(seed, n_cells)
    grid = PandapowerGrid()
    grid.build(zones)
    sa = validate("site_assessment", SitePlanner().score(cells, forecasts, grid))
    sa.to_parquet(site_path, index=False)

    run("bucharest", PIPELINE_DATE, out_dir)
    schedule = pd.read_csv(out_dir / "schedule.csv")
    schedule["ts"] = pd.to_datetime(schedule.ts, utc=True)
    extra = pd.DataFrame(dict(transformer_id=zones.transformer_id.iloc[0], ts=schedule.ts,
                              extra_load_kw=schedule.power_kw.clip(lower=0.0)))
    validate("grid_check_result", grid.check(extra)).to_csv(out_dir / "grid_check_result.csv", index=False)
    return sorted(p.name for p in out_dir.iterdir())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/site_assessment.parquet")
    out = Path(ap.parse_args().out)
    names = write_all(out)
    print(f"wrote synthetic demo outputs to {out.parent}: {', '.join(names)}")


if __name__ == "__main__":
    main()
