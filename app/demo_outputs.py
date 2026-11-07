"""Synthetic `site_assessment` generator so the app works on a clean clone.

Runs the real planner (`SitePlanner.score`) on synthetic cells around Bucharest; the UI itself only
reads the saved file. Usage: python -m app.demo_outputs [--out outputs/site_assessment.parquet]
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

CENTER = (44.4268, 26.1025)   # Bucharest
H3_RES = 8
N_TRANSFORMERS = 8


def build(seed: int = 7, n_cells: int = 12) -> pd.DataFrame:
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
    grid = PandapowerGrid()
    grid.build(zones)
    return SitePlanner().score(cells, pd.concat(parts), grid)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/site_assessment.parquet")
    out = Path(ap.parse_args().out)
    df = build()
    validate("site_assessment", df)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".csv":
        df.to_csv(out, index=False)
    else:
        df.to_parquet(out, index=False)
    print(f"wrote {len(df)} synthetic site_assessment rows to {out}")


if __name__ == "__main__":
    main()
