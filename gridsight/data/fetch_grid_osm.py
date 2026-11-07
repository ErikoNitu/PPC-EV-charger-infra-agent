"""GRI-58: real positions of substations and transformers in Bucharest from OpenStreetMap.

Source: OpenStreetMap via the Overpass API (https://overpass-api.de/api/interpreter), objects tagged
`power=substation` and `power=transformer`. (c) OpenStreetMap contributors, licence ODbL 1.0
(https://www.openstreetmap.org/copyright). Records: data/manifest.yaml.

Output (`--out DIR/grid_osm.parquet`): osm_id, kind (substation|transformer), lat, lon, voltage, substation_tag.
Only positions (and the tags that exist) are real. OSM does not carry transformer ratings or the network
topology, so ratings and the cell-to-transformer mapping stay assumptions (see agent/real_data.py).
The raw Overpass response is cached under data/raw/grid_osm/. The HTTP client is injectable (offline tests).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable

import h3
import pandas as pd
import yaml

from gridsight.data import fetch_stations

OUT_NAME = "grid_osm.parquet"
KINDS = ("substation", "transformer")
COLUMNS = ["osm_id", "kind", "lat", "lon", "voltage", "substation_tag"]
RETRIES = 4

OverpassClient = Callable[[str], dict]


def osm_query(bbox) -> str:
    s, w, n, e = bbox
    parts = "".join(f'{t}["power"="{k}"]({s},{w},{n},{e});' for k in KINDS for t in ("node", "way"))
    return f"[out:json][timeout:180];({parts});out center tags;"


def parse(elements: list, bbox) -> pd.DataFrame:
    s, w, n, e = bbox
    rows = []
    for el in elements:
        tags = el.get("tags", {})
        kind = tags.get("power")
        if kind not in KINDS:
            continue
        pt = el if "lat" in el else el.get("center")
        if not pt or not (s <= pt["lat"] <= n and w <= pt["lon"] <= e):
            continue
        rows.append({"osm_id": f"{el['type']}/{el['id']}", "kind": kind, "lat": float(pt["lat"]),
                     "lon": float(pt["lon"]), "voltage": tags.get("voltage"),
                     "substation_tag": tags.get("substation")})
    return pd.DataFrame(rows, columns=COLUMNS).drop_duplicates("osm_id").reset_index(drop=True)


def coverage(df: pd.DataFrame, bbox, cell_res: int = 7) -> dict:
    """Counts, and the share of the bbox's H3 res-7 cells that hold at least one element."""
    s, w, n, e = bbox
    area = {h3.latlng_to_cell(la, lo, cell_res)
            for la in [s + (n - s) * i / 60 for i in range(61)] for lo in [w + (e - w) * j / 60 for j in range(61)]}
    out = {"n_total": int(len(df))}
    for k in KINDS:
        out[f"n_{k}"] = int((df.kind == k).sum())
    hit = {h3.latlng_to_cell(r.lat, r.lon, cell_res) for r in df.itertuples()}
    out["res7_cells_in_bbox"] = len(area | hit)
    out["res7_cells_with_element"] = len(hit)
    out["res7_share"] = round(len(hit) / len(area | hit), 3)
    return out


def fetch(bbox, *, overpass: OverpassClient | None = None, cache_dir: Path | None = None,
          sleep: Callable[[float], None] = time.sleep) -> pd.DataFrame:
    overpass = overpass or fetch_stations.http_overpass      # looked up at call time so patches apply
    path = cache_dir / "bucharest_power.json" if cache_dir else None
    raw = None
    if path and path.exists():
        raw = json.loads(path.read_text())
    else:
        for attempt in range(RETRIES):
            try:
                raw = overpass(osm_query(bbox))
                break
            except Exception:  # Overpass answers 502/504 under load: back off and retry
                if attempt == RETRIES - 1:
                    raise
                sleep(10 * 2 ** attempt)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(raw))
    return parse(raw.get("elements", []), bbox)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--config", default="configs/default.yaml", type=Path)
    ap.add_argument("--cache-dir", default=Path("data/raw/grid_osm"), type=Path)
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text())
    df = fetch(cfg["bbox"], cache_dir=a.cache_dir)
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out / OUT_NAME, index=False)
    print(f"grid_osm: {coverage(df, cfg['bbox'])}")


if __name__ == "__main__":
    main()
