"""GRI-66: neighbourhood / sector names per H3 cell from OpenStreetMap.

Source: OpenStreetMap via the Overpass API (https://overpass-api.de/api/interpreter),
(c) OpenStreetMap contributors, licence ODbL 1.0. Records: data/manifest.yaml.

Output (`--out DIR/osm_places.parquet`, a side table outside the contracts): h3_id, neighbourhood, sector,
name. `neighbourhood` is the nearest `place=suburb|neighbourhood|quarter` centre within MAX_PLACE_M of the
cell centre; `sector` is the administrative boundary (name starting "Sector") containing the cell centre.
`name` is the display name: "neighbourhood, sector", or whichever exists, or null (the UI then falls back to
the H3 label). The raw Overpass answers are cached next to the other OSM data in `data/raw/osm`.

The HTTP client is injectable (`client(url, query) -> dict`) so tests run on a fixture without network.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h3
import pandas as pd
import yaml

from gridsight.data.fetch_osm_poi_roads import (OVERPASS_URL, Client, _haversine_m, _point, cells_for_bbox,
                                                http_client)

OUT_NAME = "osm_places.parquet"
PLACE_KINDS = ("suburb", "neighbourhood", "quarter")
MAX_PLACE_M = 2_500.0  # a place centre farther than this from the cell centre is not used


def places_query(bbox) -> str:
    s, w, n, e = bbox
    return (f'[out:json][timeout:180];nwr["place"~"^({"|".join(PLACE_KINDS)})$"]["name"]({s},{w},{n},{e});'
            "out center;")


def sectors_query(bbox) -> str:
    s, w, n, e = bbox
    return ('[out:json][timeout:180];relation["boundary"="administrative"]["name"~"^Sector"]'
            f"({s},{w},{n},{e});out geom;")


def _rings(rel: dict) -> list[list[tuple[float, float]]]:
    """Closed outer rings (lat, lon) assembled by joining the relation's outer way geometries."""
    ways = [[(g["lat"], g["lon"]) for g in m["geometry"]] for m in rel.get("members", [])
            if m.get("type") == "way" and m.get("role") in ("outer", "") and m.get("geometry")]
    rings = []
    while ways:
        ring = ways.pop(0)
        grew = True
        while grew and ring[0] != ring[-1]:
            grew = False
            for i, w in enumerate(ways):
                if w[0] == ring[-1]:
                    ring = ring + w[1:]
                elif w[-1] == ring[-1]:
                    ring = ring + w[::-1][1:]
                elif w[-1] == ring[0]:
                    ring = w[:-1] + ring
                elif w[0] == ring[0]:
                    ring = w[::-1][:-1] + ring
                else:
                    continue
                ways.pop(i)
                grew = True
                break
        if ring[0] == ring[-1] and len(ring) >= 4:
            rings.append(ring)
    return rings


def _inside(pt, ring) -> bool:
    y, x = pt
    hit = False
    for (y1, x1), (y2, x2) in zip(ring, ring[1:]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            hit = not hit
    return hit


def assign(cells: list[str], places: dict, sectors: dict) -> pd.DataFrame:
    """Name every cell from raw Overpass JSON (places, sectors)."""
    pl = [(_point(el), el["tags"]["name"]) for el in places.get("elements", [])
          if el.get("tags", {}).get("name") and _point(el)]
    secs = [(el["tags"]["name"], _rings(el)) for el in sectors.get("elements", []) if el.get("tags", {}).get("name")]
    rows = []
    for cell in cells:
        centre = h3.cell_to_latlng(cell)
        nb = None
        if pl:
            d, nb = min((_haversine_m(centre, p), n) for p, n in pl)
            nb = nb if d <= MAX_PLACE_M else None
        sector = next((n for n, rings in secs if any(_inside(centre, r) for r in rings)), None)
        name = ", ".join(x for x in (nb, sector) if x) or None
        rows.append({"h3_id": cell, "neighbourhood": nb, "sector": sector, "name": name})
    return pd.DataFrame(rows, columns=["h3_id", "neighbourhood", "sector", "name"])


def fetch(bbox, res: int, client: Client | None = None, cache_dir: Path | None = None,
          city: str = "bucharest") -> pd.DataFrame:
    """Download (or read from the raw cache) both Overpass answers and name every cell of the bbox."""
    client = client or http_client
    raw = {}
    for key, query in (("places", places_query(bbox)), ("sectors", sectors_query(bbox))):
        path = cache_dir / f"{city}_{key}.json" if cache_dir else None
        if path and path.exists():
            raw[key] = json.loads(path.read_text())
            continue
        raw[key] = client(OVERPASS_URL, query)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(raw[key]))
    return assign(cells_for_bbox(bbox, res), raw["places"], raw["sectors"])


def name_map(df: pd.DataFrame | None) -> dict[str, str]:
    """h3_id -> display name for the cells that have one."""
    if df is None or df.empty:
        return {}
    d = df.dropna(subset=["name"])
    return dict(zip(d.h3_id, d.name))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--config", default="configs/default.yaml", type=Path)
    ap.add_argument("--cache-dir", default=Path("data/raw/osm"), type=Path)
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text())
    df = fetch(cfg["bbox"], cfg["h3_resolution"], cache_dir=a.cache_dir, city=cfg["city"])
    a.out.mkdir(parents=True, exist_ok=True)
    target = a.out / OUT_NAME
    df.to_parquet(target, index=False)
    print(f"osm_places: {len(df)} rows, {int(df.name.notna().sum())} named, "
          f"sha256 {hashlib.sha256(target.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
