"""D5: OpenStreetMap POIs and roads aggregated per H3 cell.

Source: OpenStreetMap via the Overpass API (https://overpass-api.de/api/interpreter),
(c) OpenStreetMap contributors, licence ODbL 1.0 (https://www.openstreetmap.org/copyright).
Records: data/manifest.yaml.

Output (`--out DIR/osm_poi_roads.parquet`): h3_id, city, poi_retail, poi_office, poi_restaurant,
poi_parking, road_density (km of road per km^2), dist_main_road_m (centroid to nearest main road).
These are the OSM-owned columns of the `cells` contract; population, existing chargers and labels
come from other fetchers and are merged by h3_id.

The HTTP client is injectable (`client(url, query) -> dict`) so tests run on a fixture without network.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

import h3
import pandas as pd
import yaml

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
USER_AGENT = "gridsight-hackathon/0.1 (data-fetch workflow)"
OUT_NAME = "osm_poi_roads.parquet"
MAIN_ROADS = {"motorway", "trunk", "primary", "secondary", "motorway_link", "trunk_link",
              "primary_link", "secondary_link"}
RESTAURANT = {"restaurant", "cafe", "fast_food", "bar", "pub"}
NO_MAIN_ROAD_M = 50_000.0  # distance used when the area has no main road at all
EARTH_R = 6_371_000.0

Client = Callable[[str, str], dict]


def poi_query(bbox) -> str:
    s, w, n, e = bbox
    box = f"({s},{w},{n},{e})"
    return (f'[out:json][timeout:180];(nwr["shop"]{box};nwr["office"]{box};'
            f'nwr["amenity"~"^(restaurant|cafe|fast_food|bar|pub|parking)$"]{box};);out center;')


def road_query(bbox) -> str:
    s, w, n, e = bbox
    return f'[out:json][timeout:180];way["highway"]({s},{w},{n},{e});out geom;'


def http_client(url: str, query: str) -> dict:
    req = urllib.request.Request(url, data=("data=" + urllib.parse.quote(query)).encode(),
                                 headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=300) as r:  # noqa: S310 (fixed https endpoint)
        return json.load(r)


def classify_poi(tags: dict) -> str | None:
    """One type per element; parking and eating take precedence over shop and office."""
    amenity = tags.get("amenity")
    if amenity == "parking":
        return "poi_parking"
    if amenity in RESTAURANT:
        return "poi_restaurant"
    if "shop" in tags:
        return "poi_retail"
    if "office" in tags:
        return "poi_office"
    return None


def _point(el: dict):
    if "lat" in el:
        return el["lat"], el["lon"]
    c = el.get("center")
    return (c["lat"], c["lon"]) if c else None


def _haversine_m(a, b) -> float:
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dl = math.radians(b[1] - a[1])
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R * math.asin(math.sqrt(h))


def _point_segment_m(p, a, b) -> float:
    """Distance in metres from p to segment a-b (local equirectangular projection)."""
    k = math.cos(math.radians(p[0]))

    def xy(q):
        return (math.radians(q[1] - p[1]) * k * EARTH_R, math.radians(q[0] - p[0]) * EARTH_R)

    ax, ay = xy(a)
    bx, by = xy(b)
    dx, dy = bx - ax, by - ay
    t = 0.0 if dx == dy == 0 else max(0.0, min(1.0, -(ax * dx + ay * dy) / (dx * dx + dy * dy)))
    return math.hypot(ax + t * dx, ay + t * dy)


def cells_for_bbox(bbox, res: int) -> list[str]:
    s, w, n, e = bbox
    poly = h3.LatLngPoly([(s, w), (s, e), (n, e), (n, w)])
    return sorted(h3.polygon_to_cells(poly, res))


def aggregate(city: str, bbox, res: int, pois: dict, roads: dict) -> pd.DataFrame:
    """Aggregate raw Overpass JSON (pois, roads) into one row per H3 cell of the bbox."""
    cells = cells_for_bbox(bbox, res)
    idx = {c: i for i, c in enumerate(cells)}
    cols = ["poi_retail", "poi_office", "poi_restaurant", "poi_parking"]
    counts = {c: [0.0] * len(cells) for c in cols}
    road_m = [0.0] * len(cells)
    for el in pois.get("elements", []):
        kind, pt = classify_poi(el.get("tags", {})), _point(el)
        if kind and pt:
            i = idx.get(h3.latlng_to_cell(pt[0], pt[1], res))
            if i is not None:
                counts[kind][i] += 1.0
    main_segments = []
    for el in roads.get("elements", []):
        geom = [(g["lat"], g["lon"]) for g in el.get("geometry", [])]
        is_main = el.get("tags", {}).get("highway") in MAIN_ROADS
        for a, b in zip(geom, geom[1:]):
            mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            i = idx.get(h3.latlng_to_cell(mid[0], mid[1], res))
            if i is not None:  # a segment counts fully toward the cell holding its midpoint
                road_m[i] += _haversine_m(a, b)
            if is_main:
                main_segments.append((a, b))
    rows = []
    for i, cell in enumerate(cells):
        centre = h3.cell_to_latlng(cell)
        dist = min((_point_segment_m(centre, a, b) for a, b in main_segments), default=NO_MAIN_ROAD_M)
        rows.append({"h3_id": cell, "city": city, **{c: counts[c][i] for c in cols},
                     "road_density": road_m[i] / 1000.0 / h3.cell_area(cell, "km^2"),
                     "dist_main_road_m": float(min(dist, NO_MAIN_ROAD_M))})
    return pd.DataFrame(rows)


def fetch(city: str, bbox, res: int, client: Client | None = None, cache_dir: Path | None = None) -> pd.DataFrame:
    """Download (or read from the raw cache) both Overpass answers and aggregate them.

    `client` defaults to the module-level `http_client`, looked up at call time so patches apply.
    """
    client = client or http_client
    raw = {}
    for name, query in (("pois", poi_query(bbox)), ("roads", road_query(bbox))):
        path = cache_dir / f"{city}_{name}.json" if cache_dir else None
        if path and path.exists():
            raw[name] = json.loads(path.read_text())
            continue
        raw[name] = client(OVERPASS_URL, query)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(raw[name]))
    return aggregate(city, bbox, res, raw["pois"], raw["roads"])


def check_contract(df: pd.DataFrame) -> pd.DataFrame:
    """Validate against the `cells` contract; columns owned by other fetchers get neutral placeholders."""
    from gridsight.contracts.schemas import validate
    full = df.assign(population=0.0, existing_chargers=0, existing_power_kw=0.0, label_kwh=float("nan"))
    validate("cells", full)
    return df


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--config", default="configs/default.yaml", type=Path)
    ap.add_argument("--cache-dir", default=Path("data/raw/osm"), type=Path)
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text())
    df = check_contract(fetch(cfg["city"], cfg["bbox"], cfg["h3_resolution"], cache_dir=a.cache_dir))
    a.out.mkdir(parents=True, exist_ok=True)
    target = a.out / OUT_NAME
    df.to_parquet(target, index=False)
    print(f"osm_poi_roads: {len(df)} rows, sha256 {hashlib.sha256(target.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
