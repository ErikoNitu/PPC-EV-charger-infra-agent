"""D4: public EV charging stations for Bucharest and the training cities (OpenChargeMap + OpenStreetMap).

Sources:
- OpenChargeMap API v3, base https://api.openchargemap.io/v3, endpoint /poi (documented in the
  Open Charge Map API reference). The API key is read from the environment variable OPENCHARGEMAP_KEY
  and sent in the X-API-Key header, never in the URL. Without the key this source is skipped cleanly.
  Licence: CC BY 4.0 for user-contributed data (https://openchargemap.org/site/about/terms), attribution
  visible to the end user; third-party provider data carries its own terms.
- OpenStreetMap via the Overpass API (https://overpass-api.de/api/interpreter), (c) OpenStreetMap
  contributors, licence ODbL 1.0 (https://www.openstreetmap.org/copyright).
Records: data/manifest.yaml.

Output (`--out DIR/stations.parquet`): station_id, city, lat, lon, max_power_kw, n_connectors, operator,
source, power_source. Stations inside the city bbox only. When an OSM charger lies within DEDUP_RADIUS_M of an
OpenChargeMap station, the OSM copy is dropped (OpenChargeMap wins). `n_connectors` falls back to 1 when no
connector count is tagged.

`max_power_kw` is never 0 for a real charger (an unknown power used to be written as 0.0, which made the
planner see no competition). `power_source` records how it was obtained, in this order:
- `tagged`: a stated power (OSM `socket:*:output` or `charging_station:output`; OpenChargeMap PowerKW).
- `imputed-socket`: OSM `socket:<type>` tags without an output; the highest TYPICAL_SOCKET_KW of the types present.
- `default-per-connector`: nothing usable; DEFAULT_CONNECTOR_KW.
TYPICAL_SOCKET_KW and DEFAULT_CONNECTOR_KW are team assumptions, not sourced figures. `power_source` is an extra
column outside the `stations` contract (the validator accepts extra columns).

The HTTP clients are injectable so the tests run on fixtures without network.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

import pandas as pd
import yaml

from gridsight.data._http import build_url
from gridsight.data.fetch_osm_poi_roads import _haversine_m

OCM_URL = "https://api.openchargemap.io/v3/poi"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
OCM_KEY_ENV = "OPENCHARGEMAP_KEY"
USER_AGENT = "gridsight-hackathon/0.1 (data-fetch workflow)"
OUT_NAME = "stations.parquet"
OCM_MAX_RESULTS = 5000
DEDUP_RADIUS_M = 30.0
COLUMNS = ["station_id", "city", "lat", "lon", "max_power_kw", "n_connectors", "operator", "source",
           "power_source"]

# ASSUMPTION (not a sourced figure): typical rated power per socket type, used only when OSM names the
# socket types but states no output. Deliberately round numbers for common Romanian public chargers.
TYPICAL_SOCKET_KW = {"type2": 22.0, "type2_cable": 22.0, "type2_combo": 50.0, "chademo": 50.0,
                     "type1_combo": 50.0, "tesla_supercharger": 120.0, "tesla_supercharger_ccs": 120.0}
# ASSUMPTION: per-connector power when nothing is tagged at all (a mid AC charger).
DEFAULT_CONNECTOR_KW = 11.0

OcmClient = Callable[[dict, str], list]  # (params, api_key) -> list of POI dicts
OverpassClient = Callable[[str], dict]  # (overpass query) -> Overpass JSON

_POWER = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(kw|w)?\s*$", re.IGNORECASE)
_SOCKET_COUNT = re.compile(r"socket:[a-z0-9_]+")


def ocm_params(bbox) -> dict:
    """Query parameters for /poi. The boundingbox corners are top-left and bottom-right, (lat,lon)."""
    s, w, n, e = bbox
    return {"output": "json", "compact": "true", "verbose": "false",
            "maxresults": str(OCM_MAX_RESULTS), "boundingbox": f"({n},{w}),({s},{e})"}


def osm_query(bbox) -> str:
    s, w, n, e = bbox
    return (f'[out:json][timeout:180];(node["amenity"="charging_station"]({s},{w},{n},{e});'
            f'way["amenity"="charging_station"]({s},{w},{n},{e}););out center tags;')


def _inside(bbox, lat: float, lon: float) -> bool:
    s, w, n, e = bbox
    return s <= lat <= n and w <= lon <= e


def parse_power_kw(text) -> float | None:
    """'22 kW' -> 22.0, '50000 W' -> 50.0, '22' -> 22.0 (a bare number above 1000 is read as watts)."""
    m = _POWER.match(str(text))
    if not m:
        return None
    value, unit = float(m.group(1)), (m.group(2) or "").lower()
    if unit == "w" or (unit == "" and value > 1000):
        return value / 1000.0
    return value


def parse_ocm(pois: list, city: str, bbox) -> list[dict]:
    """Map OpenChargeMap POIs to station rows. Connection Quantity defaults to 1 when not given."""
    rows = []
    for poi in pois:
        info = poi.get("AddressInfo") or {}
        lat, lon = info.get("Latitude"), info.get("Longitude")
        if lat is None or lon is None or not _inside(bbox, lat, lon):
            continue
        conns = poi.get("Connections") or []
        n_conn = sum(int(c.get("Quantity") or 1) for c in conns) if conns else 1
        power = max((float(c.get("PowerKW") or 0.0) for c in conns), default=0.0)
        power, how = (power, "tagged") if power > 0 else (DEFAULT_CONNECTOR_KW, "default-per-connector")
        operator = (poi.get("OperatorInfo") or {}).get("Title") or None
        rows.append({"station_id": f"ocm:{poi['ID']}", "city": city, "lat": float(lat), "lon": float(lon),
                     "max_power_kw": power, "n_connectors": max(n_conn, 1), "operator": operator,
                     "source": "openchargemap", "power_source": how})
    return rows


def _osm_connectors(tags: dict) -> int:
    cap = str(tags.get("capacity", "")).strip()
    if cap.isdigit() and int(cap) > 0:
        return int(cap)
    counts = [int(v) for k, v in tags.items()
              if _SOCKET_COUNT.fullmatch(k) and str(v).strip().isdigit()]
    return max(sum(counts), 1)


def _osm_power_kw(tags: dict) -> tuple[float, str]:
    """(max power kW per connector, power_source). Never 0: see the module docstring for the order."""
    keys = [k for k in tags if k.startswith("socket:") and k.endswith(":output")] + ["charging_station:output"]
    vals = [parse_power_kw(tags[k]) for k in keys if k in tags]
    vals = [v for v in vals if v]
    if vals:
        return max(vals), "tagged"
    types = [k.split(":")[1] for k in tags if _SOCKET_COUNT.fullmatch(k) and str(tags[k]).strip() != "no"]
    typical = [TYPICAL_SOCKET_KW[t] for t in types if t in TYPICAL_SOCKET_KW]
    if typical:
        return max(typical), "imputed-socket"
    return DEFAULT_CONNECTOR_KW, "default-per-connector"


def parse_osm(elements: list, city: str, bbox) -> list[dict]:
    rows = []
    for el in elements:
        tags = el.get("tags", {})
        if tags.get("amenity") != "charging_station":
            continue
        if "lat" in el:
            lat, lon = el["lat"], el["lon"]
        elif "center" in el:
            lat, lon = el["center"]["lat"], el["center"]["lon"]
        else:
            continue
        if not _inside(bbox, lat, lon):
            continue
        power, how = _osm_power_kw(tags)
        rows.append({"station_id": f"osm:{el['type']}/{el['id']}", "city": city, "lat": float(lat),
                     "lon": float(lon), "max_power_kw": power,
                     "n_connectors": _osm_connectors(tags), "operator": tags.get("operator") or None,
                     "source": "openstreetmap", "power_source": how})
    return rows


def drop_duplicates(osm_rows: list[dict], ocm_rows: list[dict], radius_m: float = DEDUP_RADIUS_M) -> list[dict]:
    """Keep every OpenChargeMap row; drop an OSM row that sits within radius_m of one of them."""
    kept = []
    for r in osm_rows:
        here = (r["lat"], r["lon"])
        if all(_haversine_m(here, (o["lat"], o["lon"])) > radius_m for o in ocm_rows):
            kept.append(r)
    return kept


def to_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=COLUMNS)
    return df.astype({"station_id": "object", "city": "object", "lat": "float64", "lon": "float64",
                      "max_power_kw": "float64", "n_connectors": "int64", "source": "object",
                      "power_source": "object"})


def _cached(cache_dir: Path | None, name: str, produce: Callable[[], object]):
    if cache_dir is None:
        return produce()
    path = cache_dir / name
    if path.exists():
        return json.loads(path.read_text())
    data = produce()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return data


def http_ocm(params: dict, api_key: str) -> list:
    """GET the documented /poi endpoint. The key travels in the X-API-Key header."""
    req = urllib.request.Request(build_url(OCM_URL, params),
                                 headers={"User-Agent": USER_AGENT, "X-API-Key": api_key,
                                          "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:  # noqa: S310 (fixed https endpoint)
        return json.load(r)


def http_overpass(query: str) -> dict:
    req = urllib.request.Request(OVERPASS_URL, data=("data=" + urllib.parse.quote(query)).encode(),
                                 headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=300) as r:  # noqa: S310 (fixed https endpoint)
        return json.load(r)


def fetch(city: str, bbox, *, api_key: str | None, ocm_client: OcmClient | None = None,
          overpass: OverpassClient | None = None, cache_dir: Path | None = None) -> pd.DataFrame:
    """Stations for one city. OpenChargeMap is skipped when api_key is empty.

    The clients are looked up at call time, not bound as defaults, so a patched `http_ocm` or
    `http_overpass` (tests, or a caller swapping transports) is the one actually used.
    """
    ocm_client = ocm_client or http_ocm
    overpass = overpass or http_overpass
    ocm_rows: list[dict] = []
    if api_key:
        def ocm_produce():
            raw = ocm_client(ocm_params(bbox), api_key)
            if len(raw) >= OCM_MAX_RESULTS:
                raise ValueError(f"OpenChargeMap returned the {OCM_MAX_RESULTS} result cap for {city}; "
                                 "the answer is truncated and paging is not implemented")
            return raw
        ocm_rows = parse_ocm(_cached(cache_dir, f"{city}_ocm.json", ocm_produce), city, bbox)
    raw_osm = _cached(cache_dir, f"{city}_osm.json", lambda: overpass(osm_query(bbox)))
    osm_rows = drop_duplicates(parse_osm(raw_osm.get("elements", []), city, bbox), ocm_rows)
    return to_frame(ocm_rows + osm_rows)


def check_contract(df: pd.DataFrame) -> pd.DataFrame:
    from gridsight.contracts.schemas import validate
    return validate("stations", df)


def cities_from_config(cfg: dict) -> list[tuple[str, list]]:
    """Bucharest plus any `cities` list in the config (the config split is not edited by this module)."""
    if cfg.get("cities"):
        return [(c["city"], c["bbox"]) for c in cfg["cities"]]
    return [(cfg["city"], cfg["bbox"])]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--config", default="configs/default.yaml", type=Path)
    ap.add_argument("--cache-dir", default=Path("data/raw/stations"), type=Path)
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text())
    api_key = os.environ.get(OCM_KEY_ENV, "").strip()
    if not api_key:
        print(f"stations: {OCM_KEY_ENV} not set, OpenChargeMap skipped (OSM only)", file=sys.stderr)
    frames = [fetch(city, bbox, api_key=api_key or None, cache_dir=a.cache_dir)
              for city, bbox in cities_from_config(cfg)]
    df = check_contract(pd.concat(frames, ignore_index=True) if frames else to_frame([]))
    a.out.mkdir(parents=True, exist_ok=True)
    target = a.out / OUT_NAME
    df.to_parquet(target, index=False)
    print(f"stations: {len(df)} rows, sha256 {hashlib.sha256(target.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
