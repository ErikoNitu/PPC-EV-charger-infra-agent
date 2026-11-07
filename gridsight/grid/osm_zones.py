"""GRI-58: place grid transformers at real OpenStreetMap positions where coverage allows.

REAL      the position of a transformer / distribution substation (OSM `power=transformer|substation`).
ASSUMED   its rating (OSM has none; fixed rule in agent/real_data.py), the base-load profile, and which cells it
          serves (nearest element within MAX_MATCH_M, not the operator's topology, which is not public).
Cells with no OSM element within MAX_MATCH_M keep the assumed H3 res-7 rule.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from gridsight.data.fetch_osm_poi_roads import _haversine_m

MAX_MATCH_M = 500.0     # about one res-8 cell edge (0.46 km): the element lies in or next to the cell
# Not electrical distribution: district-heating substations, 110 kV+ transmission, generation, transition points.
EXCLUDED_SUBSTATION_TAGS = frozenset({"heat-exchanger", "transmission", "generation", "transition", "gas", "traction"})


def distribution_elements(osm: pd.DataFrame) -> pd.DataFrame:
    """Transformers and substations that can serve LV load (untagged `substation=*` is kept: a limitation)."""
    keep = ~osm.substation_tag.isin(EXCLUDED_SUBSTATION_TAGS)
    return osm[keep].reset_index(drop=True)


def match_cells(cells_latlng: pd.DataFrame, osm: pd.DataFrame, max_m: float = MAX_MATCH_M) -> pd.DataFrame:
    """For each row (h3_id, lat, lon) the nearest distribution element within max_m; unmatched rows are dropped."""
    el = distribution_elements(osm)
    if el.empty or cells_latlng.empty:
        return pd.DataFrame(columns=["h3_id", "osm_id", "trafo_lat", "trafo_lon", "dist_m"])
    rows = []
    for c in cells_latlng.itertuples():
        d = np.array([_haversine_m((c.lat, c.lon), (la, lo)) for la, lo in zip(el.lat, el.lon)])
        i = int(d.argmin())
        if d[i] <= max_m:
            rows.append({"h3_id": c.h3_id, "osm_id": el.osm_id[i], "trafo_lat": float(el.lat[i]),
                         "trafo_lon": float(el.lon[i]), "dist_m": float(d[i])})
    return pd.DataFrame(rows, columns=["h3_id", "osm_id", "trafo_lat", "trafo_lon", "dist_m"])
