"""Similar-station lookup: nearest neighbours of a (new) cell among cells that already host chargers."""
from __future__ import annotations

import numpy as np
import pandas as pd

CELL_FEATURES = ["population", "poi_retail", "poi_office", "poi_restaurant", "poi_parking", "road_density",
                 "dist_main_road_m"]


def similar_stations(cells: pd.DataFrame, h3_id: str, k: int = 3, features: list[str] | None = None) -> dict:
    """Return the k cells most similar to `h3_id` by z-scored `features` (Euclidean distance).

    The reference pool is cells with existing_chargers > 0 (all other cells if none has chargers),
    excluding the query cell. Deterministic: ties broken by h3_id.
    """
    feats = features or CELL_FEATURES
    if h3_id not in set(cells.h3_id):
        raise KeyError(f"unknown cell {h3_id}")
    mu, sd = cells[feats].mean(), cells[feats].std(ddof=0).replace(0, 1.0)
    z = (cells.set_index("h3_id")[feats] - mu) / sd
    pool = cells[(cells.existing_chargers > 0) & (cells.h3_id != h3_id)]
    if pool.empty:
        pool = cells[cells.h3_id != h3_id]
    q = z.loc[h3_id].to_numpy()
    dist = np.sqrt(((z.loc[pool.h3_id].to_numpy() - q) ** 2).sum(axis=1))
    order = pd.DataFrame({"h3_id": pool.h3_id.to_numpy(), "d": np.round(dist, 9)}).sort_values(["d", "h3_id"]).head(k)
    by_id = cells.set_index("h3_id")
    nbrs = []
    for r in order.itertuples():
        row = by_id.loc[r.h3_id]
        closest = (z.loc[r.h3_id] - z.loc[h3_id]).abs().sort_values(kind="stable").index[:2].tolist()
        nbrs.append({"h3_id": r.h3_id, "distance": round(float(r.d), 4),
                     "existing_chargers": int(row.existing_chargers),
                     "label_kwh": None if pd.isna(row.label_kwh) else round(float(row.label_kwh), 1),
                     "most_alike": closest})
    text = "No comparable cells." if not nbrs else (
        f"Most similar cells to {h3_id}: " + ", ".join(
            f"{n['h3_id']} ({n['existing_chargers']} chargers"
            + (f", {n['label_kwh']:.0f} kWh observed" if n["label_kwh"] is not None else "") + ")" for n in nbrs) + ".")
    return {"query": h3_id, "features": feats, "neighbours": nbrs, "text": text}
