"""Real-data inputs for the pipeline (GRI-49): `data/processed/` -> the dict `gridsight.run.run` consumes.

What is real and what is not (every run states this in its alerts and reports):
  REAL         Palo Alto charging history and sessions (City of Palo Alto open data), Palo Alto weather,
               Bucharest OPCOM day-ahead prices, PVGIS solar profile, OSM POIs/roads and charging
               stations, GHSL population (when fetched).
  TRANSPLANTED No public Romanian session data exists, so the operations hub replays a Palo Alto site.
               Its history is shifted by whole weeks plus the time-zone difference so that weekday and
               local wall-clock hour match the run date in Bucharest. The analogue day is the latest
               same-weekday date whose translated source window ends within the validation split.
               Model A is fit on train rows only; no held-out charging outcomes are loaded here.
  REAL/ASSUMED The distribution grid (GRI-58): transformer positions come from OSM power=transformer|substation
               where one lies within 500 m of a candidate cell (REAL); other cells get one transformer per
               H3 res-7 parent (ASSUMED). Ratings (250/400/630 kVA by a fixed rule), base-load profiles and the
               cell-to-transformer mapping are ASSUMED always (PPC grid data is not public).
  HEURISTIC    Site demand per cell (gridsight.planning.heuristic_demand), the approved Model B fallback.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h3
import numpy as np
import pandas as pd

from gridsight.contracts.config import load_config
from gridsight.contracts.schemas import validate
from gridsight.data.fetch_osm_places import name_map
from gridsight.grid.osm_zones import MAX_MATCH_M, match_cells
from gridsight.planning.heuristic_demand import anchor_kwh, build_cells

SOURCE_TZ = "America/Los_Angeles"
CITY_TZ = "Europe/Bucharest"
HUB_SITE = "pa_445_bryant_st"     # busiest Palo Alto site in the window (about 6.5 kWh/h on average)
HUB_CHARGER_KW = 6.6              # Level 2 ports in the Palo Alto data (ChargePoint CT4000 family)
CITY_CENTRE = {"bucharest": (44.4268, 26.1025)}
N_CANDIDATES = 30                 # top cells by heuristic demand that get a full grid-checked assessment
TRANSFORMER_RES = 7               # one synthetic transformer per H3 res-7 parent (about 5 km2)
RATINGS_KVA = (250.0, 400.0, 630.0)
HUB_DEMO_KVA = 80.0               # SYNTHETIC demo-sized hub transformer (GRI-55): a real Palo Alto day never loads the
                                  # 250-630 kVA catalog ratings past ~65%, so the hub's own rating is shrunk to make the grid bind
INACTIVE_DAYS = 30                # a site with no rows this long before the run date is treated as closed
DEFAULT_PRICE_EUR_MWH = 110.0    # used only when no price file covers the run date (flagged)


@dataclass
class OpsCase:
    hub_site: str
    hub_cell: str
    transformer_id: str
    analogue_date: pd.Timestamp
    offset: pd.Timedelta
    sessions: pd.DataFrame        # sessions connecting during the run day, shifted to Bucharest time
    charger_kw: float = HUB_CHARGER_KW
    transformer_kva: float | None = None   # SYNTHETIC override of the hub transformer rating (ops only); None = zone rule


def analogue_day(target: pd.Timestamp, latest: pd.Timestamp) -> pd.Timestamp:
    """Latest date <= `latest` that is a whole number of weeks before `target` (same weekday)."""
    weeks = int(np.ceil((target - latest).days / 7)) if target > latest else 0
    return target - pd.Timedelta(weeks=weeks)


def shift_offset(target: pd.Timestamp, analogue: pd.Timestamp) -> pd.Timedelta:
    """UTC offset mapping source local wall time on `analogue` to city local wall time on `target`."""
    src = pd.Timestamp(analogue.date()).tz_localize(SOURCE_TZ).tz_convert("UTC")
    dst = pd.Timestamp(target.date()).tz_localize(CITY_TZ).tz_convert("UTC")
    return dst - src


def _read(path: Path, *, filters=None) -> pd.DataFrame | None:
    return pd.read_parquet(path, filters=filters) if path.exists() else None


def rating_for(parent_cell: str) -> float:
    """ASSUMED rating rule: 250, 400 or 630 kVA picked by the hex id of the res-7 parent (OSM has no ratings)."""
    return RATINGS_KVA[int(parent_cell, 16) % len(RATINGS_KVA)]


def grid_zones_for(cells: pd.DataFrame, osm: pd.DataFrame | None = None) -> pd.DataFrame:
    """Zones: transformer position REAL where an OSM element is near the cell, else the ASSUMED res-7 parent rule.

    Extra columns (outside the contract): transformer_source (`osm`|`assumed`), trafo_lat/trafo_lon (the element,
    or the parent cell centre when assumed), rating_source and profile_source (always `assumed`).
    """
    parent = cells.h3_id.map(lambda c: h3.cell_to_parent(c, TRANSFORMER_RES))
    ll = pd.DataFrame([h3.cell_to_latlng(c) for c in cells.h3_id], columns=["lat", "lon"])
    m = (match_cells(ll.assign(h3_id=cells.h3_id.to_numpy()), osm) if osm is not None
         else pd.DataFrame(columns=["h3_id", "osm_id", "trafo_lat", "trafo_lon"])).set_index("h3_id")
    tid, kva, src, pos = [], [], [], []
    for cell, par in zip(cells.h3_id, parent):
        if cell in m.index:
            r = m.loc[cell]
            el_parent = h3.latlng_to_cell(r.trafo_lat, r.trafo_lon, TRANSFORMER_RES)
            tid.append("T_osm_" + r.osm_id.replace("/", ""))
            kva.append(rating_for(el_parent))
            src.append("osm")
            pos.append((r.trafo_lat, r.trafo_lon))
        else:
            tid.append("T_" + par[:9])
            kva.append(rating_for(par))
            src.append("assumed")
            pos.append(h3.cell_to_latlng(par))
    commercial = (cells.poi_office + cells.poi_retail) > (cells.poi_office + cells.poi_retail).median()
    zones = pd.DataFrame({"h3_id": cells.h3_id, "transformer_id": tid, "rated_kva": kva,
                          "_commercial": commercial.to_numpy()})
    share = zones.groupby("transformer_id")._commercial.transform("mean")
    zones["base_load_profile_id"] = np.where(share > 0.5, "synthetic_commercial",
                                             np.where(share > 0.0, "synthetic_mixed", "synthetic_residential"))
    zones = zones.drop(columns="_commercial")
    zones["transformer_source"] = src
    zones["trafo_lat"], zones["trafo_lon"] = [p[0] for p in pos], [p[1] for p in pos]
    zones["rating_source"] = zones["profile_source"] = "assumed"
    # one rating per transformer (cells sharing an OSM element can sit in different res-7 parents)
    zones["rated_kva"] = zones.groupby("transformer_id").rated_kva.transform("first")
    return validate("grid_zones", zones.reset_index(drop=True))


def grid_provenance(zones: pd.DataFrame) -> str:
    """One line for reports and the dashboard: which grid elements are real and which are assumed."""
    t = zones.drop_duplicates("transformer_id")
    n_osm = int((t.transformer_source == "osm").sum())
    return (f"grid: {len(t)} transformers over {len(zones)} candidate cells. REAL: {n_osm} transformer positions from "
            f"OpenStreetMap (power=transformer|substation, within {MAX_MATCH_M:.0f} m of the cell). ASSUMED: "
            f"{len(t) - n_osm} positions (H3 res-7 parent rule), every rating ({RATINGS_KVA[0]:.0f}/{RATINGS_KVA[1]:.0f}/"
            f"{RATINGS_KVA[2]:.0f} kVA by a fixed rule), every base-load profile, and the cell-to-transformer mapping")


def _prices(px: pd.DataFrame | None, ts: pd.DatetimeIndex, notes: list[str]) -> pd.DataFrame:
    lo, hi = ts[0] - pd.Timedelta(hours=1), ts[-1] + pd.Timedelta(hours=12)
    if px is not None:
        win = px[(px.ts >= lo) & (px.ts <= hi)]
        if len(win) >= 24:
            return validate("prices", win.reset_index(drop=True))
    notes.append(f"prices: no OPCOM prices cover {ts[0].date()}; flat {DEFAULT_PRICE_EUR_MWH} EUR/MWh used")
    grid = pd.date_range(lo.floor("h"), hi.ceil("h"), freq="h")
    return validate("prices", pd.DataFrame({"ts": grid, "eur_per_mwh": DEFAULT_PRICE_EUR_MWH}))


def _pv(pv: pd.DataFrame | None, ts: pd.DatetimeIndex) -> pd.DataFrame | None:
    """Map the PVGIS reference year onto the run date by calendar day (same month/day/hour)."""
    if pv is None or pv.empty:
        return None
    years = ts[0].year - pv.ts.dt.year.iloc[0]
    moved = pv.assign(ts=pv.ts + pd.DateOffset(years=years))
    return validate("pv_profile", moved[(moved.ts >= ts[0] - pd.Timedelta(hours=1))
                                         & (moved.ts <= ts[-1] + pd.Timedelta(hours=12))].reset_index(drop=True))


def load_real_inputs(processed: str | Path, date: str, city: str = "bucharest",
                     config: dict | None = None) -> dict:
    """Assemble pipeline inputs for one run date. Raises FileNotFoundError when core files are missing."""
    cfg = config or load_config()
    d = Path(processed)
    need = [d / "palo_alto" / "site_hourly.parquet", d / "sessions_palo_alto.parquet", d / "osm_poi_roads.parquet"]
    missing = [str(p) for p in need if not p.exists()]
    if missing:
        raise FileNotFoundError(f"real data missing: {missing}. Run `make data FETCH=1` (see docs/data-release.md)")
    notes: list[str] = []
    hour = pd.Timestamp(date, tz="UTC")
    ts = pd.date_range(hour, periods=24, freq="h")

    # --- transplant Palo Alto history to the run date ---------------------------------------
    latest = pd.Timestamp(cfg["splits"]["val"][1], tz="UTC")
    validation_stop = latest.normalize() + pd.Timedelta(days=1)
    analogue = analogue_day(hour, latest)
    offset = shift_offset(hour, analogue)
    raw_issue = hour - offset
    original_analogue = analogue
    # A midnight-UTC run is translated by the local-time-zone difference. Its
    # actual source window can therefore extend into the next UTC calendar day,
    # even when analogue_day itself is on the last validation date.
    while raw_issue + pd.Timedelta(days=1) > validation_stop:
        analogue -= pd.Timedelta(weeks=1)
        offset = shift_offset(hour, analogue)
        raw_issue = hour - offset
    if analogue != original_analogue:
        notes.append(f"source boundary: analogue moved from {original_analogue.date()} to {analogue.date()} "
                     "to keep the whole translated run day inside training/validation data")
    # Apply row predicates before Arrow materializes pandas frames: filtering a
    # full history afterward would already read the forbidden held-out partition.
    sh = pd.read_parquet(need[0], filters=[("ts", "<", raw_issue)])
    sh = sh.assign(ts=sh.ts + offset)
    sh = sh[sh.ts < hour].reset_index(drop=True)
    last = sh.groupby("site_id").ts.max()
    closed = sorted(last[last < hour - pd.Timedelta(days=INACTIVE_DAYS)].index)
    if closed:
        sh = sh[~sh.site_id.isin(closed)].reset_index(drop=True)
        notes.append(f"inactive sites dropped (no data in the {INACTIVE_DAYS} days before the run): {', '.join(closed)}")
    weather_stop = min(raw_issue + pd.Timedelta(days=2), validation_stop)
    wx = _read(d / "palo_alto" / "weather.parquet", filters=[("ts", "<", weather_stop)])
    if wx is not None:
        wx = wx.assign(ts=wx.ts + offset)
        wx = wx[wx.ts < hour + pd.Timedelta(days=2)].reset_index(drop=True)
    day = pd.read_parquet(need[1], filters=[("site_id", "==", HUB_SITE), ("connect_ts", ">=", raw_issue),
                                          ("connect_ts", "<", raw_issue + pd.Timedelta(days=1)),
                                          ("disconnect_ts", "<", validation_stop)])
    day = day.assign(connect_ts=day.connect_ts + offset, disconnect_ts=day.disconnect_ts + offset).reset_index(drop=True)
    notes.append(f"source boundary: session outcomes must end before {validation_stop.isoformat()}; "
                 "sessions crossing that cutoff are excluded before loading")
    notes.append(f"transplanted: hub replays Palo Alto site {HUB_SITE} on {analogue.date()} "
                 f"({len(day)} sessions), shifted by {offset} to {hour.date()} Bucharest time")

    # --- Bucharest planning inputs ----------------------------------------------------------
    stations = _read(d / "stations.parquet")
    pop = _read(d / "ghsl_population.parquet")
    if pop is None:
        notes.append("population: ghsl_population.parquet not found; population weight is 0 in the site heuristic")
    cells_all = build_cells(pd.read_parquet(need[2]), stations, pop, int(cfg["h3_resolution"]), anchor_kwh(sh))
    centre = h3.latlng_to_cell(*CITY_CENTRE.get(city, CITY_CENTRE["bucharest"]), int(cfg["h3_resolution"]))
    top = cells_all.nlargest(N_CANDIDATES, "label_kwh")
    hub_cell = centre if centre in set(cells_all.h3_id) else top.h3_id.iloc[0]
    cand = pd.concat([top, cells_all[cells_all.h3_id == hub_cell]]).drop_duplicates("h3_id").reset_index(drop=True)
    osm = _read(d / "grid_osm.parquet")
    if osm is None:
        notes.append("grid: grid_osm.parquet not found (make data FETCH=1); all transformer positions are ASSUMED")
    zones = grid_zones_for(cand, osm)
    notes.append(grid_provenance(zones) + f" (top {N_CANDIDATES} of {len(cells_all)} cells by heuristic demand)")

    names = name_map(_read(d / "osm_places.parquet"))
    if not names:
        notes.append("neighbourhood names: osm_places.parquet not found or empty; cells keep their H3 label")
    ops = OpsCase(hub_site=HUB_SITE, hub_cell=hub_cell,
                  transformer_id=zones.set_index("h3_id").transformer_id[hub_cell],
                  analogue_date=analogue, offset=offset, sessions=day, transformer_kva=HUB_DEMO_KVA)
    notes.append(f"synthetic demo transformer: hub transformer {ops.transformer_id} is set to {HUB_DEMO_KVA:.0f} kVA "
                 f"for the operations stage only (zone rule: {zones.set_index('h3_id').rated_kva[hub_cell]:.0f} kVA)")
    return dict(site_hourly=sh, weather=wx, sessions=day, stations=stations, cells=cand, cells_all=cells_all, cell_names=names,
                grid_zones=zones, prices=_prices(_read(d / "prices_opcom.parquet"), ts, notes),
                pv_profile=_pv(_read(d / "pv_profile_bucharest.parquet"), ts), ops=ops, notes=notes)
