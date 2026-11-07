# Data sources

Every external source, its licence and what is synthetic. The machine-readable record (URLs, retrieval
dates, row counts, checksums) is [data/manifest.yaml](data/manifest.yaml); this page summarises it.
Downloaded data never goes into git (`data/` is ignored except the manifest and small test samples).

## Used by the pipeline

| Data | Source | Licence | Status | Fetcher |
|---|---|---|---|---|
| EV charging sessions (training data for Model A, replayed at the hub) | [City of Palo Alto open data](https://data.paloalto.gov/datasets/194693/electric-vehicle-charging-station-usage-july-2011-dec-2020/), 259k sessions 2011–2020 | Portal-wide ODC PDDL (public domain); no dataset-specific licence stated, **needs human confirmation** | verified | `gridsight/data/fetch_palo_alto.py` |
| Charging stations, Bucharest | [OpenChargeMap](https://openchargemap.org) `/poi` + `/referencedata` (95 stations, retrieved 2026-11-07); de-duplicated against OSM (30 m and compatible operator; 21 duplicates) | CC BY 4.0 for user data; third-party provider records carry their own terms (here CC0 by data sharing agreement), **needs human confirmation** (GRI-54) | verified | `gridsight/data/fetch_stations.py` |
| Charging stations, Bucharest | [OpenStreetMap](https://www.openstreetmap.org) via Overpass (`amenity=charging_station`) | ODbL 1.0, © OpenStreetMap contributors | verified | `gridsight/data/fetch_stations.py` |
| Station power imputation | OSM often has no power tag. The stations table never stores 0 kW for a charger: a stated power is `tagged`; socket types without output are `imputed-socket` (typical kW per type); otherwise `default-per-connector` (11 kW). The per-type values and the default are **assumptions, not sourced figures**; the `power_source` column records which applied. OpenChargeMap power takes priority over OSM for matched stations (192 stations, 59% with a stated power). | n/a (derived) | assumption | `gridsight/data/fetch_stations.py` |
| POIs and roads per H3 cell | OpenStreetMap via Overpass | ODbL 1.0, © OpenStreetMap contributors | verified | `gridsight/data/fetch_osm_poi_roads.py` |
| Neighbourhood / sector name per H3 cell (GRI-66) | OpenStreetMap via Overpass: nearest named `place=suburb\|neighbourhood\|quarter` centre within 2.5 km of the cell centre, plus the containing `boundary=administrative` relation named `Sector ...`. Names are OSM labels (some are residential developments), cells with neither stay unnamed and the UI shows the H3 label. Side table outside the contracts. | ODbL 1.0, © OpenStreetMap contributors | verified | `gridsight/data/fetch_osm_places.py` |
| Substations and transformers, Bucharest (GRI-58) | [OpenStreetMap](https://www.openstreetmap.org) via Overpass (`power=substation`, `power=transformer`), retrieved 2026-11-07; 240 elements, 184 after dropping heat-exchanger/transmission/generation/transition substations. **Positions only**: no ratings, topology or (mostly) voltage. | ODbL 1.0, © OpenStreetMap contributors | verified | `gridsight/data/fetch_grid_osm.py` |
| Population per H3 cell | [GHSL GHS-POP R2023A](https://human-settlement.emergency.copernicus.eu/ghs_pop2023.php), JRC (AWS open data bucket) | CC BY 4.0 | verified (remote window read matches the full checksum-verified run) | `gridsight/data/fetch_population_ghsl.py` |
| Weather (Palo Alto and Bucharest) | [Open-Meteo historical API](https://open-meteo.com/en/docs/historical-weather-api) | CC BY 4.0, attribution required | verified | `gridsight/data/weather.py` via `fetch_palo_alto.py` / `fetch_city_series.py` |
| Solar PV profile, Bucharest | [PVGIS 5.3](https://re.jrc.ec.europa.eu/), EU JRC | Commission reuse policy; "PVGIS © European Union"; exact licence string **needs human confirmation** | verified | `gridsight/data/pvgis.py` via `fetch_city_series.py` |
| Day-ahead electricity prices, Romania | [OPCOM PZU](https://www.opcom.ro) | OPCOM disclaimer: non-commercial, internal use, cite OPCOM, **no public redistribution** | fetched locally only (`--with-opcom`), never in public releases | `gridsight/data/prices.py` via `fetch_city_series.py` |
| Public holidays | [`holidays`](https://pypi.org/project/holidays/) Python package (US-CA, RO) | MIT | in use | `gridsight/features/calendar.py` |

## Not used yet

| Data | Why |
|---|---|
| ACN-Data sessions (Caltech/JPL) | Needs a free API token (`ACN_DATA_TOKEN`); licence not stated, asks to cite the paper. Fetcher ready: `fetch_acn_data.py`. |
| ENTSO-E day-ahead prices | Needs `ENTSOE_API_TOKEN`; endpoint not yet verified. OPCOM is used instead. |
| Boulder, Dundee sessions | No verified download endpoint (Boulder) or no licence (Dundee). |

## Synthetic or transplanted (stated in every report)

- **Distribution grid: part real, part assumed** (GRI-58). PPC grid topology and ratings are not public.
  REAL: a transformer's position, where an OSM `power=transformer|substation` lies within 500 m of a candidate cell
  (10 of 21 transformers in the 2025-06-12 run). ASSUMED: every other position (one transformer per H3 res-7 parent
  of the candidate cells), every rating (250/400/630 kVA by a fixed rule on the res-7 parent id), the
  residential/commercial/mixed base-load profiles (`gridsight/grid/profiles.py`) and the cell-to-transformer mapping
  (nearest element, not the operator's topology). Rating sensitivity: `reports/investment.md`. Each grid row carries
  `transformer_source`, `rating_source` and `profile_source` in `grid_zones.csv`.
- **Bucharest charging sessions.** No public Romanian session data exists. The operations hub replays a real Palo
  Alto site, shifted by whole weeks plus the time-zone difference so weekday and local hour match the run date.
- **Site demand per cell** is a transparent heuristic anchored on real Palo Alto site energy, not a trained model
  (`gridsight/planning/heuristic_demand.py`; Model B fallback, see README).
- **Synthetic generator** (`gridsight/synthetic/`) produces small valid versions of every dataset for tests and CI.
