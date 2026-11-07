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

- **Distribution grid.** PPC grid topology is not public. Transformers are synthetic: one per H3 res-7 parent of
  the candidate cells, rated 250/400/630 kVA by a fixed rule, with synthetic residential/commercial/mixed base-load
  profiles (`gridsight/grid/profiles.py`, `gridsight/agent/real_data.py`).
- **Bucharest charging sessions.** No public Romanian session data exists. The operations hub replays a real Palo
  Alto site, shifted by whole weeks plus the time-zone difference so weekday and local hour match the run date.
- **Site demand per cell** is a transparent heuristic anchored on real Palo Alto site energy, not a trained model
  (`gridsight/planning/heuristic_demand.py`; Model B fallback, see README).
- **Synthetic generator** (`gridsight/synthetic/`) produces small valid versions of every dataset for tests and CI.

## Financial assumptions and planning limits (GRI-52)

The values live in `configs/default.yaml` (`financial:` and `planning:`); this table records where each comes
from. Retrieval date for every URL: 2026-11-07. **Merging the GRI-52 PR means the user approves these values.**
OPCOM prices were not fetched for this run, so energy cost uses the code fallback (EUR 0.25/kWh, an assumption).

| Parameter | Value | Source | Status |
|---|---|---|---|
| `tariff_eur_per_kwh` (DC chargers) | 0.43 | Romania fast-charging tariff of EUR 0.43/kWh as shown in the Tesla app, in an analysis by Smart Energy Association president D. Chisalita, reported by [AGERPRES, 2026-02-20](https://agerpres.ro/english/2026/02/20/romania-among-europe-s-most-expensive-markets-for-fast-ev-charging-smart-energy-association-presiden--1530274). Consistent with DC range of 1.74 to 2.55 lei/kWh in [Capital.ro, 2026-03-16](https://www.capital.ro/cat-costa-sa-iti-incarci-masina-electrica-in-2026-tarifele-la-statiile-publice-pot-fi-chiar-de-doua-ori-mai-mari-decat-acasa.html) | sourced (national, one operator app; not Bucharest-specific). Gross price, VAT not removed |
| `charger_types.AC22.tariff_eur_per_kwh` | 0.30 | Public AC about 1.5 lei/kWh ([Capital.ro, 2026-03-16](https://www.capital.ro/cat-costa-sa-iti-incarci-masina-electrica-in-2026-tarifele-la-statiile-publice-pot-fi-chiar-de-doua-ori-mai-mari-decat-acasa.html)), converted at an assumed 5.0 lei/EUR | sourced in lei; the FX rate is an assumption |
| `charger_types.*.capex_eur` AC22 6,500 / DC50 40,000 / DC150 100,000 | installed cost (hardware + installation) | Midpoints of ranges in [euenergy.live, 2026-04-29](https://euenergy.live/articles/ev-charging-stations-cost): 22 kW AC workplace EUR 4,000 to 9,000; 50 kW DC entry EUR 25,000 to 55,000; 150 kW DC mid EUR 60,000 to 140,000 | secondary source: the page is a commercial guide whose figures appear to be its own estimates, not a Romanian price list. No Romanian vendor quote found. Treat as assumption-grade |
| `discount_rate` | 0.08 (unchanged) | Lower bound check: National Bank of Romania policy rate 6.5%, unchanged at the 2026-10-08 meeting ([Trading Economics](https://tradingeconomics.com/romania/interest-rate)) | assumption (project WACC, no source found) |
| `horizon_years` | 10 (unchanged) | none | assumption |
| `ev_growth_multiplier_per_year` | 1.2 (unchanged) | Context only: Romania BEV registrations 9,712 (2024) to 8,833 (2025), PHEV 6,338 to 10,079 ([EAFO, 2026-02-11](https://alternative-fuels-observatory.ec.europa.eu/general-information/news/romania-bevs-continued-struggle-while-phevs-grew-2025)). No fleet growth figure found | assumption |
| `planning.budget_eur` | 100,000 (unchanged) | none | assumption |
| `planning.max_sites` | 3 (unchanged) | none | assumption |
| `planning.min_site_distance_m` | 600 (unchanged) | none | assumption |
