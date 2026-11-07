# Data sources

Every external source, its licence and what is synthetic. The machine-readable record (URLs, retrieval
dates, row counts, checksums) is [data/manifest.yaml](data/manifest.yaml); this page summarises it.
Downloaded data never goes into git (`data/` is ignored except the manifest and small test samples).

## Used by the pipeline

| Data | Source | Licence | Status | Fetcher |
|---|---|---|---|---|
| EV charging sessions (training data for Model A, replayed at the hub) | [City of Palo Alto open data](https://data.paloalto.gov/datasets/194693/electric-vehicle-charging-station-usage-july-2011-dec-2020/), 259k sessions 2011–2020 | ODC PDDL v1.0 (public domain), shown on the dataset page. Use and redistribution allowed; no attribution needed | cleared (GRI-54) | `gridsight/data/fetch_palo_alto.py` |
| Charging stations, Bucharest | [OpenChargeMap](https://openchargemap.org) `/poi` + `/referencedata` (95 stations, retrieved 2026-11-07); de-duplicated against OSM (30 m and compatible operator; 21 duplicates) | CC BY 4.0 for user data; third-party provider records carry their own terms (here CC0 by data sharing agreement), cleared with attribution, credit Open Charge Map and the providers (GRI-54) | verified | `gridsight/data/fetch_stations.py` |
| Charging stations, Bucharest | [OpenStreetMap](https://www.openstreetmap.org) via Overpass (`amenity=charging_station`) | ODbL 1.0, © OpenStreetMap contributors | verified | `gridsight/data/fetch_stations.py` |
| Station power imputation | OSM often has no power tag. The stations table never stores 0 kW for a charger: a stated power is `tagged`; socket types without output are `imputed-socket` (typical kW per type); otherwise `default-per-connector` (11 kW). The per-type values and the default are **assumptions, not sourced figures**; the `power_source` column records which applied. OpenChargeMap power takes priority over OSM for matched stations (192 stations, 59% with a stated power). | n/a (derived) | assumption | `gridsight/data/fetch_stations.py` |
| POIs and roads per H3 cell | OpenStreetMap via Overpass | ODbL 1.0, © OpenStreetMap contributors | verified | `gridsight/data/fetch_osm_poi_roads.py` |
| Neighbourhood / sector name per H3 cell (GRI-66) | OpenStreetMap via Overpass: nearest named `place=suburb\|neighbourhood\|quarter` centre within 2.5 km of the cell centre, plus the containing `boundary=administrative` relation named `Sector ...`. Names are OSM labels (some are residential developments), cells with neither stay unnamed and the UI shows the H3 label. Side table outside the contracts. | ODbL 1.0, © OpenStreetMap contributors | verified | `gridsight/data/fetch_osm_places.py` |
| Substations and transformers, Bucharest (GRI-58) | [OpenStreetMap](https://www.openstreetmap.org) via Overpass (`power=substation`, `power=transformer`), retrieved 2026-11-07; 240 elements, 184 after dropping heat-exchanger/transmission/generation/transition substations. **Positions only**: no ratings, topology or (mostly) voltage. | ODbL 1.0, © OpenStreetMap contributors | verified | `gridsight/data/fetch_grid_osm.py` |
| Population per H3 cell | [GHSL GHS-POP R2023A](https://human-settlement.emergency.copernicus.eu/ghs_pop2023.php), JRC (AWS open data bucket) | CC BY 4.0 | verified (remote window read matches the full checksum-verified run) | `gridsight/data/fetch_population_ghsl.py` |
| Weather (Palo Alto and Bucharest) | [Open-Meteo historical API](https://open-meteo.com/en/docs/historical-weather-api) | CC BY 4.0, attribution required; free API is non-commercial only | cleared with attribution (GRI-54) | `gridsight/data/weather.py` via `fetch_palo_alto.py` / `fetch_city_series.py` |
| Solar PV profile, Bucharest | [PVGIS 5.3](https://re.jrc.ec.europa.eu/), EU JRC | No named licence. JRC page: "free for public use if the source is acknowledged (PVGIS © European Communities, 2001-2026)"; Decision 2011/833/EU Art. 6 | cleared with acknowledgement (GRI-54) | `gridsight/data/pvgis.py` via `fetch_city_series.py` |
| Day-ahead electricity prices, Romania | [OPCOM PZU](https://www.opcom.ro) | OPCOM disclaimer: non-commercial, internal use, cite OPCOM, **no public redistribution** | internal only; excluded from every release, demo output and slide (`WITH_OPCOM=0` in the release workflow) (GRI-54) | `gridsight/data/prices.py` via `fetch_city_series.py` |
| Public holidays | [`holidays`](https://pypi.org/project/holidays/) Python package (US-CA, RO) | MIT | in use | `gridsight/features/calendar.py` |

## Licence sign-offs (GRI-54, checked 2026-11-07)

| Source | Licence and evidence | Redistribute in a release? | Obligation |
|---|---|---|---|
| Palo Alto sessions | ODC PDDL v1.0 badge on the [dataset page](https://data.paloalto.gov/datasets/194693/electric-vehicle-charging-station-usage-july-2011-dec-2020/), footer "This material is Data" linking [opendatacommons.org/licenses/pddl](http://opendatacommons.org/licenses/pddl/); [PDDL text](https://opendatacommons.org/licenses/pddl/1-0/): "no restrictions or requirements placed on the recipient" | Yes | None; credit the City of Palo Alto as courtesy. The licence is portal-wide, not per dataset. |
| PVGIS | [JRC PVGIS data download page](https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis/pvgis-data-download_en): "free for public use if the source is acknowledged (PVGIS © European Communities, 2001-2026)"; [Decision 2011/833/EU Art. 6](https://eur-lex.europa.eu/eli/dec/2011/833/oj) | Yes | Acknowledge "PVGIS © European Communities, 2001-2026". No named licence exists on the pages checked. |
| OpenChargeMap | [OCM terms](https://openchargemap.org/site/about/terms): user data CC BY 4.0; third-party provider data is copyright the provider and on its own terms. Providers seen in the GRI-57 run: Open Charge Map Contributors (CC BY 4.0, 77), Voltrelli (16) and EV PLUG (2), both "CC0 by data sharing agreement" | Yes, with attribution | Credit Open Charge Map and its contributors (CC BY 4.0) and the named providers in the README, dashboard and release notes. Provider terms were taken from OCM labels, not checked with the providers. Re-check if the provider mix changes. |
| OPCOM prices | [OPCOM disclaimer](https://opcom.ro/disclaimer/133/en) (read in GRI-14): non-commercial, internal use, no public display | **No** | Never in a release, demo or slide. The release workflow passes `WITH_OPCOM=0`. |
| OpenStreetMap | ODbL 1.0, [copyright page](https://www.openstreetmap.org/copyright): credit OSM and state the ODbL; derived databases shared under the same licence | Yes | Credit "© OpenStreetMap contributors, ODbL 1.0". Share-alike: the released OSM-derived tables (stations, POI/roads) stay under ODbL. |
| GHSL GHS-POP | CC BY 4.0 per the [AWS registry](https://registry.opendata.aws/ghs-pop/) | Yes | Attribution as in the manifest. |
| Open-Meteo | CC BY 4.0, [terms](https://open-meteo.com/en/terms); free API non-commercial only | Yes, with attribution | "Weather data by Open-Meteo.com". Stay non-commercial or buy a plan. |
| Dundee sessions | "No License Provided. Request permission to use" | **No, excluded** | Needs a permission request, which is out of scope. |

## Attribution notice (README, dashboard and release notes)

Contains data from: City of Palo Alto open data (PDDL); © OpenStreetMap contributors (ODbL 1.0); Open Charge Map
and its contributors (CC BY 4.0) with providers Voltrelli and EV PLUG (CC0 by data sharing agreement);
GHSL GHS-POP R2023A, European Commission JRC (CC BY 4.0); weather data by Open-Meteo.com (CC BY 4.0);
PVGIS © European Communities, 2001-2026.

## Not used yet

| Data | Why |
|---|---|
| ACN-Data sessions (Caltech/JPL) | Needs a free API token (`ACN_DATA_TOKEN`); licence not stated, asks to cite the paper. Fetcher ready: `fetch_acn_data.py`. |
| ENTSO-E day-ahead prices | Needs `ENTSOE_API_TOKEN`; endpoint not yet verified. OPCOM is used instead. |
| Boulder sessions | No verified download endpoint. |
| Dundee sessions | **Excluded** (GRI-54): the page reads "No License Provided. Request permission to use" and the project does not request permissions (GRI-59 cancelled). |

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
