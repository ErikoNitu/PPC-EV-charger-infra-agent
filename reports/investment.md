# GridSight investment report: bucharest 2025-06-12

Bucharest cells from OpenStreetMap POIs, roads and charging stations. Demand per cell is the transparent heuristic in `gridsight.planning.heuristic_demand` (approved Model B fallback, anchored on real Palo Alto site energy), so confidence is discounted. Transformer ratings, base load and topology are ASSUMED (positions real where OSM has them).

## Portfolio

- Method: ILP maximising total NPV, max 3 sites, capex budget EUR 100,000, one charger type per cell, spacing and transformer headroom as in `planning.portfolio`.
- Selected: 3 sites, capex EUR 86,500, total NPV EUR 231,893.
- Selected sites below confidence 0.5 (human review): 0

| Cell | Charger | Score | NPV (EUR) | Payback (y) | Confidence | Status |
|---|---|---|---|---|---|---|
| Piața Sudului, Sector 4 (881eeeb483fffff) | DC50 | 84.4 | 106,038 | 2.6 | 0.58 | auto |
| Piața Romană, Sector 1 (881eeeb687fffff) | AC22 | 99.6 | 13,950 | 2.1 | 0.58 | auto |
| Teatrului, Sector 1 (881eeeb6bdfffff) | DC50 | 89.8 | 111,906 | 2.3 | 0.58 | auto |

## Candidates

- Cells assessed: 31; site assessments: 93; feasible: 78

| Cell | Charger | Score | NPV (EUR) | Payback (y) | Confidence | Feasible |
|---|---|---|---|---|---|---|
| Dristor, Sector 3 (881eec6b2dfffff) | AC22 | 99.9 | 13,950 | 2.1 | 0.58 | yes |
| Teatrului, Sector 1 (881eeeb6bdfffff) | AC22 | 99.8 | 13,950 | 2.1 | 0.58 | yes |
| Piața Sudului, Sector 4 (881eeeb483fffff) | AC22 | 99.7 | 13,950 | 2.1 | 0.58 | yes |
| Sălăjan, Sector 3 (881eec6b23fffff) | AC22 | 99.7 | 13,950 | 2.1 | 0.58 | yes |
| Piața Romană, Sector 1 (881eeeb687fffff) | AC22 | 99.6 | 13,950 | 2.1 | 0.58 | yes |
| Obor, Sector 2 (881eeeb697fffff) | AC22 | 99.5 | 13,950 | 2.1 | 0.58 | yes |
| Centrul Vechi, Sector 3 (881eeeb6b5fffff) | AC22 | 99.1 | 13,950 | 2.1 | 0.58 | yes |
| C. A. Rosetti, Sector 2 (881eeeb6b1fffff) | AC22 | 98.8 | 13,809 | 2.2 | 0.58 | yes |
| Pantelimon, Sector 2 (881eec6b0dfffff) | AC22 | 98.6 | 13,861 | 2.2 | 0.58 | yes |
| Gara de Nord, Sector 1 (881eeeb6a9fffff) | AC22 | 98.3 | 13,771 | 2.2 | 0.58 | yes |

## Limitations

- Demand is a flat heuristic per cell; no per-cell model forecast is used yet.
- Grid checks use the synthetic transformer base-load profiles in `grid_zones`.

## ILP portfolio vs greedy top-N baseline

| method | objective_npv_eur | capex_eur | n_sites | runtime_s |
|---|---|---|---|---|
| ilp | 2.319e+05 | 8.65e+04 | 3 | 0.01011 |
| greedy | 4.185e+04 | 1.95e+04 | 3 | 0.003965 |

## Grid inputs: real vs assumed

| Grid element | Status | Source / rule |
|---|---|---|
| Transformer position, 10 of 21 | REAL | OpenStreetMap `power=transformer` / `power=substation` within 500 m of the candidate cell (ODbL) |
| Transformer position, 11 of 21 | ASSUMED | one transformer per H3 res-7 parent cell |
| Transformer rating (250 / 400 / 630 kVA) | ASSUMED | fixed rule on the res-7 parent id; OSM carries no ratings |
| Base-load profile | ASSUMED | `synthetic_residential` / `_commercial` / `_mixed` by the cells' POI mix |
| Cell-to-transformer mapping | ASSUMED | nearest OSM element, not the operator's topology (not public) |

### Sensitivity of the planning result to the assumed ratings

Every rating scaled (0.5x smaller, 1x as assumed, 2x larger); same candidate cells, budget and site limit.

| rating_scale | mean_rated_kva | feasible_cells | feasible_assessments | base_load_violations | selected_sites | portfolio_npv_eur | same_sites_as_base |
|---|---|---|---|---|---|---|---|
| 0.5 | 230.0 | 31 | 53 | 0 | 3 | 222,401 | False |
| 1.0 | 460.0 | 31 | 78 | 0 | 3 | 231,893 | True |
| 2.0 | 919.0 | 31 | 93 | 0 | 3 | 231,893 | False |

