# GridSight investment report: bucharest 2025-06-12

Bucharest cells from OpenStreetMap POIs, roads and charging stations. Demand per cell is the transparent heuristic in `gridsight.planning.heuristic_demand` (approved Model B fallback, anchored on real Palo Alto site energy), so confidence is discounted. Transformer ratings, base load and topology are ASSUMED (positions real where OSM has them).

## Portfolio

- Method: ILP maximising total NPV, max 3 sites, capex budget EUR 100,000, one charger type per cell, spacing and transformer headroom as in `planning.portfolio`.
- Selected: 3 sites, capex EUR 75,000, total NPV EUR 427,337.
- Selected sites below confidence 0.5 (human review): 0

| Cell | Charger | Score | NPV (EUR) | Payback (y) | Confidence | Status |
|---|---|---|---|---|---|---|
| 881eeeb483fffff | DC50 | 84.4 | 143,788 | 1.5 | 0.58 | auto |
| 881eeeb4abfffff | DC50 | 85.0 | 133,241 | 1.7 | 0.58 | auto |
| 881eeeb6bdfffff | DC50 | 89.8 | 150,308 | 1.4 | 0.58 | auto |

## Candidates

- Cells assessed: 31; site assessments: 93; feasible: 78

| Cell | Charger | Score | NPV (EUR) | Payback (y) | Confidence | Feasible |
|---|---|---|---|---|---|---|
| 881eec6b2dfffff | AC22 | 99.9 | 87,183 | 0.2 | 0.58 | yes |
| 881eeeb6bdfffff | AC22 | 99.8 | 87,183 | 0.2 | 0.58 | yes |
| 881eeeb483fffff | AC22 | 99.7 | 87,183 | 0.2 | 0.58 | yes |
| 881eec6b23fffff | AC22 | 99.7 | 87,183 | 0.2 | 0.58 | yes |
| 881eeeb687fffff | AC22 | 99.6 | 87,183 | 0.2 | 0.58 | yes |
| 881eeeb697fffff | AC22 | 99.5 | 87,183 | 0.2 | 0.58 | yes |
| 881eeeb6b5fffff | AC22 | 99.1 | 87,183 | 0.2 | 0.58 | yes |
| 881eeeb6b1fffff | AC22 | 98.8 | 86,620 | 0.2 | 0.58 | yes |
| 881eec6b0dfffff | AC22 | 98.6 | 86,828 | 0.2 | 0.58 | yes |
| 881eeeb6a9fffff | AC22 | 98.3 | 86,468 | 0.2 | 0.58 | yes |

## Limitations

- Demand is a flat heuristic per cell; no per-cell model forecast is used yet.
- Grid checks use the synthetic transformer base-load profiles in `grid_zones`.

## ILP portfolio vs greedy top-N baseline

| method | objective_npv_eur | capex_eur | n_sites | runtime_s |
|---|---|---|---|---|
| ilp | 4.273e+05 | 7.5e+04 | 3 | 0.01457 |
| greedy | 2.615e+05 | 7500 | 3 | 0.005611 |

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
| 0.5 | 230.0 | 31 | 53 | 0 | 3 | 414,987 | False |
| 1.0 | 460.0 | 31 | 78 | 0 | 3 | 427,337 | True |
| 2.0 | 919.0 | 31 | 93 | 0 | 3 | 427,337 | True |

