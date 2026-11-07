# GridSight investment report: bucharest 2025-06-12

Bucharest cells from OpenStreetMap POIs, roads and charging stations. Demand per cell is the transparent heuristic in `gridsight.planning.heuristic_demand` (approved Model B fallback, anchored on real Palo Alto site energy), so confidence is discounted. Transformers are SYNTHETIC.

## Portfolio

- Method: ILP maximising total NPV, max 3 sites, capex budget EUR 100,000, one charger type per cell, spacing and transformer headroom as in `planning.portfolio`.
- Selected: 3 sites, capex EUR 75,000, total NPV EUR 427,337.
- Selected sites below confidence 0.5 (human review): 0

| Cell | Charger | Score | NPV (EUR) | Payback (y) | Confidence | Status |
|---|---|---|---|---|---|---|
| 881eeeb483fffff | DC50 | 87.4 | 143,788 | 1.5 | 0.51 | auto |
| 881eeeb4abfffff | DC50 | 85.0 | 133,241 | 1.7 | 0.51 | auto |
| 881eeeb6bdfffff | DC50 | 89.8 | 150,308 | 1.4 | 0.51 | auto |

## Candidates

- Cells assessed: 31; site assessments: 93; feasible: 78

| Cell | Charger | Score | NPV (EUR) | Payback (y) | Confidence | Feasible |
|---|---|---|---|---|---|---|
| 881eec6b2dfffff | AC22 | 99.9 | 87,183 | 0.2 | 0.51 | yes |
| 881eeeb6bdfffff | AC22 | 99.8 | 87,183 | 0.2 | 0.51 | yes |
| 881eeeb483fffff | AC22 | 99.7 | 87,183 | 0.2 | 0.51 | yes |
| 881eec6b23fffff | AC22 | 99.7 | 87,183 | 0.2 | 0.51 | yes |
| 881eeeb687fffff | AC22 | 99.6 | 87,183 | 0.2 | 0.51 | yes |
| 881eeeb697fffff | AC22 | 99.5 | 87,183 | 0.2 | 0.51 | yes |
| 881eeeb6b5fffff | AC22 | 99.1 | 87,183 | 0.2 | 0.51 | yes |
| 881eeeb6b1fffff | AC22 | 98.8 | 86,620 | 0.2 | 0.51 | yes |
| 881eec6b0dfffff | AC22 | 98.6 | 86,828 | 0.2 | 0.51 | yes |
| 881eeeb6a9fffff | AC22 | 98.3 | 86,468 | 0.2 | 0.51 | yes |

## Limitations

- Demand is a flat heuristic per cell; no per-cell model forecast is used yet.
- Grid checks use the synthetic transformer base-load profiles in `grid_zones`.

## ILP portfolio vs greedy top-N baseline

| method | objective_npv_eur | capex_eur | n_sites | runtime_s |
|---|---|---|---|---|
| ilp | 4.273e+05 | 7.5e+04 | 3 | 0.02197 |
| greedy | 2.615e+05 | 7500 | 3 | 0.005439 |
