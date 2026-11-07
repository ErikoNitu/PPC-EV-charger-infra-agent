# GridSight report: bucharest 2025-06-12

Real-data run: Palo Alto charging history transplanted to the Bucharest hub (no public Romanian session data), Bucharest OPCOM prices, PVGIS solar, OSM POIs and stations. Transformer positions are real OSM where one is near a cell (else assumed); ratings, base load and topology are ASSUMED. See the data notes below.

- Decisions: 11 (1 need human review)
- Alerts: 24

## Data notes

- inactive sites dropped (no data in the 30 days before the run): pa_400_cambridge_ave
- transplanted: hub replays Palo Alto site pa_445_bryant_st on 2019-09-26 (21 sessions), shifted by 2085 days 14:00:00 to 2025-06-12 Bucharest time
- grid: 21 transformers over 31 candidate cells. REAL: 10 transformer positions from OpenStreetMap (power=transformer|substation, within 500 m of the cell). ASSUMED: 11 positions (H3 res-7 parent rule), every rating (250/400/630 kVA by a fixed rule), every base-load profile, and the cell-to-transformer mapping (top 30 of 642 cells by heuristic demand)
- synthetic demo transformer: hub transformer T_871eeeb4c is set to 80 kVA for the operations stage only (zone rule: 400 kVA)
- model: lgbm_quantile_v1:palo_alto loaded from outputs/model_a/model

## Operations: LP controller vs uncontrolled

| controller | energy_delivered_kwh | requests_fully_met_share | energy_cost_eur | peak_demand_kw | transformer_overload_hours | voltage_violation_hours | max_loading_pct | pv_self_consumption_share |
|---|---|---|---|---|---|---|---|---|
| uncontrolled | 283 | 1 | 11.9 | 52.8 | 0.75 | 0 | 114 | 0.888 |
| lp_p90 | 279 | 0.905 | 11.4 | 46.2 | 0 | 0 | 99.5 | 0.882 |
