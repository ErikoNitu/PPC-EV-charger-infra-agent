# GridSight report: bucharest 2025-06-12

Real-data run: Palo Alto charging history transplanted to the Bucharest hub (no public Romanian session data), Bucharest OPCOM prices, PVGIS solar, OSM POIs and stations. The distribution grid is SYNTHETIC. See the data notes below.

- Decisions: 11 (8 need human review)
- Alerts: 26

## Data notes

- inactive sites dropped (no data in the 30 days before the run): pa_400_cambridge_ave
- transplanted: hub replays Palo Alto site pa_445_bryant_st on 2019-09-26 (21 sessions), shifted by 2085 days 14:00:00 to 2025-06-12 Bucharest time
- synthetic grid: 16 transformers over 31 candidate cells (top 30 of 642 by heuristic demand)
- neighbourhood names: osm_places.parquet not found or empty; cells keep their H3 label
- synthetic demo transformer: hub transformer T_871eeeb4c is set to 80 kVA for the operations stage only (zone rule: 400 kVA)
- prices: no OPCOM prices cover 2025-06-12; flat 110.0 EUR/MWh used
- model: lgbm_quantile_v1:palo_alto loaded from outputs/model_a/model

## Operations: LP controller vs uncontrolled

| controller | energy_delivered_kwh | requests_fully_met_share | energy_cost_eur | peak_demand_kw | transformer_overload_hours | voltage_violation_hours | max_loading_pct | pv_self_consumption_share |
|---|---|---|---|---|---|---|---|---|
| uncontrolled | 283 | 1 | 31.1 | 52.8 | 0.75 | 0 | 114 | 0.888 |
| lp_p90 | 280 | 0.905 | 30.8 | 44 | 0 | 0 | 99.5 | 0.895 |
