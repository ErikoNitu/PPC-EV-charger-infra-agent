# Operations: LP controller vs baselines (generated)

## Pipeline run (real sessions transplanted to the Bucharest hub, assumed transformer rating)

| controller | energy_delivered_kwh | requests_fully_met_share | energy_cost_eur | peak_demand_kw | transformer_overload_hours | voltage_violation_hours | max_loading_pct | pv_self_consumption_share |
|---|---|---|---|---|---|---|---|---|
| uncontrolled | 282.6 | 1 | 31.08 | 52.8 | 0 | 0 | 61.08 | 0.8881 |
| lp_p90 | 282.6 | 1 | 31.08 | 52.8 | 0 | 0 | 61.08 | 0.8881 |

## Synthetic stress case (small transformer, `python -m gridsight.ops.compare`)

Uncontrolled and equal-share baselines vs the LP with P90 reserve on SYNTHETIC sessions and a 90 kVA transformer, chosen so that the grid limit binds.

| controller | energy_delivered_kwh | requests_fully_met_share | energy_cost_eur | peak_demand_kw | pv_self_consumption_share | transformer_overload_hours | voltage_violation_hours |
|---|---|---|---|---|---|---|---|
| uncontrolled | 642.916 | 0.919 | 70.591 | 66 | 0.616 | 1 | 0 |
| equal_share | 633.568 | 0.892 | 69.385 | 33.28 | 0.593 | 0 | 0 |
| lp_p90 | 642.363 | 0.919 | 65.73 | 56.894 | 0.511 | 0 | 0 |
