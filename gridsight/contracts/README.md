# Contracts

`schemas.py` defines every cross-module table; `validate(name, df)` enforces it and raises
`ContractError` on any violation. `interfaces.py` fixes the entry points. Do not edit either
without a `contract-change` Linear ticket + PR approved by the lead.

Conventions
- Tables are pandas DataFrames. All timestamps (`ts`, `*_ts`) are tz-aware **UTC**.
- Kinds: `s` string, `i` int, `f` float, `t` UTC timestamp, `b` bool.
- Columns are non-null unless listed as nullable.
- Splits, thresholds and financial assumptions live in `configs/default.yaml`. The `test` split is
  readable only inside `gridsight.models.evaluation`.

## Input contracts

### `sessions` (one row per charging session)
| Field | Kind | Meaning |
|---|---|---|
| session_id | s | Unique session id |
| source | s | Dataset name (`acn`, `palo_alto`, `boulder`, `dundee`, `synthetic`) |
| city | s | City name |
| site_id | s | Charging site (hub) |
| station_id | s | Charger/station within the site |
| connect_ts, disconnect_ts | t | Plug-in and unplug time |
| done_charging_ts | t, nullable | When energy delivery ended |
| kwh_delivered | f | Energy delivered, >= 0 |
| kwh_requested | f, nullable | Energy the user asked for |
| requested_departure_ts | t, nullable | Stated departure time |

Rules: `kwh_delivered >= 0`; `disconnect_ts >= connect_ts`.

### `site_hourly` (hourly demand per site)
| Field | Kind | Meaning |
|---|---|---|
| site_id | s | Site |
| ts | t | Start of the hour |
| energy_kwh | f | Energy delivered in the hour |
| n_sessions | i | Sessions started in the hour |
| data_quality_flag | s | `ok` or a reason the row is suspect (never silently dropped) |

### `stations` (existing chargers)
| Field | Kind | Meaning |
|---|---|---|
| station_id | s | Unique id |
| city | s | City |
| lat, lon | f | WGS84 position |
| max_power_kw | f | Maximum power |
| n_connectors | i | Connector count |
| operator | s, nullable | Operator name |
| source | s | Data source |

### `cells` (one row per H3 cell, resolution from config)
| Field | Kind | Meaning |
|---|---|---|
| h3_id | s | H3 cell id |
| city | s | City |
| population | f | Residents in the cell |
| poi_retail, poi_office, poi_restaurant, poi_parking | f | POI counts by type |
| road_density | f | Road length per area |
| dist_main_road_m | f | Distance to the nearest main road, metres |
| existing_chargers | i | Chargers already in the cell |
| existing_power_kw | f | Their total power |
| label_kwh | f, nullable | Observed demand (training label for Model B); null for unlabelled cells |

### `weather`, `prices`, `pv_profile` (hourly series)
| Contract | Fields |
|---|---|
| weather | ts (t), temp_c (f), precip_mm (f) |
| prices | ts (t), eur_per_mwh (f) |
| pv_profile | ts (t), pv_kw_per_kwp (f): PV output per kWp installed |

### `grid_zones` (cell to transformer mapping)
| Field | Kind | Meaning |
|---|---|---|
| h3_id | s | Cell |
| transformer_id | s | Serving transformer |
| rated_kva | f | Transformer rating |
| base_load_profile_id | s | Which base-load profile applies |

## Output contracts

### `forecast` (Model A and B; consumed by ops, planning, agent)
| Field | Kind | Meaning |
|---|---|---|
| entity_id | s | Site id or H3 id |
| ts | t | Hour forecast |
| p10, p50, p90 | f | Quantiles; must satisfy `p10 <= p50 <= p90` |
| model_version | s | Model identifier |
| is_fallback | b | True when the baseline or heuristic was used |

### `grid_check_result` (grid check; consumed by planning, ops, agent)
| Field | Kind | Meaning |
|---|---|---|
| transformer_id | s | Transformer |
| ts | t | Time step |
| loading_pct | f | Loading as % of rating |
| min_voltage_pu, max_voltage_pu | f | Voltage extremes, per unit |
| headroom_kw | f | Extra load the transformer can still take |
| overload | b | `loading_pct` above `grid.max_loading_pct` |
| voltage_violation | b | Voltage outside `grid.voltage_pu` |

### `site_assessment` (planning; consumed by agent and UI)
| Field | Kind | Meaning |
|---|---|---|
| h3_id | s | Candidate cell |
| charger_type | s | Key of `financial.charger_types` |
| score | f | Overall site score |
| score_breakdown | s | JSON of score components |
| npv_eur | f | Net present value |
| payback_years | f, nullable | Null when it never pays back |
| feasible | b | Passes the grid check |
| confidence | f | 0 to 1 |

### `schedule` (ops controller; consumed by agent and UI)
| Field | Kind | Meaning |
|---|---|---|
| hub_id | s | Hub |
| charger_id | s | Charger |
| ts | t | 15-minute step |
| power_kw | f | Commanded power |
| binding_constraint | s | What limited the power (`none`, `transformer`, `departure`, ...) |

### `decision_record` (agent; consumed by UI and reports)
| Field | Kind | Meaning |
|---|---|---|
| decision_id | s | Unique id |
| ts | t | When decided |
| type | s | Decision kind (`schedule`, `site`, `alert`, ...) |
| action | s | What was done |
| input_refs, forecast_refs | s | JSON lists of the inputs and forecasts used |
| binding_constraint | s | Constraint that shaped the decision |
| confidence | f | 0 to 1 |
| status | s | `auto` or `human_review` only |
| explanation | s | JSON explanation payload (must be filled) |
