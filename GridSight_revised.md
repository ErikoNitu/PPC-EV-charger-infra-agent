# GridSight — Revised Scope (Smarthack XI 2026, PPC track, 24h)
## AI agent for EV charging infrastructure: where to build, how to operate

> This document is the input for an implementation plan. Everything below is meant to be buildable by a small team in 24h, using only public or synthetic data, with models trained and run locally. Items are tagged **P0** (must ship), **P1** (should ship), **P2** (stretch, cut first).

---

### 1. Problem and fit for PPC

PPC runs both an EV charging business and electricity distribution. The two make decisions about the same assets but separately: a new charging hub creates revenue, but also loads a specific transformer and feeder.

GridSight is an agent that answers two questions for one city (default: **Bucharest**), using models trained by the team:

1. **Planning:** where should the next N charging hubs go, given expected demand, existing coverage, a budget and local grid headroom?
2. **Operations:** for an existing hub, how should charging power be allocated over the next day so that drivers get their energy, costs drop, and the local transformer is not overloaded?

Both share one core asset: a **charging-demand forecasting model** plus a **simplified grid simulation** used to check every decision.

---

### 2. Data (all public or synthetic, sources listed in README)

| Need | Source | Notes |
|---|---|---|
| Charging sessions (arrival, departure, kWh requested/delivered) | **ACN-Data** (Caltech/JPL, free API token); **Palo Alto**, **Boulder**, **Dundee** open EV session datasets | Training data for forecasting and for replaying sessions in the operations simulator. No public Romanian session data exists — stated explicitly. |
| Existing charging stations (location, power, operator) | **OpenChargeMap API**, **OpenStreetMap** (`amenity=charging_station`) | Bucharest coverage and competition. |
| Points of interest, roads, parking | **OpenStreetMap** via `osmnx` / Overpass | Location features. |
| Population | **Eurostat GEOSTAT 1 km grid** or **GHSL / WorldPop** | Location features. |
| Weather | **Open-Meteo** historical API | Forecast features (temperature, precipitation). |
| Solar production | **PVGIS** (EU JRC) hourly profiles | PV at the hub in the operations simulator. |
| Electricity prices | **OPCOM PZU** (Romanian day-ahead) or **ENTSO-E Transparency** | Cost term in scheduling and financials. |
| Holidays | `holidays` Python package | Calendar features. |
| Distribution grid | **Synthetic**: `pandapower` benchmark networks (CIGRE LV/MV, SimBench), overlaid on city zones | Real PPC grid topology is not public. Synthetic grid is labelled as such everywhere. |

Data preparation is a scripted pipeline (`make data`): download → clean (dedupe sessions, drop impossible durations or energies, align time zones) → resample to hourly / 15-min → join weather and calendar → write versioned parquet files.

---

### 3. ML models (the core of the ML grade)

#### Model A — Charging demand forecast (P0)
- **Target:** energy (kWh) and number of sessions per site per hour, day-ahead horizon (next 24h).
- **Features:** hour of day, day of week, holiday flag, lags (t-24h, t-168h), rolling means, weather, site capacity.
- **Model:** LightGBM with **quantile objectives** (P10 / P50 / P90), so the decision layer gets uncertainty, not just a point estimate.
- **Baselines:** seasonal naive (same hour last week) and historical hour-of-week mean.
- **Evaluation:** time-based split (last weeks held out, no shuffling); MAE, RMSE, pinball loss, and P10–P90 interval coverage. Report per site and per hour band.
- **Error analysis:** where it fails (holidays, low-traffic sites, ramp hours, sites with gaps), what was tried to fix it (e.g. holiday features, per-site normalisation), before/after numbers.

#### Model B — Site demand potential (P1)
- **Target:** expected annual energy (kWh) of a station placed in a hex cell (H3, resolution ~8), learned from cities where both stations and sessions are known (Palo Alto, Boulder, Dundee, ACN sites).
- **Features:** population, POI counts by category (retail, offices, restaurants, parking), road density, distance to main roads, number of existing chargers nearby.
- **Model:** small gradient-boosted model or regularised regression (the dataset is small: on the order of a few hundred stations).
- **Baseline:** population-only regression / POI-count heuristic.
- **Evaluation:** **leave-one-city-out** cross-validation, which directly measures how well the model transfers to a new city (the honest question for Bucharest). Metrics: Spearman rank correlation (ranking is what matters) and MAE.
- **Fallback:** if transfer is poor, the site score uses a transparent weighted heuristic, and the presentation says so with the numbers.

EV adoption growth is **not** modelled with ML: it is a scenario parameter (demand multiplier per year), shown as an explicit assumption.

---

### 4. Grid simulation (P0)

- A `pandapower` network is mapped onto city zones: each zone is served by one LV/MV transformer with a rated capacity and a synthetic base-load profile.
- Every candidate site and every charging schedule is checked with a power flow: **transformer loading (%)** and **bus voltage (p.u.)** against configurable limits (e.g. loading ≤ 100%, voltage within ±5%).
- Output: headroom per transformer per hour, number of violation hours.

This replaces the "learned World Model" in the original description: the simulator is physics-based and deterministic, and the learned part is the demand forecast feeding it. A limited hybrid world model is described as an optional extra in section 5c.

---

### 5. Decision layer

#### 5a. Planning: site ranking and portfolio (P0 ranking, P1 portfolio)
For each candidate cell, compute a score with an explicit breakdown:
- **Demand:** Model B P50 (or heuristic fallback).
- **Coverage gap:** distance to and capacity of the nearest existing stations (OpenChargeMap).
- **Grid feasibility:** transformer headroom at the forecast peak after adding the charger load (from section 4). Cells with no headroom are excluded or flagged "needs grid reinforcement".
- **Financials:** simple NPV / payback from an **assumptions table** (capex per charger type AC 22 kW / DC 50 kW / DC 150 kW, tariff per kWh, energy cost from OPCOM average, utilisation from the model). All assumptions are visible and editable.

**Portfolio selection (P1):** a small integer program (`PuLP` + CBC) that picks up to N sites and a charger type for each, maximising total NPV subject to: total budget, minimum distance between selected sites (avoids cannibalisation), and per-transformer capacity. Compared against a greedy "top-N by score" baseline.

#### 5b. Operations: smart charging at one hub (P0)
- **Setting:** one simulated hub (K chargers, rooftop PV, optional battery), with real sessions replayed from ACN-Data: arrival time, requested energy, expected departure.
- **Controller:** receding-horizon linear program, re-solved every 15 minutes, using Model A forecasts of future arrivals and the transformer headroom (computed from the **P90** base load, for safety).
  - Objective: minimise energy cost + penalty on unmet requested energy − bonus for PV self-consumption.
  - Constraints: per-charger max power, hub connection limit, energy needed before each vehicle's departure, battery SoC dynamics and power limits (battery is **P2**).
- **Baselines:** uncontrolled charging (full power on arrival) and equal power sharing.
- **KPIs:** energy delivered, % of requests fully met by departure, energy cost, peak demand, PV self-consumption, transformer-overload hours, voltage-violation hours.

The LP controller is the production decision layer: every decision is reproducible and justified by explicit constraints and thresholds. A learned-policy variant exists only as an optional extra (section 5c).

#### 5c. Optional extra: hybrid world model + RL policy (not a priority)
Built **only after all P0/P1 items work**. It never replaces the LP controller; it is an experiment compared against it.

- **Hybrid world model** for the hub, transition `s(t+1) = f(s(t), a(t))` split into:
  - *learned exogenous part:* arrivals, requested energy, base load, PV (= Model A + PVGIS/weather);
  - *deterministic endogenous part:* energy delivered per vehicle, battery SoC, power limits;
  - *learned grid surrogate:* a small LightGBM/MLP trained on a few thousand `pandapower` runs, predicting transformer loading and voltage from hub power and base load. Evaluated against `pandapower` on a held-out test set; much faster, so it allows many rollouts.
- **RL policy, small action space, deterministic aids:**
  - *action:* hub power cap every 15 min from a few levels (e.g. 40/60/80/100% of connection), optionally battery charge/idle/discharge;
  - *per-vehicle allocation:* deterministic least-laxity-first (earliest departure relative to missing energy gets power first);
  - *safety shield:* deterministically clips any action that would exceed the transformer limit (from P90 forecast); every clip is logged for explainability;
  - *training:* PPO (`stable-baselines3`) on a `gymnasium` environment over the world model, replaying ACN-Data sessions with separate training and test days; reward = energy delivered − energy cost − unmet-demand penalty − grid-violation penalty + PV self-consumption bonus.
- **Planning in imagination (cheaper alternative):** random-shooting / CEM MPC over the world model (simulate K action sequences, execute the best first action).
- **Evaluation on test days:** uncontrolled vs PPO vs shooting-MPC vs LP (LP = reference optimum for the given forecast). If PPO is close to LP, the argument is millisecond inference without a solver; if not, it goes into the error analysis and production stays on LP.
- **Stop rule:** if PPO does not beat the uncontrolled baseline by an agreed hour, it stays in the slides as an experiment only.
- **Estimated effort:** ~6–8 person-hours (env 2h, surrogate 1–2h, PPO + tuning 2–3h, evaluation 1h).

---

### 6. The agent loop and its actions (P0)

One command runs the whole pipeline automatically, with no manual step in between:

```
python -m gridsight.run --city bucharest --date 2025-06-12
```

1. **Perceive:** load the latest data snapshot, validate it (section 7).
2. **Estimate:** run Model A (and Model B for planning).
3. **Simulate:** power flow for the forecast situation.
4. **Decide:** run the planning ranking / portfolio and the operations controller.
5. **Act:** produce concrete outputs:
   - **Investment report:** ranked site list with score breakdown and financials (Markdown/PDF + map layer).
   - **Charging schedule** for the next 24h per charger (CSV/JSON, consumable by a charge-point management system).
   - **Alerts:** e.g. "transformer T-14 forecast at 112% load 18:00–20:00 if uncontrolled; schedule caps hub at 85 kW". Written to an alert log and shown in the UI (optional: email/webhook).
   - **Human-review queue:** cases the agent will not decide alone (see section 7).
6. **Log:** every action is stored in a decision log with a link to the prediction, inputs and constraint that caused it.

An LLM is **optional (P2)** and only turns the structured decision log into a short natural-language summary. No decision depends on it.

---

### 7. Robustness and uncertainty (P0)

- **Input validation:** schema and range checks (negative energy, departure before arrival, duplicated sessions, impossible power values), missing-hour detection. Invalid records are dropped or imputed with a logged reason.
- **Missing data:** forecasting falls back to the seasonal baseline when a site's recent history has too many gaps; the fallback is flagged in the output.
- **Uncertainty:** if the P10–P90 interval is wider than a threshold, or a site has too little history, the decision is marked low-confidence and sent to the **human-review queue** ("not sure, needs a person") instead of being acted on.
- **Rare cases:** holidays, extreme weather days and sudden demand spikes are evaluated separately in the error analysis.
- **Stress test:** demo includes injected bad data and a missing-data scenario to show the agent's behaviour.

---

### 8. Explainability (P0)

- **Forecasts:** SHAP values / feature importance for Model A and Model B, shown per prediction.
- **Site ranking:** score breakdown per factor (demand, gap, grid, financials) plus the most similar stations from the training cities.
- **Schedules and alerts:** each one names the binding constraint (e.g. "limited by transformer headroom", "PV surplus 12:00–14:00") and the forecast values it used.

---

### 9. Interface (P1)

A single web app (Streamlit or a small FastAPI + Leaflet front-end) with four views:
1. **Map:** existing stations, demand-potential heatmap (H3 cells), ranked candidate sites, transformer zones coloured by headroom.
2. **Investment:** ranked list with filters (charger type, budget), score breakdown, portfolio result vs greedy baseline.
3. **Operations:** one hub, 24h timeline of load, PV, price, transformer loading; controller vs uncontrolled baseline.
4. **Agent log:** decisions, alerts, human-review queue, each linked to its predictions.

**Scenario slider (P2):** EV-adoption multiplier and number of new sites → re-run planning and grid check, compare KPIs.

---

### 10. Repository and reproducibility (P0)

- Public GitHub repo, commits throughout the 24h.
- `README` with setup, data download (API keys documented), and one-command run.
- `make data`, `make train`, `make eval`, `make run`: `make eval` regenerates every number and plot in the presentation.
- Fixed random seeds, pinned dependencies, saved model artefacts.
- `DATA_SOURCES.md` with sources, licences and what is synthetic.

---

### 11. Explicitly out of scope

- A learned world model of the *whole* environment (city, adoption, grid) and RL for planning/portfolio decisions. Only the limited hub-level version in section 5c is kept, as an optional extra.
- Autonomous agents that discover new infrastructure on the web, or monitor EV adoption.
- Real PPC grid data, real competitor pricing, multi-city deployment.
- Live connection to real chargers (the schedule is produced in a standard format, not sent to hardware).

---

### 12. Mapping to the PPC judging criteria

| Criterion (pts) | Covered by |
|---|---|
| Idea and relevance (25) | Links PPC's charging business and distribution grid; concrete outputs for both teams. |
| ML quality (25) | Model A and B, separate test sets, baselines, time-based and leave-one-city-out validation, error analysis. |
| Robustness (10) | Section 7: validation, fallbacks, confidence thresholds, human-review queue, stress test. |
| Agent (25) | Section 6: one automatic pipeline from data to report, schedule and alerts; decision layer in section 5. |
| Explainability (10) | Section 8: SHAP, score breakdowns, binding constraints, decision log. |
| Demo and repo (5) | Section 10. |

### 13. Cut order if time runs short

0. Optional extra from section 5c (world model + RL) — not started unless everything else works
1. Scenario slider, LLM summary (P2)
2. Battery storage in the controller (P2)
3. Portfolio integer program → keep greedy top-N (P1)
4. Model B → transparent heuristic site score, with the reason stated (P1)
5. Web UI → notebook + generated reports (P1)

Model A, the grid check, the operations controller vs baseline, the agent pipeline, robustness and explainability are never cut.
