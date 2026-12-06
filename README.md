# GridSight

> 🥈 **2nd place at SmartHack 2026 — PPC challenge.**

GridSight is an AI agent for EV charging infrastructure in Bucharest. One pipeline answers two questions:

1. **Planning:** where should the next charging hubs go, given demand, existing stations, budget and grid headroom?
2. **Operations:** how should a hub share its power over the next 24 h so drivers get their energy, costs drop and
   the transformer is not overloaded?

## How it works

| Step | What | Code |
|---|---|---|
| Perceive | Load and validate inputs; bad rows are flagged, never silently dropped | `agent/real_data.py`, `agent/validation.py` |
| Forecast | LightGBM quantile forecast (P10/P50/P90) of hourly energy per site | `models/lgbm.py` |
| Simulate | pandapower grid check: transformer loading, voltage, headroom | `grid/network.py` |
| Decide | Receding-horizon LP charging schedule; site scoring and ILP portfolio selection | `ops/`, `planning/` |
| Explain | SHAP per forecast, binding constraint per schedule, score breakdown per site | `explain/` |
| Act | Schedule, alerts, investment report, human-review queue | `agent/outputs.py` |

A Streamlit dashboard shows it all: a demand/candidate-site **Map**, a live **Investment** portfolio solver,
**Operations** (LP controller vs uncontrolled charging, optional learned hub world model) and an **Agent log**
with alerts, decisions and the human-review queue.

**Data:** real Palo Alto charging sessions and weather; real Bucharest stations, POIs, roads, population and solar.
The distribution grid is synthetic (PPC grid data is not public). Sources and licences: [DATA_SOURCES.md](DATA_SOURCES.md).

## Run it

Needs Python 3.11+ on Linux/macOS/WSL.

```bash
make setup     # create .venv with all dependencies
make data      # download processed data (needs the GitHub CLI `gh`, logged in)
               # or: make data FETCH=1  to re-fetch from the public sources (~2 min, no keys)
make train     # train the forecast model (~7 min)
make eval      # test metrics + full pipeline run, rebuilds reports/
make app       # dashboard at http://localhost:8501
```

Without real data, every command falls back to synthetic data, so a clean clone works offline (`make setup && make app` is
enough for a demo). Other targets: `make run` (pipeline only), `make check` (lint + tests), `make stress`
(bad/missing-data scenarios), `make world-train` (hub world model, see [docs/world_model.md](docs/world_model.md)).

Outputs go to `outputs/`; model and evaluation reports to [reports/](reports/README.md).

## More

- Scope: [GridSight_revised.md](GridSight_revised.md)
- Data releases: [docs/data-release.md](docs/data-release.md)
- Contributor and agent workflow: [AGENTS.md](AGENTS.md)

Data attribution: City of Palo Alto open data (ODC PDDL); © OpenStreetMap contributors (ODbL 1.0); Open Charge Map
(CC BY 4.0); GHSL GHS-POP R2023A, EC JRC (CC BY 4.0); Open-Meteo.com (CC BY 4.0); PVGIS © European Communities.
