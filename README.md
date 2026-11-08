# GridSight

An AI agent for EV charging infrastructure in Bucharest (Smarthack XI 2026, PPC track). It answers two questions
with one pipeline:

1. **Planning:** where should the next charging hubs go, given demand, existing stations, a budget and grid headroom?
2. **Operations:** how should one hub share its charging power over the next 24 h so drivers get their energy,
   costs drop and the transformer is not overloaded?

Scope: [GridSight_revised.md](GridSight_revised.md). Data and licences: [DATA_SOURCES.md](DATA_SOURCES.md).
Generated results: [reports/](reports/README.md).

## Quick start

Needs Python 3.11+ on Linux/macOS/WSL.

```bash
make setup                 # .venv with all dependencies
make data                  # pull the newest data-vN release into data/processed/ (needs the GitHub CLI `gh`, logged in)
# or, instead of `make data`: make data FETCH=1  re-fetches from the sources (about 2 minutes, no keys needed)
make train                 # tune Model A on validation, save the model (about 7 minutes)
make eval                  # test-set metrics, full pipeline run, rebuild reports/
make app                   # dashboard at http://localhost:8501
```

### Data release

`make data` needs the [GitHub CLI](https://cli.github.com) (`gh`) logged in to an account that can read this repository.
It downloads the processed parquet files of the newest `data-vN` release (`DATA_TAG=data-v1 make data` for a
specific one), checks `SHA256SUMS`, and writes them to `data/processed/`. The release holds sessions (Palo Alto),
weather and PV profile, stations (OSM, plus OpenChargeMap when the key was set), OSM POIs and roads, and GHSL
population. It does **not** contain OPCOM prices (internal use only, `WITH_OPCOM=0`). Without them the pipeline
uses a flat default price of 110 EUR/MWh and flags it in the run notes: ENTSO-E prices are not read by the
pipeline yet, so they are not used even when `ENTSOE_API_TOKEN` is set. Maintainers publish a release with the
data-fetch workflow ([docs/data-release.md](docs/data-release.md)).

Data attribution: contains data from the City of Palo Alto open data portal (ODC PDDL); (c) OpenStreetMap
contributors (ODbL 1.0); Open Charge Map and its contributors (CC BY 4.0), with providers Voltrelli and EV PLUG
(CC0 by data sharing agreement); GHSL GHS-POP R2023A, European Commission JRC (CC BY 4.0); weather data by
Open-Meteo.com (CC BY 4.0); PVGIS (c) European Communities, 2001-2026. Licences: [DATA_SOURCES.md](DATA_SOURCES.md).

`make run` re-runs only the pipeline. Without `make data FETCH=1`, every command falls back to synthetic data, so
the repo works on a clean clone without network access (this is what CI runs).

Optional API keys, read from the environment only (e.g. `set -a; source .env; set +a`, `.env` is gitignored):
`ACN_DATA_TOKEN` (ACN-Data sessions), `OPENCHARGEMAP_KEY` (station power ratings), `ENTSOE_API_TOKEN` (price
fallback). None is needed for the default run.

## What the pipeline does

`python -m gridsight.run --date 2025-06-12 --data-dir data/processed` runs end to end with no manual step:

| Step | What | Code |
|---|---|---|
| Perceive | Load and validate inputs; bad rows are flagged, never silently dropped | `agent/real_data.py`, `agent/validation.py` |
| Estimate | Model A: LightGBM quantile forecast (P10/P50/P90) of hourly energy per site | `models/lgbm.py` |
| Simulate | pandapower grid check: transformer loading, voltage, headroom | `grid/network.py` |
| Decide | Receding-horizon LP charging schedule with a P90 reserve vs uncontrolled charging; site scoring and ILP portfolio vs greedy | `ops/lp_controller.py`, `agent/operations.py`, `planning/` |
| Act | Schedule (CSV), alerts, investment report, human-review queue | `agent/outputs.py` |
| Explain | SHAP attributions per forecast, binding constraint per schedule, score breakdown per site | `explain/` |

Outputs land in `outputs/`: `schedule.csv`, `forecast.csv`, `ops_kpis.csv`, `grid_check_result.csv`,
`site_assessment.parquet`, `investment_report.md`, `alerts.json`, `decision_log.json`, `review_queue.json`, `report.md`.

## Dashboard

`make app` first fills in any missing file the dashboard reads (`app/prepare_outputs.py`), then opens the dashboard:

- **Real data present** (`data/processed/palo_alto/site_hourly.parquet`, from `make data FETCH=1`): it runs the real
  pipeline, the same command as `make run`. This needs the trained Model A (`make train`). Without it, `make app`
  stops with a message and writes nothing.
- **No real data** (clean clone, CI): it writes synthetic demo outputs (`python -m app.demo_outputs`).
- **Outputs already present:** it does nothing.

Every page shows a banner when the loaded run is synthetic (`run_meta.json` missing or `mode` not `real`).

The pages below are read from `outputs/` (the **Run agent** button re-runs the pipeline):

- **Map:** demand per H3 cell, existing stations, synthetic transformer zones coloured by headroom, ranked candidate
  sites, and a detail panel with the score breakdown, financials and the terms behind the demand estimate.
- **Investment:** the portfolio re-solved live (integer program or greedy top-N) for a chosen budget, number of
  sites and charger types; financial assumptions are editable and feed NPV, payback and score.
- **Operations:** LP controller vs uncontrolled charging at the hub: KPIs, hub power, transformer loading,
  day-ahead prices, a per-charger timeline, why each window was constrained, and CSV/JSON schedule export.
- **Agent log:** the run's stages and timings, alerts by severity, the human-review queue (decisions are recorded
  in `outputs/human_actions.json`), input checks, and every decision with its constraint and SHAP attributions.

**Dashboard controls:** “Add to plan” pins a candidate in the Investment portfolio; the same budget, spacing,
charger-type and transformer constraints still apply. Remove a pinned site in Investment if it conflicts with
edited assumptions. Financial settings survive page navigation, and the investment download reflects the
currently displayed method, portfolio and assumptions. Charger-specific tariffs are editable separately from
the default tariff. “Send to human review” adds the candidate to Agent log; an override requires a reason.
Reviews and manual plan choices belong to the current run, so an approval never carries over to a new run that
reuses a decision ID. The full action history stays in `human_actions.json`; legacy entries without a run ID
remain in the audit file but do not resolve current reviews. Review actions do not dispatch commands to hardware.

The Operations controller selector updates the timeline, explanation and CSV/JSON exports as well as the KPIs.
Older runs without `schedule_uncontrolled.csv` need a rerun to enable the uncontrolled timeline and exports.
“Run agent” regenerates a consistent demo bundle when no real data is present. Pipeline generation failures
preserve the previous results; successful reruns remove obsolete pipeline files while keeping saved models and
the human audit history.

To use a separate output directory, run `GRIDSIGHT_OUTPUT_DIR=/path/to/run make app`. The site assessment defaults
to that directory too; `GRIDSIGHT_SITE_ASSESSMENT` optionally overrides its path (`.parquet` or `.csv`). Startup
and “Run agent” use the same paths. The dashboard reflows on tablet and phone screens; wide tables scroll inside
their cards rather than widening the page.

## Models and evaluation

- **Model A (day-ahead site demand).** Trained on 3 years of real Palo Alto sessions (11 sites). Time-based
  splits in `configs/default.yaml`: train 2017-10 to 2019-06, validation 2019-Q3, test 2019-Q4. The COVID
  lockdown quarter (2020-Q2, demand -80%) is reported separately as a stress window. Baselines: seasonal naive
  and hour-of-week mean. Metrics: pinball loss, MAE, WAPE, P10–P90 coverage. See [reports/model_a.md](reports/model_a.md).
- **Error analysis** by slice (holidays, low-traffic sites, ramp-ups, data gaps) with a holiday-calendar fix:
  `make error-analysis` writes [reports/error_analysis_palo_alto.md](reports/error_analysis_palo_alto.md).
- **Site demand (Model B).** A learned model needs several cities with both stations and sessions; only one is
  available, so a leave-one-city-out estimate would not be honest. The pipeline uses the scope document's
  transparent fallback: a weighted POI/road/population score, anchored on real Palo Alto site energy and reduced
  by nearby competition (`planning/heuristic_demand.py`). Its confidence is discounted in every decision.

## Optional hub world model

The world model combines learned transformer loading/voltage with exact energy accounting. The
**Operations** page loads a trained model for interactive charging-cap comparisons: energy delivered,
remaining energy, transformer loading and voltage, with an optional pandapower check and CSV export.
It uses a hypothetical energy queue; individual vehicle arrivals and deadlines remain in the LP controller.

The app discovers `world_model_gpu/` or `world_model/` inside its output directory, preferring the GPU-trained
artifact. Set `GRIDSIGHT_WORLD_MODEL_DIR=/path/to/model make app` to use another directory. Inference runs
on CPU, including for GPU-trained weights; neural artifacts need the `[world]` extra on the app host.
Until a model is trained, Operations shows setup instructions and its existing schedule view still works.

An optional PyTorch ensemble supports NVIDIA training, varying power factor/supply voltage, batched rollouts,
and model-disagreement estimates. See [the RTX 5070 setup and training guide](docs/world_model.md).
The original CPU workflow remains `make world-train`, `make world-eval`, `make world-demo`; it uses
LightGBM and writes to `outputs/world_model/`. Both backends evaluate unseen simulated days against a baseline.

For session-aware previews, run `make world-sessions-train` on the existing processed Palo Alto sessions,
then select **Predicted vehicle sessions** in Operations. It learns arrival counts and samples joint
historical dwell/energy proxies. Both charging caps share the same vehicles; charging respects each
arrival and departure, with separate departed-unmet and pending-energy results. Validation selects between
learned arrivals and a seasonal baseline. Existing grid artifacts work unchanged. Setup and limitations
are in the [session upgrade guide](docs/world_model.md#session-aware-upgrade-train-on-existing-sessions).

## Robustness

Input validation and cleaning with logged reasons, fallback to a baseline forecast when the model fails or history
is too short, low-confidence decisions routed to a human-review queue, and runnable stress scenarios for bad and
missing data (`make stress`, [docs/stress_scenarios.md](docs/stress_scenarios.md)).

## What is real and what is not

Real: Palo Alto sessions and weather, Bucharest stations, POIs, roads, population, prices and solar.
Synthetic: the distribution grid (PPC data is not public). Transplanted: the operations hub replays a Palo Alto
site in Bucharest time, because no public Romanian session data exists. Details in [DATA_SOURCES.md](DATA_SOURCES.md).

## Development

`make check` runs ruff and the test suite (tests never use the network). Contributor and agent workflow:
[AGENTS.md](AGENTS.md). Data releases: [docs/data-release.md](docs/data-release.md).

### Developer tools

The agents' code-review-graph MCP server is optional and not part of `make setup`. `.mcp.json` holds machine-specific
paths, so it is not tracked. To enable it:

```bash
make setup                                   # if you have not done it yet
.venv/bin/pip install -e ".[graph]"          # installs code-review-graph (PyPI) with its console script
cp .mcp.json.example .mcp.json               # local copy, gitignored
source .venv/bin/activate                    # or set "command" in .mcp.json to /absolute/path/.venv/bin/code-review-graph
```

The example runs `code-review-graph serve` from `PATH`, so start Claude Code from the activated venv, or point
`command` at the absolute path of the console script. Without the file, the graph tools are simply unavailable and
agents fall back to reading the source.
