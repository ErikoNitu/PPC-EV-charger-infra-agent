# Linear backlog (imported into team Grid_sight_2026, key GRI; tickets GRI-5 to GRI-41)

Workflow states: Backlog → Ready → In Progress → In Review → Done (+ Blocked). Labels: ws:*, model:haiku|sonnet, P0|P1|P2, data-blocked.
PRs are opened by agents; a human approves and merges. Create one ticket per row; expand acceptance criteria from the plan.


## Phase 0 — Foundations (H0–H2), sequential, critical path

| ID | Task | Agent | Pri | Deps |
|---|---|---|---|---|
| T0.1 | Repo skeleton, Makefile targets, CI, branch protection, PR/issue templates, `AGENTS.md`, `.claude/agents/` definitions | orchestrator | P0 | — |
| T0.2 | Contracts + validators + `configs/` (splits, thresholds, assumptions, seeds) | orchestrator, lead approves | P0 | T0.1 |
| T0.3 | Synthetic generator for all contracts + e2e smoke test skeleton | orchestrator (Sonnet) | P0 | T0.2 |
| T0.4 | Create all issues from this plan, labels, board | builder (Haiku) | P0 | T0.2 |
| H0.1 | API keys registered, secrets set | human | P0 | — |

## Phase 1 — Parallel build on synthetic data (H2–H8), up to 5–6 agents at once

| ID | Task | Agent | Pri | Deps |
|---|---|---|---|---|
| D1–D3 | Session fetchers: ACN-Data, Palo Alto, Boulder, Dundee | data-fetcher (Haiku), one each | P0 | T0.2 |
| D4 | Stations: OpenChargeMap + OSM, Bucharest + training cities | data-fetcher (Haiku) | P0 | T0.2 |
| D5 | OSM POIs/roads per H3 cell | ml-engineer (Sonnet) | P1 | T0.2 |
| D6 | Population grid per H3 cell | data-fetcher (Haiku) | P1 | T0.2 |
| D7 | Weather, PVGIS, prices | data-fetcher (Haiku) | P0 | T0.2 |
| D8 | Data-fetch GitHub workflow + release publishing | builder (Haiku) | P0 | T0.1 |
| G1 | pandapower network, zone mapping, base-load profiles | optimizer-engineer (Sonnet) | P0 | T0.3 |
| G2 | Grid check (loading, voltage, headroom, violations) | optimizer-engineer (Sonnet) | P0 | G1 |
| M1 | Model A features + baselines (seasonal naive, hour-of-week mean) | ml-engineer (Sonnet) | P0 | T0.3 |
| O1 | Hub simulator replaying sessions + uncontrolled / equal-share baselines | optimizer-engineer (Sonnet) | P0 | T0.3 |
| O2 | KPI functions | builder (Haiku) | P0 | T0.2 |
| A1 | Pipeline runner skeleton + decision log + output writers, wired to stubs | integrator (Sonnet) | P0 | T0.3 |

## Phase 2 — Real models and decision layer (H8–H14)

| ID | Task | Agent | Pri | Deps |
|---|---|---|---|---|
| D9 | Harmonisation, cleaning, `site_hourly`, data-quality report | ml-engineer (Sonnet) | P0 | D1–D3 |
| M2 | Model A LightGBM quantile training + evaluation vs baselines (time split from config) | ml-engineer (Sonnet) | P0 | M1, D9 |
| M3 | Model B features/labels, leave-one-city-out evaluation, heuristic fallback | ml-engineer (Sonnet) | P1 | D4–D6, D9 |
| P1 | Site scoring + financial assumptions + feasibility from grid check | optimizer-engineer (Sonnet) | P0 | G2, T0.2 |
| P2 | ILP portfolio + greedy baseline | optimizer-engineer (Sonnet) | P1 | P1 |
| O3 | Receding-horizon LP controller with P90 headroom | optimizer-engineer (Sonnet) | P0 | O1, G2 |
| A2 | Validation layer, fallbacks, confidence thresholds, human-review queue | integrator (Sonnet) | P0 | A1 |
| T2.x | Test-writer passes on merged Phase 1 modules | test-writer (Haiku) | P0 | merged PRs |

## Phase 3 — Explainability, outputs, UI (H14–H19)

| ID | Task | Agent | Pri | Deps |
|---|---|---|---|---|
| M4 | Error analysis (holidays, low-traffic sites, ramps, gaps) + one fix attempt with before/after | ml-engineer (Sonnet) | P0 | M2 |
| X1 | SHAP for Model A/B, similar-station lookup, binding-constraint explanations into decision records | ml-engineer (Sonnet) | P0 | M2, O3, P1 |
| A3 | Final outputs: investment report, schedule export, alerts | builder (Haiku) | P0 | A2, P1, O3 |
| A4 | Stress-test scenarios (bad data, missing data) as runnable configs | builder (Haiku) | P0 | A2 |
| U1 | Streamlit: map + investment views | ml-engineer or integrator (Sonnet) | P1 | P1 |
| U2 | Streamlit: operations + agent log views | builder (Haiku) | P1 | O3, A2 |
| O4 | Battery in controller | optimizer-engineer (Sonnet) | P2 | O3 |
| U3 | Scenario slider | builder (Haiku) | P2 | U1 |

## Phase 4 — Reproducibility, docs, optional extra (H19–H22)

| ID | Task | Agent | Pri | Deps |
|---|---|---|---|---|
| R1 | `make eval` regenerates every number and figure in `reports/` | integrator (Sonnet) | P0 | G3 |
| R2 | README (setup → data → train → eval → run → app), `DATA_SOURCES.md` | builder (Haiku), human reviews | P0 | G3 |
| R3 | Clean-clone reproduction test following only the README | test-writer (Haiku), fresh worktree | P0 | R1, R2 |
| E1–E3 | Optional 5c: grid surrogate, gym env + PPO + shield, shooting-MPC, comparison table | ml-engineer (Sonnet) | extra | only if G3 is fully green and agents are free |

## Phase 5 — Freeze and demo (H22–H24)

| ID | Task | Agent | Pri | Deps |
|---|---|---|---|---|
