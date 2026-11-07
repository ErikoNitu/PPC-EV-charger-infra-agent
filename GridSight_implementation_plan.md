# GridSight — Implementation Plan & Agent Workflow
Smarthack XI 2026, PPC track. Companion to `GridSight_revised.md` (product scope, P0/P1/P2 tags).

> Audience: the human team and the orchestrator agent. Worker agents receive one GitHub issue each plus `AGENTS.md`; they do not need to read this whole file.
> Times are relative to the start of building: **H0 = moment the repo is created**, H24 = submission.

---

## 1. Operating model in one paragraph

One **orchestrator** (a Claude Code session, Sonnet or Opus, supervised by a human lead) owns the plan, the contracts and the merge queue. **Worker agents** (Haiku or Sonnet, depending on the task) each take one GitHub issue, work in their own git worktree on a feature branch, write tests, push, and open a PR. A **reviewer agent** (Sonnet, never the PR's author) reviews every PR; CI must be green; the human lead (or the orchestrator, for low-risk PRs) merges. `main` is always runnable. Work is parallelised by giving every workstream its own directory, and everything they share goes through contracts frozen in Phase 0.

---

## 2. Roles

### Humans (adapt to team size)
| Role | Responsibilities |
|---|---|
| **Lead / merger** | Approves contracts, merges P0-critical PRs, resolves conflicts, decides cuts at gates. |
| **ML owner** | Reviews models, splits, metrics and error analysis; guards against leakage and test-set tuning. |
| **Data & accounts** | Registers API keys (ACN-Data, OpenChargeMap, ENTSO-E if used), stores them as GitHub secrets / local `.env`, unblocks `data-blocked` issues. |
| **Demo & pitch** | Slides, demo script, rehearsal; works with the UI and report outputs from H14 onwards. |

### Agents
| Agent | Model | Used for | Never does |
|---|---|---|---|
| **orchestrator** | Sonnet (Opus if available) | Breaks plan into issues, assigns models, sequences work, runs gates, files bug issues, keeps the plan in sync. | Writes large features itself. |
| **data-fetcher** | Haiku | Download/ingest scripts for one source, mapping into a fixed schema, manifest entry, tests on a sample. | Cleaning logic across sources, schema changes. |
| **ml-engineer** | Sonnet | Features, Model A/B, baselines, evaluation, error analysis, grid surrogate (5c). | Changing the test split or eval config. |
| **optimizer-engineer** | Sonnet | Grid simulation, LP controller, ILP portfolio, site scoring. | — |
| **integrator** | Sonnet | Agent pipeline (`run` command), decision log, robustness layer, end-to-end tests, periodic full runs on real data. | — |
| **builder** | Haiku | Well-specified glue: KPI functions, exporters, report templates, plots, Streamlit sub-views, README/DATA_SOURCES. | Algorithms, contracts, evaluation. |
| **test-writer** | Haiku | Extra unit tests, fixtures, schema tests for merged modules. | Modifying production code beyond trivial fixes. |
| **reviewer** | Sonnet | Reviews PRs against the issue's acceptance criteria, contracts, AGENTS.md rules, leakage checklist. | Approving its own PRs. |

**Model choice rule:** Haiku gets tasks whose output is fully determined by the issue (fixed schema, fixed function list, clear tests). Anything involving modelling choices, optimisation, geospatial joins, cross-module integration or evaluation goes to Sonnet. Contracts are written by the orchestrator only, with lead approval.

**Escalation:** a Haiku task that fails CI twice or exceeds ~45 min is reassigned to Sonnet. A Sonnet task stuck for ~90 min, or one that wants to change a contract, goes to the human lead.

---

## 3. Tooling setup

- **Repo:** public GitHub repo from H0 (the rules require a public repo with commits throughout the 24h).
- **Agents:** Claude Code, with subagent definitions in `.claude/agents/` (one per agent type, model set in each definition's frontmatter). Each worker runs in its own **git worktree** so parallel agents never share a working directory. Alternative for unattended work: Claude GitHub Action triggered by an issue label; use only if local sessions become the bottleneck.
- **Task queue:** GitHub Issues with labels:
  - `ws:data`, `ws:grid`, `ws:model`, `ws:plan`, `ws:ops`, `ws:agent`, `ws:ui`, `ws:repro`, `ws:extra`
  - `model:haiku` / `model:sonnet`
  - `P0` / `P1` / `P2`
  - `status:ready` / `status:in-progress` / `status:blocked` / `data-blocked`
- **Board:** GitHub Projects board with columns Ready → In progress → In review → Merged, so the team sees state at a glance.
- **CI (GitHub Actions)**, on every PR: lint + format check, type check on contract modules, unit tests, end-to-end smoke test on the synthetic dataset. Target under 3 minutes. CI never downloads real data and never needs secrets.
- **Data fetch workflow:** a manually triggered GitHub Actions job that runs all fetchers with the repo secrets and publishes the processed parquet files as a **GitHub Release asset** (versioned, e.g. `data-v1`, `data-v2`). Everyone, human or agent, pulls data from the release. This avoids each agent needing API keys or open network access, and it makes the jury's reproduction path one command.
- **Branch protection on `main`:** PR required, CI green required, 1 approval (reviewer agent or human), no force-push.

---

## 4. Repository layout (directory ownership)

Each top-level package has one owning workstream; an agent edits files outside its own directory only if its issue says so.

| Path | Owner workstream | Content |
|---|---|---|
| `gridsight/contracts/` | orchestrator only | Data schemas, shared types, config loading. Frozen after Phase 0; changes only via a `contract-change` PR approved by the lead. |
| `gridsight/data/` | ws:data | One fetcher module per source, harmonisation, cleaning, data-quality report. |
| `gridsight/synthetic/` | orchestrator (Phase 0) | Synthetic generator producing tiny valid versions of every dataset. |
| `gridsight/features/` | ws:model | Feature engineering for Model A and Model B. |
| `gridsight/models/` | ws:model | Baselines, Model A, Model B, training, evaluation, SHAP. |
| `gridsight/grid/` | ws:grid | pandapower network, zone mapping, base load, grid check; surrogate (5c). |
| `gridsight/planning/` | ws:plan | Site scoring, financial assumptions, ILP portfolio, greedy baseline. |
| `gridsight/ops/` | ws:ops | Hub simulator, baselines, LP controller, KPIs, battery. |
| `gridsight/agent/` | ws:agent | Pipeline runner, validation layer, decision log, human-review queue, outputs (reports, schedules, alerts). |
| `gridsight/extra/` | ws:extra | Optional 5c: gym env, PPO, shooting-MPC. |
| `app/` | ws:ui | Streamlit app. |
| `configs/` | orchestrator | City, bounding boxes, splits, thresholds, financial assumptions. |
| `tests/` | mirrors packages | Unit tests per package, `tests/e2e/` for the pipeline. |
| `reports/` | ws:repro | Generated eval figures and tables (produced by `make eval`, not hand-made). |
| `data/` | — | Gitignored except `data/manifest.yaml` and `data/samples/` (tiny fixtures). |

Root files: `README.md`, `DATA_SOURCES.md`, `AGENTS.md`, `Makefile` (targets `setup`, `data`, `train`, `eval`, `run`, `app`, `test`, `check`), PR template, issue templates.

---

## 5. Contracts (frozen in Phase 0)

The orchestrator writes these as schema definitions with validators, plus a one-page `contracts/README`. Every module consumes or produces only these.

| Contract | Key fields | Producer → Consumer |
|---|---|---|
| `sessions` | session_id, source, city, site_id, station_id, connect_ts, disconnect_ts, done_charging_ts, kwh_delivered, kwh_requested (nullable), requested_departure_ts (nullable). All timestamps UTC. | data → features, ops |
| `site_hourly` | site_id, ts, energy_kwh, n_sessions, data_quality_flag | data → features |
| `stations` | station_id, city, lat, lon, max_power_kw, n_connectors, operator, source | data → features, planning, ui |
| `cells` | h3_id, city, population, POI counts per category, road density, distance to main road, existing charger count/power nearby, label_kwh (nullable) | features → models, planning |
| `weather` / `prices` / `pv_profile` | ts plus a value per series; units fixed in the schema | data → features, ops |
| `grid_zones` | h3_id → transformer_id; per transformer: rated_kva, base-load profile id | grid → planning, ops |
| `forecast` | site_id or h3_id, ts, p10, p50, p90, model_version, is_fallback | models → ops, planning, agent |
| `grid_check_result` | transformer_id, ts, loading_pct, min/max voltage_pu, headroom_kw, violation flags | grid → planning, ops, agent |
| `site_assessment` | h3_id, charger_type, score, score breakdown, npv, payback, feasibility flag, confidence | planning → agent, ui |
| `schedule` | hub_id, charger_id, ts (15-min), power_kw, binding_constraint | ops → agent, ui |
| `decision_record` | decision_id, ts, type, action, input refs, forecast refs, binding constraint, confidence, status (`auto` / `human_review`), explanation payload | agent → ui, reports |
| `config` | city, bbox, H3 resolution, train/val/test date ranges, confidence thresholds, grid limits, financial assumptions, random seeds | configs → all |

Module responsibilities are also fixed in Phase 0 as named entry points (forecaster fit / predict / explain; grid build / check; planner score / select; controller step; pipeline run). Workers implement them; they do not rename them.

**Synthetic generator (Phase 0, critical path):** produces a tiny but valid instance of every contract (a few sites, a few days, a small city grid). Every workstream develops and tests against it from H2, so nobody waits for real data.

---

## 6. Data acquisition (how agents get the datasets)

1. **Human, before or at H0:** register the ACN-Data token, the OpenChargeMap key and, if used, the ENTSO-E token; add them as repo secrets and to local `.env`.
2. **One data-fetcher (Haiku) per source**, each with its own issue: ACN-Data; Palo Alto; Boulder; Dundee; OpenChargeMap + OSM stations; OSM POIs/roads (Sonnet: geospatial work); population grid; Open-Meteo weather; PVGIS; prices (OPCOM, with ENTSO-E as fallback).
3. **Rules for every fetcher:**
   - Use only the documented public source. No URL may be guessed: the agent verifies that the download works and records the source URL, licence, retrieval date, row count and checksum in `data/manifest.yaml`.
   - Output goes through the contract validator. Raw files stay out of git; a ≤100-row sample goes into `data/samples/` for tests.
   - Fetchers are idempotent and cache raw downloads, and they read secrets only from the environment.
   - If a source is unreachable or the licence is unclear, the agent opens a `data-blocked` issue and stops; the pipeline keeps running on the synthetic fallback.
4. **Harmonisation & cleaning (Sonnet, after the fetchers):** merge the session sources into `sessions`, apply the cleaning rules (dedupe, impossible durations or energies, time zones), build `site_hourly` and write a data-quality report (dropped rows per reason). That report feeds the robustness criterion and the slides.
5. **Publishing:** the data-fetch workflow builds a `data-vN` release; `make data` downloads the latest release by default, and `make data FETCH=1` re-fetches from source.
6. **Sandbox note:** if agent sandboxes cannot reach a source, the fetch runs in the GitHub Actions workflow or on a human's machine. The agent's job is the script and its tests on the sample, not the download itself.

---

## 7. Testing strategy

| Level | What | Where |
|---|---|---|
| Contract tests | Every producer's output validates against its schema; nullable fields handled. | each package |
| Unit tests | Pure functions on fixtures (feature builders, KPIs, score breakdown, financial formulas). | each package |
| Invariant tests | No train/test time overlap and no future information in features (lags only from the past); LP schedules respect per-charger max, connection limit and departure energy; ILP respects budget and minimum distance; the shield (5c) never outputs a violating action; quantiles ordered p10 ≤ p50 ≤ p90. | models, ops, planning, extra |
| Robustness tests | Pipeline on corrupted inputs (negative kWh, departure before arrival, missing hours, NaN weather): no crash, records flagged, fallback used, human-review entries created. | agent |
| End-to-end smoke | `run` on the synthetic dataset produces a report, a schedule, alerts and a decision log; under 60 s. | `tests/e2e`, in CI |
| Real-data runs | Integrator runs the full pipeline on the latest data release at every gate and files bug issues. | outside CI |
| Reproducibility | `make eval` twice gives identical metrics (fixed seeds). | gate checks |

Test-first expectation for workers: each PR adds tests for its acceptance criteria. The reviewer rejects PRs whose behaviour is not exercised by a test.

---

## 8. Git & PR workflow for agents (content of `AGENTS.md`)

1. Take one `status:ready` issue matching your model label; set it to `status:in-progress`.
2. Create a worktree and branch from the latest `main`. Branch name: `<ws>/<issue-number>-<slug>` (e.g. `data/12-acn-fetcher`).
3. Read `contracts/README` and your issue. Edit only the paths your issue lists.
4. Commit small, often, with meaningful messages. Commit history is judged, so no single giant commit.
5. Before pushing, run `make check` (lint, types, tests); rebase on `main`.
6. Open a PR using the template: what changed, linked issue, how it was tested, metrics (for ML PRs), known limitations.
7. Address reviewer comments on the same branch. Don't open a new PR.
8. Merge method: **rebase-merge or merge commit, not squash**, so the per-commit history stays visible on `main`.
9. **Forbidden:** committing data, secrets or model binaries above a few MB; editing `contracts/` or `configs/` splits; reading the test split anywhere outside `models/evaluation`; tuning hyperparameters on the test set; force-pushing; merging your own PR; inventing data sources.
10. If blocked: comment on the issue, set `status:blocked`, stop. Don't work around a contract.

**Reviewer checklist:** acceptance criteria met; tests cover them; contracts respected; no leakage (split, features, target); no hard-coded paths or secrets; deterministic with seeds; explanation fields filled where the contract requires them; diff limited to owned paths.

---

## 9. Phases, tasks and gates

Issue IDs are plan IDs; the orchestrator creates one GitHub issue per row with the acceptance criteria expanded. "Deps" lists the IDs that must be merged first (the synthetic generator T0.3 counts as satisfying data dependencies until real data lands).

### Phase 0 — Foundations (H0–H2), sequential, critical path
| ID | Task | Agent | Pri | Deps |
|---|---|---|---|---|
| T0.1 | Repo skeleton, Makefile targets, CI, branch protection, PR/issue templates, `AGENTS.md`, `.claude/agents/` definitions | orchestrator | P0 | — |
| T0.2 | Contracts + validators + `configs/` (splits, thresholds, assumptions, seeds) | orchestrator, lead approves | P0 | T0.1 |
| T0.3 | Synthetic generator for all contracts + e2e smoke test skeleton | orchestrator (Sonnet) | P0 | T0.2 |
| T0.4 | Create all issues from this plan, labels, board | builder (Haiku) | P0 | T0.2 |
| H0.1 | API keys registered, secrets set | human | P0 | — |

**Gate G0 (H2):** CI green on `main`; synthetic data validates; every Phase 1 issue is `status:ready`. Parallel work starts only after G0.

### Phase 1 — Parallel build on synthetic data (H2–H8), up to 5–6 agents at once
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

**Gate G1 (H8):** the e2e smoke test runs the whole chain on synthetic data (stubbed models allowed); `data-v1` release exists with at least ACN-Data, stations, weather, prices and PV; blocked sources have a decision (fallback or drop).

### Phase 2 — Real models and decision layer (H8–H14)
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

**Gate G2 (H14):** the pipeline runs on real data end-to-end; Model A beats both baselines on the test split (or the gap is understood); the LP controller beats uncontrolled charging on the KPIs. Cut decisions for Model B and P2 are taken here (cut order in the scope doc §13).

### Phase 3 — Explainability, outputs, UI (H14–H19)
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

**Gate G3 (H19), feature freeze for P0/P1:** after this, only bug fixes, eval, docs and the optional extra.

### Phase 4 — Reproducibility, docs, optional extra (H19–H22)
| ID | Task | Agent | Pri | Deps |
|---|---|---|---|---|
| R1 | `make eval` regenerates every number and figure in `reports/` | integrator (Sonnet) | P0 | G3 |
| R2 | README (setup → data → train → eval → run → app), `DATA_SOURCES.md` | builder (Haiku), human reviews | P0 | G3 |
| R3 | Clean-clone reproduction test following only the README | test-writer (Haiku), fresh worktree | P0 | R1, R2 |
| E1–E3 | Optional 5c: grid surrogate, gym env + PPO + shield, shooting-MPC, comparison table | ml-engineer (Sonnet) | extra | only if G3 is fully green and agents are free |

The optional extra runs on its own branch family (`extra/…`) and merges only if it passes its stop rule (scope doc §5c) by **H22**; otherwise its results go in the slides as an experiment.

### Phase 5 — Freeze and demo (H22–H24)
- **H22:** code freeze. Tag `v1.0`. The human lead does the final merge; only demo-blocking fixes after this.
- Demo script on a fixed date and seed, with a pre-generated fallback output in case the live run fails.
- Slides built from `reports/` (no numbers typed by hand).
- Rehearse the jury questions: splits, baseline gap, error analysis, why LP, what is synthetic.

---

## 10. Concurrency and coordination rules for the orchestrator

- At most **5–6 worker agents** at once (plus the reviewer); more causes merge churn and review backlog.
- Prefer giving parallel agents tasks in **different directories**. Two agents in the same package at once need disjoint files listed in their issues.
- **Merge order** follows dependencies; after each merge to `main`, in-flight branches rebase before opening or updating PRs.
- **Every ~2h** (and at each gate), the integrator runs the pipeline on the latest data release, posts metrics in a pinned "Status" issue and files bug issues.
- The orchestrator keeps the pinned Status issue current: gate status, blocked issues, cuts taken, current metrics. This is what the humans read.
- **Contract changes:** only via a `contract-change` PR by the orchestrator, approved by the lead, followed by notifying the open branches that touch the affected contract.
- **Cost control:** default to Haiku when the issue is fully specified; re-run with Sonnet only on escalation. The reviewer is always Sonnet.

---

## 11. Risks and mitigations

| Risk | Mitigation |
|---|---|
| A data source is down, rate-limited or needs approval | Synthetic fallback from H2; `data-blocked` issue; multiple session sources so one failure is not fatal. |
| Agents invent APIs or dataset URLs | Manifest with verified URL + checksum required; the reviewer checks that the fetcher ran on a sample. |
| Leakage or test-set tuning by agents | Split fixed in config, test split readable only in evaluation, invariant tests, ML owner reviews every ML PR. |
| Merge conflicts from parallel agents | Directory ownership, frozen contracts, small PRs, rebase rule, concurrency cap. |
| Integration happens too late | E2E smoke test exists from H2 on stubs; real-data runs every 2h. |
| Model B transfers poorly to Bucharest | Leave-one-city-out shows it early (G2); heuristic fallback is pre-planned. |
| LP or ILP solver too slow | Small hub, 15-min steps, 24h horizon; CBC time limit with greedy fallback. |
| Commit history looks artificial | Small commits throughout, no squash merges, work starts in the public repo at H0. |
| Optional RL eats core time | Starts only after G3 and is hard-stopped at H22. |

---

## 12. Definition of done (submission checklist)

- [ ] Public repo with a commit history spread across the 24h; `v1.0` tag.
- [ ] `make setup && make data && make train && make eval && make run` works on a clean clone following the README.
- [ ] Model A beats its baselines on a separate test split; error analysis in `reports/`.
- [ ] Model B with leave-one-city-out results, or the documented heuristic fallback.
- [ ] LP controller vs uncontrolled / equal-share KPI table; site ranking (and portfolio vs greedy, if kept).
- [ ] Agent run produces an investment report, a charging schedule, alerts, a decision log and a human-review queue.
- [ ] Stress-test scenarios demonstrated.
- [ ] Explanations attached to every decision record.
- [ ] `DATA_SOURCES.md` lists every source, licence and what is synthetic.
- [ ] Slides and demo script use only numbers generated by `make eval`.
