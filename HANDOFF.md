
# GridSight (smarthack) handoff, written 2026-11-07

I was acting as orchestrator: dispatching worker subagents per Linear ticket, checking their PRs, filing bugs. The user (Eriko) merges every PR; I never merge. Read [[feedback-no-pr-attribution]], [[feedback-autonomy-in-repo]] and [[github-pr-workflow]] first.

## Where things stand
- Repo: ErikoNitu/smarthack-energy-bot, branch `master`. PRs #1 to #39 are merged. **PR #40 (GRI-32, A3 final outputs) is open and ready**: branch `agent/GRI-32-final-outputs` at `b07a76e`, master already merged into it, `make check` 458 passed / 1 skipped. Waiting on the user to merge.
- Linear team `GRI` (Grid_sight_2026), tickets GRI-5 to GRI-50. Merged work is Done (Linear closed most automatically on merge; I did not verify GRI-30, 31, 35, 36 after their merges). GRI-32 is In Review.
- Built and merged: contracts and validators, synthetic generator, pipeline runner and decision log (A1), validation layer and review queue (A2), stress scenarios (A4), grid network and grid check (G1, G2), hub simulator and baselines (O1), KPIs (O2), LP controller with P90 headroom (O3), battery (O4), site scoring (P1), ILP portfolio (P2), Model A features, baselines and LightGBM quantile training (M1, M2), error analysis with a holiday-calendar fix (M4), explanations (X1), Streamlit dashboard with map, investment, operations and agent-log tabs (U1, U2), data fetchers (D4 stations, D5 OSM, D6 population, D7 weather/PVGIS/prices, D8 workflow, D1 ACN token-gated), harmonisation (D9), test-writer pass and 5 bug fixes.

## Not done yet (in rough priority)
1. **GRI-49 (I1, Urgent, Backlog)**: `gridsight/run.py` still uses a stub forecast and stub schedule. Wire in the real Model A, LP controller, site planner and explainer. Start only after #40 is merged (several PRs edited run.py).
2. **GRI-24 (M3, Model B)**: blocked on the user's choice of **training cities**. `configs/default.yaml` lists only Bucharest, so leave-one-city-out needs a `cities` list (config change, needs user approval). ACN sessions are Pasadena.
3. **GRI-50 (bug, Backlog)**: a pandapower power flow that fails to converge (30 kVA) aborts planning instead of marking the site infeasible.
4. **GRI-37 (U3 scenario slider)**, **GRI-38 (R1 `make eval` regenerates everything in reports/)**, **GRI-39 (R2 README + DATA_SOURCES.md)**, **GRI-40 (R3 clean-clone test)**, GRI-41 (E1 to E3 optional extras).
5. `make eval` needs `outputs/model_a/best_params.json` from `make train` first (raw traceback otherwise). Handle in R1: clear error or dependency on train.
6. Add a US holiday calendar before reusing the M4 calendar fix on ACN data (it only has Romanian fixed-date holidays).

## Running now
- A background ACN-Data pull (`python -m gridsight.data.fetch_acn_data --out data/processed --cache-dir data/raw/acn`), started from an old worktree. About 436 pages cached out of 1,260+ for Caltech alone (plus jpl and office001); it slowed to a crawl. Output goes to the gitignored `data/`. It resumes from the cache, so it can be restarted from the main checkout (the fetcher is on master now). I offered to parallelise it or cap it to Caltech and a recent window; the user hasn't answered. When it finishes: run D9 harmonisation on it and retrain M2 on real sessions (every metric so far is on synthetic data).
- No worker subagents should be running. The GRI-32 worker kept re-sending its report; the user resumed it a few times. Ignore repeats.

## Decisions waiting on the user
- Training cities for Model B (above).
- API keys: ACN token is in `/home/student/Hackathons/smarthack/.env` as `ACN_DATA_TOKEN=...` (gitignored). **The raw token was accidentally printed in the transcript once, so suggest rotating it.** Still missing: `OPENCHARGEMAP_KEY`, `ENTSOE_API_TOKEN` (docs say ENTSOE_TOKEN; the fetcher reads ENTSOE_API_TOKEN, mismatch to fix). GitHub secrets for the data-fetch workflow also need setting. This is ticket GRI-9 (human).
- Licence calls: OPCOM prices (non-commercial internal use only, so don't publish in public releases), Dundee ("No License Provided"), PVGIS (unconfirmed), OpenChargeMap third-party records. Palo Alto and Boulder have no usable source or mapping; only ACN works for real sessions.
- Config values nobody has approved (placeholders): planning budget 100k EUR / max 3 sites / 600 m spacing, battery 100 kWh / 50 kW / 90%, finance defaults (0.25 EUR/kWh, 5% opex, 0.35 utilisation), score weights.

## Rules and preferences
- Never merge PRs, never force-push, no pushing to master (ruleset: PR required, 0 approvals, CI not enforced). Don't edit `gridsight/contracts/` or config splits without approval.
- No Claude/AI attribution anywhere: no `Co-Authored-By`, no "Generated with" in commits or PR bodies.
- Act without asking inside the repo. Confirm only for repo-level GitHub settings or rewriting master history.
- Permissions: the user copied an allowlist into `.claude/settings.local.json`. I can't edit my own permission settings (blocked as self-modification).
- Workers: one ticket per PR, branch from latest origin/master, commits prefixed `GRI-n:`, `make check`, `gh pr create` with the repo template, ticket to In Review (state id `79c4b15b-6f8c-4cef-94bb-502a51201601`) with a comment of PR link and results.

## Gotchas that bit us
- CI installs only `pip install -e ".[dev]"` on a clean machine. Any new dependency must be in `pyproject.toml` (lightgbm was missed once). The shared `.venv` hides this.
- A socket-blocking guard in `tests/conftest.py` makes any real network call in tests fail. Default-argument client binding defeated monkeypatching once.
- Strict xfail tests plus a fix PR: merge the fix PR only after removing/handling the xfail, or master goes red (happened with GRI-47).
- Several PRs edit `gridsight/run.py`; merge order matters and conflicts are resolved with a plain merge into the branch, never a rebase or force-push.
- Worktrees live under `.claude/worktrees/` (untracked in main); git refuses `git branch -m` there, use `git switch -c`. The editable install points at the main checkout, so use `PYTHONPATH=.` to run worktree code outside pytest.
- numba was added (PR #35) to silence pandapower's slow-path warning.
- MCP servers `code-review-graph` (wrong venv path from another machine), `github` and `definite` fail to connect; use `gh` and plain tools. `.mcp.json` could be fixed.
- `gh` runs on a fine-grained token scoped to this repo; it can't read Actions runs or branch protection.
- A peer session named `smarthack-cd` was open alongside this one; check you aren't editing the same checkout.
- My scratchpad directory disappeared mid-session; use the project memory dir or /tmp for scratch.
