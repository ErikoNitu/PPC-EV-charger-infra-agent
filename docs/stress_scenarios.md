# Stress-test scenarios (bad and missing data)

Each scenario is a runnable config in `configs/scenarios/<name>.yaml`. It corrupts the synthetic inputs (seed 42),
optionally injects a model, runs `gridsight.run.run` in a scratch directory, and checks the outputs against the
expected outcome written below. The tests in `tests/test_stress_scenarios.py` assert the same outcomes.

## Run one scenario

```bash
make stress SCENARIO=nan_energy            # or: .venv/bin/python -m gridsight.stress nan_energy
.venv/bin/python -m gridsight.stress --list
.venv/bin/python -m gridsight.stress nan_energy --out /tmp/x    # choose the output directory
```

The command prints a JSON result: `status`, `observed` (what the run produced) and `mismatches`.
Output goes to `outputs/stress/<name>/` unless `--out` is given. The `outputs/` folder is git-ignored.

| status | meaning | exit code |
|---|---|---|
| `pass` | every expectation holds | 0 |
| `xfail` | the scenario has a `known_bug` and the bug still reproduces | 0 |
| `fail` | an expectation does not hold, or the run raised an exception | 1 |
| `fixed_known_bug` | the scenario has a `known_bug` but no longer reproduces: remove the `known_bug` key | 1 |

## What the outputs say

Read from `alerts.json`, `review_queue.json` and `decision_log.json`:

- **degraded**: the decision log has an `alert` decision. The run used its fallback for the whole output.
- **input_unusable**: an alert `input_unusable: ...`. The input could not be sanitised at all.
- **model_failure**: an alert `model_failure: ...`. The injected model raised, or returned an invalid frame.
- **fallback_forecast**: the alert `forecast uses fallback baseline` is present.
- **input_quality**: one alert `input_quality: <flag>` per flag, with the row count. Flagged rows are kept, never dropped.
- **review entries**: one entry per entity or alert in `review_queue.json`, with its reasons.

## Scenarios

### `nominal`

**Clean inputs (control).** Unmodified synthetic data, no injected model. Every site uses the baseline, which
is a fallback. So every site goes to human review with the reason `fallback forecast used`. No input flags, no degraded alert.

- Degraded: no. Fallback: yes (one alert). Input flags: none.
- Review entries: 3, one per site.

### `nan_energy`

**NaN energy values.** Three hourly rows of `site0` have `energy_kwh = NaN`.

- Flags: `missing_energy` on 3 rows, reported as one `input_quality` alert.
- The rows are kept with a placeholder and excluded from modelling. The run is not degraded.
- Fallback: yes. Review entries: 3 (the same as `nominal`).

### `negative_kwh`

**Negative kWh values.** Three hourly rows of `site0` have `energy_kwh = -5`.

- Flags: `negative_energy` on 3 rows.
- The rows are kept and excluded from modelling. Not degraded.
- Fallback: yes. Review entries: 3.

### `duplicate_timestamps`

**Duplicate (site_id, ts) rows.** Two existing rows are appended a second time.

- Flags: `duplicate` on the 2 appended copies. The first occurrence of each key stays `ok`.
- Not degraded. Fallback: yes. Review entries: 3.

### `missing_column`

**Missing energy_kwh column.** The `energy_kwh` column is removed from `site_hourly`.

- The input is unusable. Alert: `input_unusable: InputError: site_hourly missing required columns`.
- The run is degraded. The only decision is the degraded `alert` decision. No forecast is produced, so there is no fallback alert.
- Review entries: 1, reason `missing required columns`.

### `empty_input`

**Empty site_hourly.** `site_hourly` keeps its columns but has zero rows.

- The input is unusable: `InputError: site_hourly has no usable rows`.
- The run is degraded, with one review entry (the degraded alert). No forecast, no fallback alert.

### `site_without_history`

**Site with no usable history.** Every one of the 336 hourly rows of `site0` has `energy_kwh = NaN`. The other sites are clean.

- Flags: `missing_energy` on 336 rows.
- `site0` falls back to the global mean, so it has no history. Its review reasons are `history_hours 0 < 168` and
  `gap_fraction 1.00 > 0.2`, in addition to `fallback forecast used`.
- Not degraded. Fallback: yes. Review entries: at least 3.

Limitation: a site that has no rows at all in `site_hourly` is invisible to the run. Nothing lists the sites
it should have, so no review entry is created for it. The stub pipeline has no site registry to compare against.

### `crashing_model`

**Model raises an exception.** The injected model raises `RuntimeError` on every call.

- Alert: `model_failure: RuntimeError: scenario model crashed on purpose`. The run is degraded.
- The run falls back to the baseline, so the fallback is used and reported.
- Decision types: `alert` (the degraded record) and `schedule`. Review entries: at least 4.

### `wide_intervals`

**Very wide forecast intervals.** The injected model is valid (`p10 <= p50 <= p90`, non-negative), but
`(p90 - p10) / p50 = 2.9`, above the configured limit of 1.5.

- Accepted as a model forecast: no fallback, no alerts, not degraded.
- Every site goes to human review with `interval_width_ratio 2.90 > 1.5`.

### `infinite_energy`

**Infinite energy values.** Three afternoon rows of `site0` have `energy_kwh = +inf`.

Expected: the rows are flagged as bad and kept out of the baseline, and a flag appears in `input_quality`.

**Known bug [GRI-47](https://linear.app/grid-sight-2026/issue/GRI-47).** Today the rows are not flagged (`data_quality_flag = ok`).
The baseline then turns the infinite hour-of-week mean into a zero forecast with no warning. The scenario reports
`xfail` until the bug is fixed. The strict xfail test in `tests/test_stress_scenarios.py` names the same ticket.

## Known gaps in the outcomes

- A `missing_column` run and an `empty_input` run report only the input error. They do not say which sites
  were expected.
- A missing `site_hourly` key reports `site_hourly missing required columns`, which is the same message as a
  missing column. The wording is imprecise, but the run still degrades safely.
- A nominal run sends every site to review, because the stub forecast is always the fallback. That is the
  designed behaviour until Model A is wired in.
