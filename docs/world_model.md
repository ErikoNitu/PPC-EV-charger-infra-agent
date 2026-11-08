# Hub world model

The hybrid model predicts transformer loading and LV voltage for a charging action. Remaining energy
uses exact 15-minute accounting. The Operations page uses trained models for interactive scenario previews;
the application uses its LP controller to schedule vehicles.

An optional **session behavior model** adds hourly arrival forecasts and sampled vehicle dwell times and
energy needs. The app can compare charging caps on these shared future sessions, charging each vehicle only
while connected and reporting proxy energy left at departure separately from energy still pending.

Two backends share the `step`, `predict` and `rollout` API:

- **Neural (RTX 5070):** three residual MLPs, each with three 256-unit hidden layers. Inputs are active load,
  reactive load and supply voltage. Networks learn corrections to a simple lossless grid approximation.
  Independent training-day bootstrap samples give an ensemble mean and disagreement. Training uses
  normalized targets, mini-batches, validation early stopping, and the best weights from each member.
- **LightGBM (original):** two small CPU regressors for a fixed 0.95 power factor and 1.0 p.u. supply.
  Existing saved LightGBM models still load. `make world-train` keeps this original default.

No external data or Model A training is required. Labels come from the existing pandapower network.
That applies to the grid surrogate. The session behavior model below requires historical sessions.

## Session-aware upgrade: train on existing sessions

The behavior model uses a small CPU LightGBM Poisson model for arrival counts. Validation compares it with
a site/hour-of-week mean and selects the lower-MAE predictor. Dwell time and delivered energy are sampled
together from the same training session, conditioned on site and local calendar, preserving their observed
relationship. This is a historical delivered-energy **proxy**, not a prediction of unobserved driver requests.

If `data/processed/sessions_palo_alto.parquet` is already present, train the new component with:

```bash
make world-sessions-train
```

Otherwise obtain the existing project dataset first with `make data`; no new source is introduced.
The equivalent command, useful in an activated environment without Make, is:

```bash
python -m gridsight.extra.world_model train-sessions --sessions data/processed/sessions_palo_alto.parquet --out outputs/session_world_model
```

This command uses the existing train and validation dates from `configs/default.yaml`. Parquet predicates
exclude later connections and unfinished training outcomes before reading their labels. Validation reads
only its own window; it selects the arrival predictor without refitting trees or adding validation donors.
No test split is read. Unknown validation sites and unavailable validation data are reported explicitly.
Zero hours are inferred within each site's observed training span; source outages are not identifiable.

The output contains `behavior_model.json`, `arrivals.txt`, `joint_sessions.parquet`, `validation_metrics.json`
and `validation_report.md`. Choose another `WORLD_SESSIONS_OUT` for a new experiment; training refuses to
overwrite a saved model. `WORLD_SESSIONS` overrides the input parquet path. The new component runs on CPU
and needs no CUDA or optional PyTorch dependency.

Existing trained grid models remain compatible and do not need retraining for this upgrade. With both
artifacts available, start `make app`, open **Operations**, and select **Predicted vehicle sessions**.
The app discovers `session_world_model/` beneath its output directory; `GRIDSIGHT_SESSION_MODEL_DIR` selects
another behavior-model directory. `GRIDSIGHT_WORLD_MODEL_DIR` still selects the independent grid artifact.

When real processed data is present, the full dashboard also needs Model A. Run `make train` once if
`outputs/model_a/model/model_meta.json` is missing. `make app` then creates any missing pipeline outputs
before launching the dashboard; final test-set evaluation is a separate reporting step.
If an older demo bundle already exists, run `make run` (or **Run agent** in the dashboard) after training
Model A to regenerate it from the real processed inputs.

For an M1 starting without a grid artifact, an optional CPU neural run is:

```bash
python -m pip install -e ".[app,world]"
make train
make run
python -m gridsight.extra.world_model train --backend neural --device cpu --days 64 --epochs 150 --workers 1 --out outputs/world_model_m1
make world-sessions-train
GRIDSIGHT_WORLD_MODEL_DIR=outputs/world_model_m1 make app
```

The run length is a starting configuration, not a measured M1 runtime or accuracy guarantee. The original
CPU LightGBM grid model (`make world-train`) also works with session scenarios.

The session preview starts empty and samples only new arrivals in its selected window. Each vehicle has
an independent virtual charger with the selected per-vehicle power limit; physical connector availability
is not modeled. Both caps use exactly the same generated demand. Allocation follows earliest departure
and respects arrival, departure and energy-completion times inside each 15-minute interval. Unmet energy
at departure and pending energy beyond the preview are reported separately. The served share considers
departed vehicles with positive proxy needs.

Energy uses exact event timing. Grid queries and **Verify with physics** use each interval's peak actual
charging power, avoiding a low average concealing a brief high load. Violation-hour summaries count whole
15-minute intervals and are conservative, not exact event durations. Generated sessions, vehicle outcomes,
rollouts and summaries can all be exported. A changed site, date, seed, cap, artifact or profile clears
previous comparisons and physics results.

This upgrade does not learn transformer background demand or solar generation. Those remain explicit
assumed profiles. Palo Alto data contains delivered energy and observed disconnections, not intended
departures or true requested energy. Real Bucharest accuracy, unmet driver demand and weather-aware PV
accuracy require representative measurements; validation on this dataset does not establish them.

## RTX 5070 setup

Use the current repository checkout on the NVIDIA machine. The commands below use an activated
Python 3.12 virtual environment; they work in Linux/WSL or Windows. On a fresh machine, create it with
`python -m venv .venv`, then activate with `source .venv/bin/activate` (Linux/WSL) or
`.venv\Scripts\Activate.ps1` (Windows PowerShell).

Install the CUDA build first, then the project:

```bash
python -m pip install "torch>=2.7,<3" --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[dev,world]"
```

The RTX 5070 needs a Blackwell-compatible PyTorch build and NVIDIA driver. PyTorch introduced support
with CUDA 12.8; see the [official release note](https://pytorch.org/blog/pytorch-2-7/) and
[installation selector](https://pytorch.org/get-started/locally/). A working NVIDIA driver is required;
installing the wheel alone does not provide one. An Apple Silicon Mac cannot run this CUDA backend.

## Train, evaluate, demonstrate

From the repository root, on the NVIDIA machine:

```bash
python -m gridsight.extra.world_model train --backend neural --device cuda --days 256 --epochs 300 --batch-size 2048 --workers 4 --out outputs/world_model_gpu
python -m gridsight.models.evaluation --world-model outputs/world_model_gpu --world-device cuda --world-workers 4
python -m gridsight.extra.world_model demo --out outputs/world_model_gpu --device cuda
```

Training checks a real CUDA kernel and prints the selected GPU **before** generating data. `--device cuda`
fails if CUDA is unavailable/incompatible; it never silently trains on CPU. For a CPU trial on the M1,
install `python -m pip install -e ".[world]"` and use `--device cpu --days 8 --epochs 60 --workers 1`
with a different output directory. `--device auto` selects CUDA when available, otherwise CPU.
The `[world]` extra selects PyTorch 2.10.x on macOS to avoid the documented
[LightGBM/OpenMP conflict in newer wheels](https://github.com/pytorch/pytorch/issues/191933).
Linux/Windows CUDA installations use the separate, broader version constraint.

The NVIDIA command generates 256 training days and 64 validation days (30,720 physics examples).
Background load, charging action, power factor (0.85–1.0) and supply voltage (0.97–1.03 p.u.) vary.
Each day has a reproducible random sequence; whole days stay in separate partitions. Evaluation creates
8 further unseen days inside `gridsight.models.evaluation`. Existing Palo Alto splits are untouched.

Physics label generation runs on CPU, parallelized by `--workers`. The ensemble trains and predicts on
the selected device. Rollouts batch their grid queries; physical energy accounting is deterministic.
The GPU does not accelerate pandapower. Runtime and improvement over LightGBM need measurement on the
actual training machine; a larger model alone does not establish better accuracy.

Training refuses to overwrite an existing model: choose a new `--out` directory per experiment.
Use validation metrics for development; reserve held-out evaluation for reporting. With Make installed,
the equivalent training command is:

```bash
make world-train WORLD_BACKEND=neural WORLD_DEVICE=cuda WORLD_DAYS=256 WORLD_WORKERS=4 WORLD_OUT=outputs/world_model_gpu
make world-eval WORLD_DEVICE=cuda WORLD_WORKERS=4 WORLD_OUT=outputs/world_model_gpu
make world-demo WORLD_DEVICE=cuda WORLD_OUT=outputs/world_model_gpu
```

## Use the trained model in the app

Start `make app` and open **Operations**. The world-model preview discovers `world_model_gpu/` first,
then `world_model/`, beneath `GRIDSIGHT_OUTPUT_DIR` (default `outputs/`). To select an experiment elsewhere:

```bash
GRIDSIGHT_WORLD_MODEL_DIR=outputs/world_model_gpu make app
```

The app loads both backends on CPU, so GPU-trained neural weights can run on a machine without NVIDIA
hardware. Neural artifacts require the project's `[world]` extra on the app host. No model is trained
automatically: missing or invalid artifacts produce a message while the rest of Operations stays available.

Compare two power caps for a hypothetical queue of energy available at the start of the preview. The app
shows delivered and remaining energy, loading, voltage and violation hours, and exports the displayed
rollouts. **Verify with physics** checks the same applied powers against pandapower and reports separate
missed overload and voltage violations. Model disagreement is not calibrated confidence.

When a saved hub has a compatible transformer rating and supported background profile, the preview can
use that profile. Otherwise it offers an explicitly synthetic background. This comparison does not replay
individual arrivals or departure deadlines, and it does not replace or dispatch the LP schedule.

## Artifacts and API

The output directory contains `model.json`, `ensemble.pt` (or two LightGBM `.txt` files), `train.parquet`,
`val.parquet`, and `validation_metrics.json`. Neural training also writes `training_history.csv`.
Evaluation writes `test_metrics.md`, `test_metrics.csv`, and `test_predictions.csv` with baseline errors,
missed grid violations and neural ensemble standard deviations. Generated artifacts are gitignored.

The demo compares 20 kW and 60 kW charging caps for the same 120 kWh energy queue over eight hours.
`demo_summary.csv` and `demo_rollouts.csv` contain predicted and actual grid results, checked with pandapower.

```python
from gridsight.extra.world_model import HubState, WorldModel

model = WorldModel.load("outputs/world_model_gpu", device="cuda")  # device="cpu" also loads GPU-trained weights
state = HubState(remaining_kwh=30, base_load_kw=40, power_factor=0.9, supply_voltage_pu=0.99)
result = model.step(state, action_kw=20)
print(result.next_state)  # 25 kWh remain
print(result.loading_pct, result.voltage_pu)

# Mean and ensemble disagreement for multiple counterfactual actions:
print(model.predict(40, [10, 20, 40], power_factor=0.9, supply_voltage_pu=0.99))
rollout = model.rollout(30, base_load_kw=[40, 42, 45, 44], actions_kw=[20, 20, 10, 30],
                        power_factor=0.9, supply_voltage_pu=[0.99, 1.0, 1.0, 0.99])
```

## Limits

- Fixed synthetic 80 kVA transformer/topology; background and charging power each within 0–80 kW.
  Inputs outside the supported domain are rejected. Actions are clipped to the charger limit and
  available energy, not to a safe grid limit.
- The aggregate mode uses one initially available energy queue. The optional session mode samples new
  arrivals and observed dwell/energy proxies, with exact per-vehicle charging windows. It is an experiment
  using an earliest-departure allocation rule; the production LP remains the scheduling controller.
- Session arrival counts use a Poisson assumption and historical calendar patterns. Joint sampling
  preserves observed dwell/energy pairs but does not establish future demand or physical connector capacity.
- Background load, PV and battery dynamics are not learned by the new behavior component.
- `*_std` is ensemble disagreement, **not calibrated confidence or a safety guarantee**. The neural
  model has no hard monotonicity constraint. Evaluate missed violations as well as average error.
- Evaluation measures emulator accuracy within the simulated grid family. It does not validate real
  Bucharest operation. Energy dynamics remain exact; there is no learned thermal or recurrent state.
- GPU-only tests run when CUDA hardware is available. CPU tests cover training, model loading, physics
  validation, context inputs, parallel data generation, and rollout accounting.
