# Minimal hub world model

This optional experiment learns transformer loading and LV voltage from charging actions and background
load. Remaining charging energy follows the exact equation `remaining -= applied_power * 0.25`.
The existing fixed-power-factor grid depends on total load, so the learned feature is total kW divided
by transformer kVA and power factor. Two small, monotonic LightGBM regressors learn its response.

No additional datasets, API keys, Model A training, or Python dependencies are needed. This model uses CPU
training on both the M1 and a PC; an RTX GPU is not used by this implementation.

## Train, evaluate, use

Run from the repository root with the existing `.venv` (`make setup` only if it does not exist):

```bash
make world-train
make world-eval
make world-demo
```

Training generates 64 synthetic training days and 16 validation days, each containing 96 grid examples
(7,680 power flows total). Each day has its own reproducible random sequence, load profile and charging
actions, including idle and overload cases. Whole days are held apart. Validation selects the stopping
iteration; evaluation generates another 8 unseen days inside `gridsight.models.evaluation` only.
The existing Palo Alto train/validation/test splits are never read or changed.

Most runtime is generating physics labels; the two regressors are small. The console reports the data
generation and fitting stages. For a quick trial, use fewer days and a separate output directory:

```bash
make world-train WORLD_DAYS=8 WORLD_OUT=outputs/world_model_trial
make world-eval WORLD_OUT=outputs/world_model_trial
make world-demo WORLD_OUT=outputs/world_model_trial
```

Training refuses to overwrite an existing model. Use a new `WORLD_OUT` for another experiment. Use
`validation_metrics.json` for development; reserve the held-out evaluation for reporting.

Artifacts in `outputs/world_model/` (gitignored):

- `model.json`, `loading_pct.txt`, `voltage_pu.txt`: loadable model and its topology/domain metadata.
- `train.parquet`, `val.parquet`, `validation_metrics.json`: generated training data and validation errors.
- `test_metrics.md`, `test_metrics.csv`, `test_predictions.csv`: independent evaluation against a simple
  lossless-transformer / nominal-voltage baseline, including missed grid violations.
- `demo_summary.csv`, `demo_rollouts.csv`: two 8-hour action rollouts, each checked against pandapower.

The demo starts with 120 kWh of aggregate demand and compares 20 kW and 60 kW charging caps under the same
changing background load. It reports delivered energy and predicted/actual overload hours. It demonstrates
predicting consequences of alternative actions, without adding a controller or changing the dashboard.

## Python API

```python
from gridsight.extra.world_model import HubState, WorldModel

model = WorldModel.load("outputs/world_model")
state = HubState(remaining_kwh=30.0, base_load_kw=40.0)
result = model.step(state, action_kw=20.0)
print(result.next_state)       # 25 kWh remain after 15 minutes
print(result.loading_pct, result.voltage_pu, result.overload)

# Each action is a power cap. Base loads are supplied estimates, not learned forecasts.
rollout = model.rollout(30.0, base_load_kw=[40, 42, 45, 44], actions_kw=[20, 20, 10, 30])
```

The charger limit and available energy clip an action before it is applied. After each step, a caller
can construct a new `HubState` with its next background-load estimate and any newly arrived demand.
Prediction rejects background/charging loads outside the supported domain rather than extrapolating.

## Scope

- Default: one synthetic 80 kVA transformer, 0–80 kW background load and 0–80 kW charging power, fixed
  0.95 power factor, the existing single-LV-bus topology, and 15-minute transitions.
- No learned arrival/departure process, individual vehicle queues, PV, battery, PPO, or optimized planner.
  The API models one aggregate energy queue; departures and service guarantees need a separate scheduler.
- Predicted grid violations are informational. `step` does not enforce grid safety; it deliberately lets
  the proof of concept compare unsafe actions. The existing LP remains the application's controller.
- Multi-step energy accounting is deterministic. Grid loading/voltage are the learned component, with
  no thermal history or hidden recurrent state. This is a small hybrid world model, not a full city model.
- Scores measure agreement with the same simulator family on new scenarios, not real-world validation.
  Real grid measurements would be needed to establish that. Compare both errors and missed violations;
  successful training alone does not establish sufficient accuracy for control.
