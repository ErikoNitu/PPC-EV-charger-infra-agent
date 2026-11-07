# Hub world model

The hybrid model predicts transformer loading and LV voltage for a charging action. Remaining energy
uses exact 15-minute accounting. The experiment is standalone; the application still uses its LP controller.

Two backends share the `step`, `predict` and `rollout` API:

- **Neural (RTX 5070):** three residual MLPs, each with three 256-unit hidden layers. Inputs are active load,
  reactive load and supply voltage. Networks learn corrections to a simple lossless grid approximation.
  Independent training-day bootstrap samples give an ensemble mean and disagreement. Training uses
  normalized targets, mini-batches, validation early stopping, and the best weights from each member.
- **LightGBM (original):** two small CPU regressors for a fixed 0.95 power factor and 1.0 p.u. supply.
  Existing saved LightGBM models still load. `make world-train` keeps this original default.

No external data or Model A training is required. Labels come from the existing pandapower network.

## RTX 5070 setup

Use the feature branch `feat/hub-world-model` on the NVIDIA machine. The commands below use an activated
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
- One aggregate energy queue with supplied background-load estimates. No new scheduler, RL policy,
  arrival model, individual vehicle deadlines, battery, PV, or dashboard integration is introduced.
- `*_std` is ensemble disagreement, **not calibrated confidence or a safety guarantee**. The neural
  model has no hard monotonicity constraint. Evaluate missed violations as well as average error.
- Evaluation measures emulator accuracy within the simulated grid family. It does not validate real
  Bucharest operation. Energy dynamics remain exact; there is no learned thermal or recurrent state.
- GPU-only tests run when CUDA hardware is available. CPU tests cover training, model loading, physics
  validation, context inputs, parallel data generation, and rollout accounting.
