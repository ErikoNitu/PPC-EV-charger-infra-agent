"""Minimal hub world model: learned grid response + exact 15-minute energy accounting.

The learned component emulates the existing one-transformer pandapower network, not a real
PPC feeder. Background load is supplied by the caller; arrivals/departures are not learned.
Training is CPU-only and uses the project's existing LightGBM dependency.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from gridsight.contracts.config import load_config
from gridsight.grid.network import PandapowerGrid
from gridsight.grid.profiles import POWER_FACTOR, base_load_kw, profile_ids
from gridsight.ops.simulator import STEP_H

TARGETS = ("loading_pct", "voltage_pu")
FEATURES = ["total_load_pu"]
VERSION = 1


@dataclass(frozen=True)
class HubSpec:
    """Fixed topology/limits for this model. Train a separate model for a different spec."""

    rated_kva: float = 80.0
    max_charge_kw: float = 80.0
    max_base_kw: float = 80.0

    def __post_init__(self):
        if not all(np.isfinite(v) and v > 0 for v in asdict(self).values()):
            raise ValueError("hub ratings and limits must be finite and positive")


@dataclass(frozen=True)
class HubState:
    remaining_kwh: float
    base_load_kw: float


@dataclass(frozen=True)
class Transition:
    next_state: HubState
    applied_power_kw: float
    delivered_kwh: float
    loading_pct: float
    voltage_pu: float
    overload: bool
    voltage_violation: bool


def features(spec: HubSpec, base_kw, charge_kw) -> pd.DataFrame:
    base, charge = np.broadcast_arrays(np.asarray(base_kw, dtype=float), np.asarray(charge_kw, dtype=float))
    if base.ndim > 1:
        raise ValueError("loads must be scalars or one-dimensional arrays")
    if not np.isfinite(base).all() or not np.isfinite(charge).all():
        raise ValueError("loads must be finite")
    if (base < 0).any() or (charge < 0).any() or (base > spec.max_base_kw).any() or (charge > spec.max_charge_kw).any():
        raise ValueError("loads outside the model's supported domain; use a matching HubSpec and retrain")
    # The existing fixed-PF, single-LV-bus network depends on total load. Keeping this
    # sufficient physical feature avoids learning an arbitrary split between base and EV load.
    return pd.DataFrame({"total_load_pu": np.atleast_1d((base + charge) / (spec.rated_kva * POWER_FACTOR))})


class PhysicsOracle:
    """Training/evaluation oracle; deliberately absent from WorldModel.step()."""

    def __init__(self, spec: HubSpec):
        self.spec = spec
        self.grid = PandapowerGrid()
        self.grid.build(pd.DataFrame({"h3_id": ["world-model-hub"], "transformer_id": ["hub"],
                                      "rated_kva": [spec.rated_kva],
                                      "base_load_profile_id": ["synthetic_mixed"]}))

    def predict(self, base_kw, charge_kw) -> pd.DataFrame:
        x = features(self.spec, base_kw, charge_kw)
        rows = []
        for pu in x.total_load_pu:
            self.grid.apply_load({"hub": float(pu * self.spec.rated_kva * POWER_FACTOR)})
            net = self.grid.run_powerflow()  # fail on non-convergence; do not invent training labels
            rows.append((float(net.res_trafo.loading_percent.iloc[0]),
                         float(net.res_bus.vm_pu.loc[net.trafo.lv_bus.iloc[0]])))
        return pd.DataFrame(rows, columns=TARGETS)


def simulation_data(spec: HubSpec, days: int, seed: int, first_day: int = 0) -> pd.DataFrame:
    """Independent synthetic day scenarios, with reproducible whole-day partitions.

    No existing charging dataset or its held-out test split is read. Each day varies the
    profile, load scale and charging actions; boundary probes include idle and overload.
    """
    if days < 1 or first_day < 0 or seed < 0:
        raise ValueError("days must be positive; seed and first_day must be nonnegative")
    oracle = PhysicsOracle(spec)
    frames = []
    for day in range(first_day, first_day + days):
        rng = np.random.default_rng(np.random.SeedSequence([seed, day]))
        ts = pd.date_range(pd.Timestamp("2025-01-01", tz="UTC") + pd.Timedelta(days=day), periods=96, freq="15min")
        base = base_load_kw(rng.choice(profile_ids()), spec.rated_kva, ts,
                            peak_fraction=rng.uniform(0.2, 1.0)).to_numpy()
        base = np.clip(base * rng.uniform(0.8, 1.2, len(ts)), 0, spec.max_base_kw)
        power = rng.uniform(0, spec.max_charge_kw, len(ts))
        base[:4] = [0, 0, spec.max_base_kw, spec.max_base_kw]
        power[:4] = [0, spec.max_charge_kw, 0, spec.max_charge_kw]
        frame = pd.DataFrame({"scenario_id": day, "ts": ts, "base_load_kw": base, "charge_kw": power})
        frames.append(pd.concat([frame, oracle.predict(base, power)], axis=1))
    return pd.concat(frames, ignore_index=True)


class WorldModel:
    def __init__(self, spec: HubSpec, models: dict, metadata: dict):
        self.spec, self.models, self.metadata = spec, models, metadata

    @classmethod
    def fit(cls, train: pd.DataFrame, val: pd.DataFrame, spec: HubSpec, seed: int = 42) -> WorldModel:
        if train.empty or val.empty or set(train.scenario_id) & set(val.scenario_id):
            raise ValueError("training and validation need nonempty, disjoint day scenarios")
        models = {}
        x_train = features(spec, train.base_load_kw, train.charge_kw)
        x_val = features(spec, val.base_load_kw, val.charge_kw)
        for target, direction in zip(TARGETS, [1, -1]):
            if not np.isfinite(train[target]).all() or not np.isfinite(val[target]).all():
                raise ValueError("training labels must be finite")
            ds = lgb.Dataset(x_train, label=train[target])
            valid = lgb.Dataset(x_val, label=val[target], reference=ds)
            models[target] = lgb.train(
                dict(objective="regression", metric="l1", num_leaves=15, learning_rate=0.05,
                     min_data_in_leaf=5, max_bin=511, monotone_constraints=[direction],
                     num_threads=1, deterministic=True, force_col_wise=True, verbosity=-1, seed=seed),
                ds, num_boost_round=400, valid_sets=[valid], callbacks=[lgb.early_stopping(30, verbose=False)])
        metadata = {"version": VERSION, "spec": asdict(spec), "seed": seed,
                    "train_scenarios": sorted(int(v) for v in train.scenario_id.unique()),
                    "val_scenarios": sorted(int(v) for v in val.scenario_id.unique()),
                    "grid_limits": load_config()["grid"], "step_h": STEP_H,
                    "source": "SYNTHETIC: existing pandapower single-transformer network; fixed power factor",
                    "power_factor": POWER_FACTOR, "features": FEATURES}
        return cls(spec, models, metadata)

    def predict(self, base_kw, charge_kw) -> pd.DataFrame:
        x = features(self.spec, base_kw, charge_kw)
        return pd.DataFrame({name: self.models[name].predict(x, num_threads=1) for name in TARGETS})

    def step(self, state: HubState, action_kw: float) -> Transition:
        """Advance one 15-minute interval; clip only to available energy and the charger limit.

        This predicts violations; it is not a safety controller. Callers supply the next
        background-load estimate and any new demand before the next step.
        """
        if not np.isfinite(state.remaining_kwh) or state.remaining_kwh < 0 or not np.isfinite(action_kw) or action_kw < 0:
            raise ValueError("remaining energy and action must be finite and nonnegative")
        applied = min(float(action_kw), self.spec.max_charge_kw, state.remaining_kwh / STEP_H)
        delivered = applied * STEP_H
        p = self.predict(state.base_load_kw, applied).iloc[0]
        limits = self.metadata["grid_limits"]
        return Transition(HubState(max(0.0, state.remaining_kwh - delivered), state.base_load_kw),
                          applied, delivered, float(p.loading_pct), float(p.voltage_pu),
                          bool(p.loading_pct > limits["max_loading_pct"]),
                          not (limits["voltage_pu"][0] <= p.voltage_pu <= limits["voltage_pu"][1]))

    def rollout(self, initial_kwh: float, base_load_kw, actions_kw) -> pd.DataFrame:
        """Simulate an action sequence for one aggregate energy queue, with supplied base loads."""
        base, actions = np.asarray(base_load_kw, dtype=float), np.asarray(actions_kw, dtype=float)
        if base.ndim != 1 or actions.ndim != 1 or len(base) != len(actions) or not len(base):
            raise ValueError("rollout needs equally sized, nonempty one-dimensional sequences")
        remaining = initial_kwh
        rows = []
        for i, (b, a) in enumerate(zip(base, actions)):
            result = self.step(HubState(remaining, float(b)), float(a))
            rows.append({"step": i, "base_load_kw": b, "action_kw": a, "applied_power_kw": result.applied_power_kw,
                         "remaining_before_kwh": remaining, "remaining_kwh": result.next_state.remaining_kwh,
                         "delivered_kwh": result.delivered_kwh, "loading_pct": result.loading_pct,
                         "voltage_pu": result.voltage_pu, "overload": result.overload,
                         "voltage_violation": result.voltage_violation})
            remaining = result.next_state.remaining_kwh
        return pd.DataFrame(rows)

    def save(self, directory: str | Path) -> None:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        for name, model in self.models.items():
            model.save_model(str(out / f"{name}.txt"))
        (out / "model.json").write_text(json.dumps(self.metadata, indent=2) + "\n")

    @classmethod
    def load(cls, directory: str | Path) -> WorldModel:
        out = Path(directory)
        if not (out / "model.json").exists():
            raise ValueError(f"no trained world model in {out}; run make world-train first")
        meta = json.loads((out / "model.json").read_text())
        if meta["version"] != VERSION or meta["step_h"] != STEP_H or meta["power_factor"] != POWER_FACTOR or meta["features"] != FEATURES:
            raise ValueError("incompatible world-model artifact; retrain with this version")
        return cls(HubSpec(**meta["spec"]), {name: lgb.Booster(model_file=str(out / f"{name}.txt")) for name in TARGETS}, meta)


def train_model(out: Path, days: int = 64, seed: int = 42) -> WorldModel:
    if (out / "model.json").exists():
        raise ValueError(f"{out} already contains a model; choose another --out directory")
    spec = HubSpec()
    val_days = max(1, days // 4)
    print(f"Generating {days} training + {val_days} validation days ({(days + val_days) * 96} physics runs)...", flush=True)
    train = simulation_data(spec, days, seed)
    print("Generating validation days...", flush=True)
    val = simulation_data(spec, val_days, seed, first_day=days)
    print("Fitting two small LightGBM regressors on CPU...", flush=True)
    model = WorldModel.fit(train, val, spec, seed)
    out.mkdir(parents=True, exist_ok=True)
    train.to_parquet(out / "train.parquet", index=False)
    val.to_parquet(out / "val.parquet", index=False)
    model.save(out)
    prediction = model.predict(val.base_load_kw, val.charge_kw)
    scores = {name + "_mae": float(np.abs(prediction[name] - val[name]).mean()) for name in TARGETS}
    (out / "validation_metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
    print(f"Saved {out}/model.json\nValidation: {scores}", flush=True)
    return model


def demo(out: Path) -> pd.DataFrame:
    """Compare two actions in imagination, then check both rollouts against physics."""
    model = WorldModel.load(out)
    oracle = PhysicsOracle(model.spec)
    base = np.linspace(0.4, 0.8, 32) * model.spec.max_base_kw
    frames, summaries = [], []
    for power in (20.0, 60.0):
        frame = model.rollout(120.0, base, np.full(len(base), power))
        truth = oracle.predict(frame.base_load_kw, frame.applied_power_kw)
        for target in TARGETS:
            frame[f"actual_{target}"] = truth[target]
        frame["candidate_power_kw"] = power
        frames.append(frame)
        summaries.append({"candidate_power_kw": power, "delivered_kwh": frame.delivered_kwh.sum(),
                          "remaining_kwh": frame.remaining_kwh.iloc[-1],
                          "predicted_overload_hours": frame.overload.sum() * STEP_H,
                          "actual_overload_hours": (truth.loading_pct > model.metadata["grid_limits"]["max_loading_pct"]).sum() * STEP_H})
    pd.concat(frames, ignore_index=True).to_csv(out / "demo_rollouts.csv", index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "demo_summary.csv", index=False)
    print("SYNTHETIC demonstration: compare actions; not an optimized controller.\n" + summary.to_string(index=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train_parser = sub.add_parser("train", help="generate simulation data and train (CPU)")
    train_parser.add_argument("--out", type=Path, default=Path("outputs/world_model"))
    train_parser.add_argument("--days", type=int, default=64, help="96 transitions per training day; +25%% validation days")
    train_parser.add_argument("--seed", type=int, default=42)
    demo_parser = sub.add_parser("demo", help="compare two action rollouts against physics")
    demo_parser.add_argument("--out", type=Path, default=Path("outputs/world_model"))
    args = parser.parse_args()
    try:
        if args.command == "train":
            train_model(args.out, args.days, args.seed)
        else:
            demo(args.out)
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(1, f"world model: {exc}\n")


if __name__ == "__main__":
    main()
