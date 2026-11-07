"""CUDA-capable residual MLP ensemble for the optional hybrid hub world model."""
from __future__ import annotations

import copy
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import torch
    from torch import nn
except ImportError as exc:
    raise ImportError("Neural world model needs PyTorch: install the project's [world] extra; see docs/world_model.md") from exc

from gridsight.contracts.config import load_config
from gridsight.extra.world_model import (
    PF_RANGE,
    SUPPLY_RANGE,
    TARGETS,
    HubSpec,
    WorldModel,
    physics_inputs,
    simulation_data,
)
from gridsight.grid.profiles import POWER_FACTOR
from gridsight.ops.simulator import STEP_H

NEURAL_VERSION = 2
NEURAL_FEATURES = ["active_load_pu", "reactive_load_pu", "supply_voltage_pu"]


def resolve_device(request: str) -> torch.device:
    if request not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be auto, cpu or cuda")
    use_cuda = request == "cuda" or (request == "auto" and torch.cuda.is_available())
    if use_cuda:
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable. Install a CUDA-enabled PyTorch build and NVIDIA driver; see docs/world_model.md")
        try:
            probe = torch.ones((8, 8), device="cuda")
            (probe @ probe).sum().item()  # catches unsupported GPU kernels before generating data
        except RuntimeError as exc:
            raise ValueError("CUDA kernel check failed. RTX 5070 needs a Blackwell-compatible PyTorch/CUDA build; see docs/world_model.md") from exc
        return torch.device("cuda")
    return torch.device("cpu")


def neural_inputs(spec: HubSpec, base_kw, charge_kw, power_factor=POWER_FACTOR, supply_voltage_pu=1.0):
    frame = physics_inputs(spec, base_kw, charge_kw, power_factor, supply_voltage_pu)
    p = (frame.base_load_kw + frame.charge_kw).to_numpy() / spec.rated_kva
    q = p * np.sqrt(1 / frame.power_factor.to_numpy() ** 2 - 1)
    vm = frame.supply_voltage_pu.to_numpy()
    x = np.column_stack([p, q, vm])
    baseline = np.column_stack([100 * np.hypot(p, q) / vm, vm])
    return x, baseline


def network(width: int) -> nn.Module:
    return nn.Sequential(nn.Linear(3, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                         nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))


class NeuralWorldModel(WorldModel):
    """Three independently fitted models; disagreement is not calibrated confidence."""

    def __init__(self, spec, members, metadata, device):
        super().__init__(spec, {}, metadata)
        self.members = members
        self.device = device
        for member in members:
            member.to(device).eval()

    @classmethod
    def fit(cls, train, val, spec, seed=42, device="auto", epochs=300, batch_size=2048, width=256):
        device = resolve_device(device)
        if epochs < 1 or batch_size < 1 or width < 1 or seed < 0:
            raise ValueError("epochs, batch size and width must be positive; seed must be nonnegative")
        if train.empty or val.empty or set(train.scenario_id) & set(val.scenario_id):
            raise ValueError("training and validation need nonempty, disjoint day scenarios")
        x, reference = neural_inputs(spec, train.base_load_kw, train.charge_kw, train.power_factor, train.supply_voltage_pu)
        vx, v_reference = neural_inputs(spec, val.base_load_kw, val.charge_kw, val.power_factor, val.supply_voltage_pu)
        y = train[list(TARGETS)].to_numpy() - reference
        vy = val[list(TARGETS)].to_numpy() - v_reference
        if not np.isfinite(y).all() or not np.isfinite(vy).all():
            raise ValueError("training labels must be finite")
        x_mean, x_scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
        y_mean, y_scale = y.mean(axis=0), np.maximum(y.std(axis=0), 1e-6)
        tx, ty, tvx, tvy = [torch.as_tensor(a, dtype=torch.float32, device=device) for a in
                            ((x - x_mean) / x_scale, (y - y_mean) / y_scale,
                             (vx - x_mean) / x_scale, (vy - y_mean) / y_scale)]
        members, history = [], []
        groups = {day: np.flatnonzero(train.scenario_id.to_numpy() == day) for day in train.scenario_id.unique()}
        threads = torch.get_num_threads()
        torch.set_num_threads(min(4, threads))
        try:
            for member_id in range(3):
                member_seed = seed + member_id * 1009
                torch.manual_seed(member_seed)
                net = network(width).to(device)
                optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-5)
                rng = np.random.default_rng(member_seed)
                # Resample complete training days, never validation days, for ensemble diversity.
                sampled = rng.choice(list(groups), size=len(groups), replace=True)
                indices = torch.as_tensor(np.concatenate([groups[d] for d in sampled]), device=device)
                generator = torch.Generator(device=device).manual_seed(member_seed)
                best_loss, best_weights, stale = float("inf"), None, 0
                for epoch in range(1, epochs + 1):
                    net.train()
                    order = indices[torch.randperm(len(indices), generator=generator, device=device)]
                    for batch in order.split(batch_size):
                        optimizer.zero_grad(set_to_none=True)
                        loss = nn.functional.mse_loss(net(tx[batch]), ty[batch])
                        loss.backward()
                        optimizer.step()
                    net.eval()
                    with torch.inference_mode():
                        # Bound validation memory independently of the number of generated days.
                        total = sum(nn.functional.mse_loss(net(bx), by, reduction="sum").item()
                                    for bx, by in zip(tvx.split(batch_size), tvy.split(batch_size)))
                        score = total / tvy.numel()
                    if not np.isfinite(score):
                        raise ValueError("neural training diverged; no model was saved")
                    history.append({"member": member_id, "epoch": epoch, "val_normalized_mse": score})
                    if score < best_loss - 1e-7:
                        best_loss, best_weights, stale = score, copy.deepcopy(net.state_dict()), 0
                    else:
                        stale += 1
                    if epoch == 1 or epoch % 50 == 0:
                        print(f"Member {member_id + 1}/3, epoch {epoch}: validation loss {score:.6g}", flush=True)
                    if stale >= 30:
                        break
                net.load_state_dict(best_weights)
                members.append(net.eval())
        finally:
            torch.set_num_threads(threads)
        meta = {"version": NEURAL_VERSION, "backend": "neural", "spec": asdict(spec), "seed": seed,
                "features": NEURAL_FEATURES, "step_h": STEP_H, "width": width, "members": len(members),
                "x_mean": x_mean.tolist(), "x_scale": x_scale.tolist(),
                "y_mean": y_mean.tolist(), "y_scale": y_scale.tolist(),
                "train_scenarios": sorted(int(d) for d in train.scenario_id.unique()),
                "val_scenarios": sorted(int(d) for d in val.scenario_id.unique()),
                "grid_limits": load_config()["grid"], "power_factor_range": list(PF_RANGE),
                "supply_voltage_range": list(SUPPLY_RANGE), "training_device": str(device),
                "torch_version": str(torch.__version__), "epochs_limit": epochs, "batch_size": batch_size,
                "source": "SYNTHETIC: pandapower, varying power factor and supply voltage; fixed topology"}
        model = cls(spec, members, meta, device)
        model.history = pd.DataFrame(history)
        return model

    def predict(self, base_kw, charge_kw, power_factor=POWER_FACTOR, supply_voltage_pu=1.0):
        x, baseline = neural_inputs(self.spec, base_kw, charge_kw, power_factor, supply_voltage_pu)
        meta = self.metadata
        x = (x - np.asarray(meta["x_mean"])) / np.asarray(meta["x_scale"])
        predictions = []
        with torch.inference_mode():
            for start in range(0, len(x), 8192):
                batch = torch.as_tensor(x[start:start + 8192], dtype=torch.float32, device=self.device)
                raw = torch.stack([member(batch) for member in self.members]).cpu().numpy()
                raw = raw * np.asarray(meta["y_scale"]) + np.asarray(meta["y_mean"])
                raw += baseline[None, start:start + 8192, :]
                raw[:, :, 0] = np.maximum(0.0, raw[:, :, 0])
                predictions.append(raw)
        if not predictions:
            raise ValueError("prediction needs at least one input")
        samples = np.concatenate(predictions, axis=1)
        out = pd.DataFrame(samples.mean(axis=0), columns=TARGETS)
        for i, name in enumerate(TARGETS):
            out[name + "_std"] = samples[:, :, i].std(axis=0)
        return out

    def save(self, directory):
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        torch.save([{key: value.detach().cpu() for key, value in member.state_dict().items()}
                    for member in self.members], out / "ensemble.pt")
        (out / "model.json").write_text(json.dumps(self.metadata, indent=2) + "\n")

    @classmethod
    def load(cls, directory, device="cpu"):
        out = Path(directory)
        meta = json.loads((out / "model.json").read_text())
        if (meta["version"] != NEURAL_VERSION or meta["features"] != NEURAL_FEATURES or meta["step_h"] != STEP_H
                or meta["power_factor_range"] != list(PF_RANGE) or meta["supply_voltage_range"] != list(SUPPLY_RANGE)):
            raise ValueError("incompatible neural world-model artifact; retrain with this version")
        device = resolve_device(device)
        weights = torch.load(out / "ensemble.pt", map_location="cpu", weights_only=True)
        if len(weights) != meta["members"]:
            raise ValueError("incomplete neural ensemble")
        members = []
        for state in weights:
            member = network(meta["width"])
            member.load_state_dict(state)
            members.append(member)
        return cls(HubSpec(**meta["spec"]), members, meta, device)


def train_neural(out: Path, days=256, seed=42, device="cuda", epochs=300, batch_size=2048, workers=4):
    device = resolve_device(device)  # fail before CPU simulation when CUDA was requested but unavailable
    if (out / "model.json").exists():
        raise ValueError(f"{out} already contains a model; choose another --out directory")
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch size must be positive")
    spec = HubSpec()
    val_days = max(1, days // 4)
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"Training device: {name}. Generating {(days + val_days) * 96} physics labels on {workers} CPU worker(s)...", flush=True)
    train = simulation_data(spec, days, seed, rich=True, workers=workers)
    print("Generating validation days...", flush=True)
    val = simulation_data(spec, val_days, seed, first_day=days, rich=True, workers=workers)
    model = NeuralWorldModel.fit(train, val, spec, seed, str(device), epochs, batch_size)
    out.mkdir(parents=True, exist_ok=True)
    train.to_parquet(out / "train.parquet", index=False)
    val.to_parquet(out / "val.parquet", index=False)
    model.save(out)
    model.history.to_csv(out / "training_history.csv", index=False)
    pred = model.predict(val.base_load_kw, val.charge_kw, val.power_factor, val.supply_voltage_pu)
    scores = {name + "_mae": float(np.abs(pred[name] - val[name]).mean()) for name in TARGETS}
    (out / "validation_metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
    print(f"Saved {out}/model.json\nValidation: {scores}", flush=True)
    return model
