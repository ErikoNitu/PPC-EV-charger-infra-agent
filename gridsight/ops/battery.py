"""Hub battery parameters and the battery-aware horizon LP (GRI-36, plan item O4).

The battery sits behind the hub meter. Grid import in a step is
    import = EV charging power + battery charge - battery discharge     (kW, never exported)
and the transformer cap applies to `import`. Charging stores `eta_c * charge * dt` kWh and discharging
removes `discharge * dt / eta_d` kWh, with `eta_c = eta_d = sqrt(round_trip_efficiency)`.

Parameters come from the `battery` section of a config dict (e.g. `configs/default.yaml`) when present,
else from the documented defaults below. `configs/default.yaml` has no battery section today, so the
defaults apply unless the caller passes a `BatteryConfig` explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import linprog

from gridsight.ops.lp_controller import EARLY_EUR_PER_KWH_STEP, SHORTFALL_EUR_PER_KWH
from gridsight.ops.simulator import STEP_H

TERMINAL_VALUE_FACTOR = 0.8  # haircut so the battery does not sit on energy when the horizon looks flat
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


@dataclass(frozen=True)
class BatteryConfig:
    """Hub battery. Defaults: a 100 kWh / 50 kW unit sized for a ~90 kVA hub, 90% round trip.

    capacity_kwh: usable energy capacity.
    max_charge_kw / max_discharge_kw: grid-side power limits.
    round_trip_efficiency: in (0, 1]; split equally between charge and discharge.
    initial_soc_frac / min_soc_frac: starting state of charge and floor, as fractions of capacity.
    degradation_eur_per_kwh: cost per kWh of battery throughput (charge + discharge), default 0.
    """
    capacity_kwh: float = 100.0
    max_charge_kw: float = 50.0
    max_discharge_kw: float = 50.0
    round_trip_efficiency: float = 0.90
    initial_soc_frac: float = 0.5
    min_soc_frac: float = 0.1
    degradation_eur_per_kwh: float = 0.0

    def __post_init__(self):
        if self.capacity_kwh <= 0 or self.max_charge_kw < 0 or self.max_discharge_kw < 0:
            raise ValueError("battery: capacity must be > 0 and power limits >= 0")
        if not 0 < self.round_trip_efficiency <= 1:
            raise ValueError("battery: round_trip_efficiency must be in (0, 1]")
        if not 0 <= self.min_soc_frac <= self.initial_soc_frac <= 1:
            raise ValueError("battery: need 0 <= min_soc_frac <= initial_soc_frac <= 1")

    @property
    def eta(self) -> float:
        """One-way efficiency (sqrt of round trip)."""
        return float(np.sqrt(self.round_trip_efficiency))

    @property
    def soc_min_kwh(self) -> float:
        return self.min_soc_frac * self.capacity_kwh

    @property
    def soc0_kwh(self) -> float:
        return self.initial_soc_frac * self.capacity_kwh

    @classmethod
    def from_config(cls, cfg: dict | None) -> "BatteryConfig | None":
        """Build from a config dict's `battery` section; None if the section is absent or null."""
        sec = (cfg or {}).get("battery")
        if not sec:
            return None
        known = {f.name for f in fields(cls)}
        unknown = set(sec) - known
        if unknown:
            raise ValueError(f"battery config: unknown keys {sorted(unknown)}")
        return cls(**sec)


def load_battery(path: Path | str = DEFAULT_CONFIG_PATH) -> BatteryConfig | None:
    """Read the `battery` section of a YAML config; None if there is none (read only)."""
    with open(path) as f:
        return BatteryConfig.from_config(yaml.safe_load(f))


def plan_step_battery(remaining: np.ndarray, avail_h: np.ndarray, own_kw: np.ndarray,
                      price_eur_kwh: np.ndarray, cap_kw: np.ndarray, battery: BatteryConfig, soc_kwh: float):
    """One horizon LP with a battery. avail_h may have zero sessions (battery-only plan).

    The end-of-horizon SoC is valued at TERMINAL_VALUE_FACTOR x the median horizon price x the discharge efficiency, so the
    battery charges when energy is cheaper than that and discharges when dearer.
    Returns (ev power kW (sessions, steps), unserved kWh, charge kW (steps), discharge kW (steps), soc kWh (steps)).
    """
    n, h = avail_h.shape
    eta, dt = battery.eta, STEP_H
    ic, idd, isoc = n * h + n, n * h + n + h, n * h + n + 2 * h
    nv = isoc + h
    c = np.zeros(nv)
    for k in range(h):
        c[np.arange(n) * h + k] = (price_eur_kwh[k] + EARLY_EUR_PER_KWH_STEP * k) * avail_h[:, k]
        c[ic + k] = price_eur_kwh[k] * dt + battery.degradation_eur_per_kwh * dt + 1e-7
        c[idd + k] = -price_eur_kwh[k] * dt + battery.degradation_eur_per_kwh * dt + 1e-7
    c[n * h:n * h + n] = SHORTFALL_EUR_PER_KWH
    c[isoc + h - 1] = -TERMINAL_VALUE_FACTOR * float(np.median(price_eur_kwh)) * eta
    a_eq = np.zeros((n + h, nv))
    b_eq = np.zeros(n + h)
    for i in range(n):
        a_eq[i, i * h:(i + 1) * h] = avail_h[i]
        a_eq[i, n * h + i] = 1.0
    b_eq[:n] = remaining
    for k in range(h):  # soc_k - soc_{k-1} - eta*dt*c_k + dt/eta*d_k = 0
        r = n + k
        a_eq[r, isoc + k] = 1.0
        if k > 0:
            a_eq[r, isoc + k - 1] = -1.0
        else:
            b_eq[r] = soc_kwh
        a_eq[r, ic + k] = -eta * dt
        a_eq[r, idd + k] = dt / eta
    a_ub = np.zeros((2 * h, nv))
    b_ub = np.zeros(2 * h)
    for k in range(h):
        a_ub[k, np.arange(n) * h + k] = 1.0          # hub import <= cap
        a_ub[k, ic + k] = 1.0
        a_ub[k, idd + k] = -1.0
        b_ub[k] = max(cap_kw[k], 0.0)
        a_ub[h + k, idd + k] = 1.0                   # no export: discharge <= average EV load
        a_ub[h + k, np.arange(n) * h + k] = -avail_h[:, k] / dt
    ub = np.where(avail_h > 0, own_kw[:, None], 0.0).ravel()
    bounds = (list(zip(np.zeros(n * h), ub)) + [(0.0, None)] * n
              + [(0.0, battery.max_charge_kw)] * h + [(0.0, battery.max_discharge_kw)] * h
              + [(battery.soc_min_kwh, battery.capacity_kwh)] * h)
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(f"LP controller (battery): solver failed ({res.message})")
    x = res.x
    return (np.maximum(x[:n * h], 0.0).reshape(n, h), np.maximum(x[n * h:ic], 0.0),
            np.maximum(x[ic:idd], 0.0), np.maximum(x[idd:isoc], 0.0), x[isoc:])
