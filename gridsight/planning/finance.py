"""Financial model for one candidate charger. Assumptions come from `configs/default.yaml`."""
from __future__ import annotations

import numpy as np

HOURS_PER_YEAR = 8760.0
# Optional keys under `financial:`; defaults apply when absent (the config splits are not edited here).
DEFAULTS = {
    "energy_cost_eur_per_kwh": 0.25,   # wholesale + network cost of energy sold
    "opex_fraction_of_capex": 0.05,    # yearly maintenance, software, fees
    "max_utilisation": 0.35,           # share of the year a charger can deliver at rated power
}


def assumption(fin: dict, key: str) -> float:
    return float(fin.get(key, DEFAULTS[key]))


def cash_flows(annual_demand_kwh: float, charger: dict, fin: dict) -> np.ndarray:
    """Net cash flow for years 0..horizon (year 0 is -capex).

    Demand in year t is year-1 demand times `ev_growth_multiplier_per_year`^(t-1), capped at what
    the charger can deliver (power * 8760 * max_utilisation). Margin is tariff minus energy cost.
    """
    horizon = int(fin["horizon_years"])
    capex = float(charger["capex_eur"])
    cap_kwh = float(charger["power_kw"]) * HOURS_PER_YEAR * assumption(fin, "max_utilisation")
    # A charger type may override the tariff (public AC is cheaper per kWh than DC); else the global one.
    tariff = float(charger.get("tariff_eur_per_kwh", fin["tariff_eur_per_kwh"]))
    margin = tariff - assumption(fin, "energy_cost_eur_per_kwh")
    opex = capex * assumption(fin, "opex_fraction_of_capex")
    growth = float(fin["ev_growth_multiplier_per_year"])
    years = np.arange(1, horizon + 1)
    served = np.minimum(max(annual_demand_kwh, 0.0) * growth ** (years - 1), cap_kwh)
    return np.concatenate([[-capex], served * margin - opex])


def npv(flows: np.ndarray, discount_rate: float) -> float:
    return float(np.sum(flows / (1.0 + discount_rate) ** np.arange(len(flows))))


def payback_years(flows: np.ndarray) -> float:
    """Undiscounted payback in years (linear within the year); NaN when never within the horizon."""
    cum = np.cumsum(flows)
    hit = np.flatnonzero(cum >= 0)
    if len(hit) == 0:
        return float("nan")
    t = int(hit[0])
    if t == 0:
        return 0.0
    return float(t - 1 + (-cum[t - 1]) / flows[t])
