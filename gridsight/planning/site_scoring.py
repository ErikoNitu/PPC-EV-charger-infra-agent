"""Site scoring: candidate cell x charger type -> `site_assessment` contract.

Demand comes in as the `forecast` contract (entity_id = h3_id, hourly p10/p50/p90 in kWh per hour),
so Model A/B outputs plug in later. Feasibility comes from `GridModel.check`.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from gridsight.contracts.config import load_config
from gridsight.contracts.schemas import validate
from gridsight.planning import finance

# Score weights (sum to 1). Components are each in [0, 1]; score = 100 * weighted sum.
WEIGHTS = {"financial": 0.4, "demand": 0.25, "grid": 0.2, "access": 0.1, "competition": 0.05}
FALLBACK_CONFIDENCE_FACTOR = 0.6   # confidence multiplier when a fallback forecast was used
DIST_SCALE_M = 2000.0
COMPETITION_SCALE_KW = 200.0


class SitePlanner:
    """Implements `Planner.score`; `select` is the P2 ticket and is not provided here."""

    def __init__(self, config: dict | None = None) -> None:
        self.cfg = config if config is not None else load_config()
        self.fin = self.cfg["financial"]

    def score(self, cells: pd.DataFrame, forecasts: pd.DataFrame, grid,
              charger_types: list[str] | None = None) -> pd.DataFrame:
        """Returns `site_assessment`. Cells without a forecast are skipped.

        `grid` is a built `GridModel`; it must also offer `transformer_for_cell` (PandapowerGrid does).
        """
        validate("cells", cells)
        validate("forecast", forecasts)
        types = charger_types or list(self.fin["charger_types"])
        fc = {k: g for k, g in forecasts.groupby("entity_id")}
        rows = []
        for cell in cells.itertuples(index=False):
            if cell.h3_id not in fc:
                continue
            for ctype in types:
                rows.append(self._assess(cell, fc[cell.h3_id], ctype, grid))
        out = pd.DataFrame(rows, columns=["h3_id", "charger_type", "score", "score_breakdown",
                                          "npv_eur", "payback_years", "feasible", "confidence"])
        out = out.astype({"score": float, "npv_eur": float, "payback_years": float,
                          "confidence": float, "feasible": bool})
        validate("site_assessment", out)
        return out

    def _assess(self, cell, f: pd.DataFrame, ctype: str, grid) -> dict:
        charger = self.fin["charger_types"][ctype]
        power = float(charger["power_kw"])
        annual_kwh = float(f.p50.mean()) * finance.HOURS_PER_YEAR
        flows = finance.cash_flows(annual_kwh, charger, self.fin)
        npv_eur = finance.npv(flows, float(self.fin["discount_rate"]))
        payback = finance.payback_years(flows)

        feasible, min_headroom, note = self._feasibility(cell.h3_id, f, power, grid)

        capacity_kwh = power * finance.HOURS_PER_YEAR * finance.assumption(self.fin, "max_utilisation")
        comp = {
            "financial": _financial_score(npv_eur, float(charger["capex_eur"])),
            "demand": float(np.clip(annual_kwh / capacity_kwh, 0.0, 1.0)),
            "grid": float(np.clip(min_headroom / power, 0.0, 1.0)) if feasible else 0.0,
            "access": float(np.clip(1.0 - cell.dist_main_road_m / DIST_SCALE_M, 0.0, 1.0)),
            "competition": float(np.clip(1.0 - cell.existing_power_kw / COMPETITION_SCALE_KW, 0.0, 1.0)),
        }
        score = 100.0 * sum(WEIGHTS[k] * v for k, v in comp.items())
        breakdown = {"components": comp, "weights": WEIGHTS, "min_headroom_kw": min_headroom,
                     "annual_demand_kwh": annual_kwh}
        if note:
            breakdown["note"] = note
        return {"h3_id": cell.h3_id, "charger_type": ctype, "score": score,
                "score_breakdown": json.dumps(breakdown), "npv_eur": npv_eur,
                "payback_years": payback, "feasible": feasible,
                "confidence": self._confidence(f)}

    def _feasibility(self, h3_id: str, f: pd.DataFrame, power_kw: float, grid):
        """Add the charger's likely draw at every forecast hour and run the grid check.

        Draw is the rated power at every hour with any p90 demand (hourly energy averages hide
        session-level peaks), a conservative case.
        Feasible when no step overloads the transformer or violates voltage.
        Returns (feasible, min headroom kW across steps, note).
        """
        try:
            tid = grid.transformer_for_cell(h3_id)
        except KeyError:
            return False, 0.0, "no_grid_zone"
        extra = pd.DataFrame({"transformer_id": tid, "ts": pd.to_datetime(f.ts, utc=True).to_numpy(),
                              "extra_load_kw": np.where(f.p90.to_numpy() > 0, power_kw, 0.0)})
        res = grid.check(extra)
        res = res[res.transformer_id == tid]
        ok = (~res.overload) & (~res.voltage_violation)
        return bool(ok.all()), float(res.headroom_kw.min()), ""

    def _confidence(self, f: pd.DataFrame) -> float:
        max_ratio = float(self.cfg["confidence"]["max_interval_width_ratio"])
        ratio = float(((f.p90 - f.p10) / np.maximum(f.p50, 1e-6)).median())
        conf = float(np.clip(1.0 - ratio / (2.0 * max_ratio), 0.0, 1.0))
        if f.is_fallback.any():
            conf *= FALLBACK_CONFIDENCE_FACTOR
        return conf


def rescore_financials(assessments: pd.DataFrame, fin: dict) -> pd.DataFrame:
    """Recompute NPV, payback, the `financial` and `demand` components and the score under new financial
    assumptions (`fin`, same keys as `financial:` in the config). Feasibility, grid, access and competition
    components do not depend on finance and are kept. Used by the dashboard's editable assumptions.
    """
    rows = []
    for r in assessments.itertuples(index=False):
        b = json.loads(r.score_breakdown)
        charger = fin["charger_types"][r.charger_type]
        annual = float(b["annual_demand_kwh"])
        flows = finance.cash_flows(annual, charger, fin)
        npv_eur = finance.npv(flows, float(fin["discount_rate"]))
        capacity = float(charger["power_kw"]) * finance.HOURS_PER_YEAR * finance.assumption(fin, "max_utilisation")
        comp = dict(b["components"])
        comp["financial"] = _financial_score(npv_eur, float(charger["capex_eur"]))
        comp["demand"] = float(np.clip(annual / capacity, 0.0, 1.0))
        weights = b.get("weights", WEIGHTS)
        b["components"] = comp
        rows.append(r._replace(npv_eur=npv_eur, payback_years=finance.payback_years(flows),
                               score=100.0 * sum(weights[k] * v for k, v in comp.items()),
                               score_breakdown=json.dumps(b)))
    out = pd.DataFrame(rows, columns=assessments.columns).astype(assessments.dtypes.to_dict())
    return validate("site_assessment", out)


def _financial_score(npv_eur: float, capex_eur: float) -> float:
    """A fully subsidised charger has no capex denominator; profitable cases receive full credit."""
    return float(np.clip(npv_eur / capex_eur, 0.0, 1.0)) if capex_eur > 0 else float(npv_eur > 0)
