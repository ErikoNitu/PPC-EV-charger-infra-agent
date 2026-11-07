"""Investment stage of the pipeline: cell demand -> `site_assessment` -> portfolio, plus grid alerts.

Demand per cell is a heuristic: no cell-level forecast exists yet, so each cell gets a flat hourly
profile read from `label_kwh` (taken as annual kWh). Every planning forecast is therefore marked
`is_fallback=True`, which the planner turns into a confidence discount. Replace `planning_forecast`
when a per-cell model lands.

Synthetic cell ids (e.g. `synthcell00`) are not H3 indexes, but the portfolio needs real cells for
distances. They are relabelled onto H3 cells around Bucharest, and the run records that in alerts.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import h3
import numpy as np
import pandas as pd

from gridsight.contracts.config import load_config
from gridsight.contracts.schemas import validate
from gridsight.grid.network import PandapowerGrid
from gridsight.planning import finance
from gridsight.planning.portfolio import ilp_select, planning_param
from gridsight.planning.site_scoring import SitePlanner

PLANNING_MODEL_VERSION = "heuristic-label-kwh-0"
FORECAST_COLS = ["entity_id", "ts", "p10", "p50", "p90", "model_version", "is_fallback"]
LOW_CONFIDENCE = 0.5         # selected sites below this confidence go to human review
P10_RATIO, P90_RATIO = 0.8, 1.25
CENTER = (44.4268, 26.1025)  # Bucharest, as in app/demo_outputs.py
H3_RES = 8
_DISK_K = 4                  # grid_disk radius for relabelling (61 cells)


@dataclass
class InvestmentPlan:
    assessments: pd.DataFrame            # `site_assessment`, every candidate cell x charger type
    selection: pd.DataFrame              # portfolio subset of `assessments`
    alerts: list[dict] = field(default_factory=list)


def alert(ts: str, message: str) -> dict:
    return dict(ts=ts, type="alert", message=message)


def planning_forecast(cells: pd.DataFrame, ts: pd.DatetimeIndex) -> pd.DataFrame:
    """`forecast` contract rows (entity_id = h3_id) from each cell's `label_kwh`. Null labels get no rows."""
    rows = []
    for c in cells.itertuples(index=False):
        if pd.isna(c.label_kwh):
            continue
        p50 = float(c.label_kwh) / finance.HOURS_PER_YEAR
        for t in ts:
            rows.append(dict(entity_id=c.h3_id, ts=t, p10=P10_RATIO * p50, p50=p50, p90=P90_RATIO * p50,
                             model_version=PLANNING_MODEL_VERSION, is_fallback=True))
    df = pd.DataFrame(rows, columns=FORECAST_COLS).astype(
        {"p10": float, "p50": float, "p90": float, "is_fallback": bool, "entity_id": str,
         "model_version": str})
    df["ts"] = pd.to_datetime(df.ts, utc=True)
    return validate("forecast", df)


def relabel_to_h3(cells: pd.DataFrame, zones: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Map non-H3 cell ids onto H3 cells around Bucharest, consistently in cells and grid_zones.

    Returns (cells, zones, number of relabelled ids). Already-valid H3 input is returned unchanged.
    """
    ids = list(dict.fromkeys(cells.h3_id))
    bad = [c for c in ids if not h3.is_valid_cell(c)]
    if not bad:
        return cells, zones, 0
    disk = sorted(h3.grid_disk(h3.latlng_to_cell(*CENTER, H3_RES), _DISK_K))
    if len(ids) > len(disk):
        raise ValueError(f"{len(ids)} cells do not fit the {len(disk)}-cell relabelling disk")
    picks = [disk[i] for i in np.linspace(0, len(disk) - 1, len(ids)).round().astype(int)]
    mapping = dict(zip(ids, picks))
    cells = cells.assign(h3_id=cells.h3_id.map(mapping))
    zones = zones.assign(h3_id=zones.h3_id.map(lambda c: mapping.get(c, c)))
    return cells, zones, len(bad)


def base_load_alerts(grid: PandapowerGrid, ts: pd.DatetimeIndex) -> list[dict]:
    """Grid violations from the base load alone (no charger), one alert per transformer."""
    req = pd.concat([pd.DataFrame({"transformer_id": tid, "ts": ts, "extra_load_kw": 0.0})
                     for tid in grid.transformers.index], ignore_index=True)
    res = grid.check(req)
    bad = res[res.overload | res.voltage_violation]
    out = []
    for tid, g in bad.groupby("transformer_id"):
        kinds = [k for k, flag in (("overload", g.overload.any()), ("voltage", g.voltage_violation.any())) if flag]
        out.append(alert(ts[0].isoformat(),
                         f"grid_violation: transformer {tid} base load {'+'.join(kinds)} at {len(g)} of "
                         f"{len(ts)} steps (max loading {g.loading_pct.max():.0f}%)"))
    return out


def infeasible_alerts(assessments: pd.DataFrame, ts_iso: str) -> list[dict]:
    """One alert per cell whose chargers fail the grid check, or that has no grid zone."""
    out = []
    bad = assessments[~assessments.feasible]
    for h3_id, g in bad.groupby("h3_id"):
        notes = [json.loads(b).get("note") for b in g.score_breakdown]
        if all(n == "no_grid_zone" for n in notes):
            out.append(alert(ts_iso, f"grid_zone_missing: {h3_id} is not in any grid zone"))
            continue
        headroom = min(json.loads(b).get("min_headroom_kw", 0.0) for b in g.score_breakdown)
        out.append(alert(ts_iso, f"grid_violation: {h3_id} infeasible for {', '.join(sorted(g.charger_type))} "
                                 f"(headroom after charger {headroom:.0f} kW)"))
    return out


_CHECK_CACHE: dict[tuple, pd.DataFrame] = {}
_CHECK_CACHE_MAX = 4096   # bounded: cleared when full, so a long-running process cannot grow it without limit


class _MemoGrid:
    """Memoises `grid.check` by its full inputs (grid zones, time steps, extra load per transformer).

    A grid check is a pure function of those inputs, so cached results are identical to fresh ones.
    Cells on one transformer with equal charger power share a power flow, and repeated runs on the same
    grid (tests, re-runs) reuse earlier power flows.
    """

    def __init__(self, grid: PandapowerGrid, zones_sig: int) -> None:
        self._grid = grid
        self._sig = zones_sig

    def transformer_for_cell(self, h3_id: str) -> str:
        return self._grid.transformer_for_cell(h3_id)

    def check(self, extra_load_kw: pd.DataFrame) -> pd.DataFrame:
        key = (self._sig, tuple(extra_load_kw.transformer_id),
               tuple(pd.to_datetime(extra_load_kw.ts, utc=True).astype("int64")),
               tuple(np.round(extra_load_kw.extra_load_kw.to_numpy(float), 9)))
        if key not in _CHECK_CACHE:
            if len(_CHECK_CACHE) >= _CHECK_CACHE_MAX:
                _CHECK_CACHE.clear()
            _CHECK_CACHE[key] = self._grid.check(extra_load_kw)
        return _CHECK_CACHE[key].copy()


def plan_investment(cells: pd.DataFrame, grid_zones: pd.DataFrame, ts: pd.DatetimeIndex, *,
                    n_sites: int | None = None, budget_eur: float | None = None) -> InvestmentPlan:
    """Score every cell x charger type, select a portfolio, and collect grid alerts.

    `n_sites` and `budget_eur` default to `planning.max_sites` / `planning.budget_eur` in the config.
    """
    cfg = load_config()
    n_sites = int(planning_param(cfg, "max_sites")) if n_sites is None else n_sites
    budget_eur = planning_param(cfg, "budget_eur") if budget_eur is None else budget_eur
    ts_iso = ts[0].isoformat()
    alerts: list[dict] = []
    cells, zones, n_relabelled = relabel_to_h3(cells, grid_zones)
    if n_relabelled:
        alerts.append(alert(ts_iso, f"planning_ids_relabelled: {n_relabelled} cell ids are not H3 and were "
                                    "mapped onto H3 cells (synthetic data)"))
    grid = PandapowerGrid()
    grid.build(zones)
    zones_sig = int(pd.util.hash_pandas_object(zones, index=False).sum())
    assessments = SitePlanner().score(cells, planning_forecast(cells, ts), _MemoGrid(grid, zones_sig))
    transformer_of = dict(zip(zones.h3_id, zones.transformer_id))
    selection = ilp_select(assessments, budget_eur, n_sites, transformer_of)
    alerts += base_load_alerts(grid, ts)
    alerts += infeasible_alerts(assessments, ts_iso)
    return InvestmentPlan(assessments=assessments, selection=selection, alerts=alerts)
