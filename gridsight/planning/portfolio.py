"""Portfolio selection: pick (cell, charger type) sites under budget, grid and spacing constraints.

`ilp_select` solves a small integer program (scipy HiGHS) maximising total NPV; `greedy_select` is the
"top-N by score" baseline. Both read `site_assessment` rows (only `feasible` rows are candidates) and
return the chosen rows. `compare` reports objective value and runtime of both.

Constraints (identical for both methods):
  * at most `n_sites` sites and at most one charger type per cell;
  * total capex <= `budget_eur`;
  * selected sites are at least `min_distance_m` apart (cell-centre distance);
  * per transformer, summed charger power <= the transformer's headroom before any new load,
    recovered from the assessments (`min_headroom_kw + power_kw`, the smallest over its candidates).
"""
from __future__ import annotations

import json
import time
from collections.abc import Mapping

import h3
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from gridsight.contracts.config import load_config
from gridsight.contracts.schemas import validate

# Keys under `planning:` in configs/default.yaml, which is the single source of truth. These code defaults
# apply only to a config dict that lacks the section (e.g. hand-built test configs).
DEFAULTS = {
    "budget_eur": 100_000.0,        # capex budget for the portfolio
    "max_sites": 3,                 # max sites in the portfolio
    "min_site_distance_m": 600.0,   # spacing between selected sites (avoids cannibalisation)
    "time_limit_s": 30.0,           # ILP time limit; without any incumbent the greedy result is used
}
EARTH_RADIUS_M = 6_371_000.0


def planning_param(cfg: dict, key: str) -> float:
    return float(cfg.get("planning", {}).get(key, DEFAULTS[key]))


def _candidates(assessments: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Feasible, positive-NPV rows in a canonical order, with capex, power and headroom columns."""
    validate("site_assessment", assessments)
    types = cfg["financial"]["charger_types"]
    df = assessments[assessments.feasible].copy()
    df = df[df.charger_type.isin(types) & (df.npv_eur > 0)]
    df["capex_eur"] = df.charger_type.map(lambda t: float(types[t]["capex_eur"]))
    df["power_kw"] = df.charger_type.map(lambda t: float(types[t]["power_kw"]))
    df["headroom_before_kw"] = [
        json.loads(b).get("min_headroom_kw", np.inf) + p for b, p in zip(df.score_breakdown, df.power_kw)]
    return df.sort_values(["h3_id", "charger_type"]).reset_index(drop=True)


def _distance_matrix_m(h3_ids: list[str]) -> np.ndarray:
    ll = np.radians([h3.cell_to_latlng(c) for c in h3_ids])
    lat, lon = ll[:, 0][:, None], ll[:, 1][:, None]
    a = np.sin((lat - lat.T) / 2) ** 2 + np.cos(lat) * np.cos(lat.T) * np.sin((lon - lon.T) / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


class _Problem:
    """Shared constraint data so ILP and greedy cannot disagree on feasibility."""

    def __init__(self, cand: pd.DataFrame, transformer_of: Mapping[str, str] | None, min_dist_m: float):
        self.cand = cand
        self.n = len(cand)
        cells = list(dict.fromkeys(cand.h3_id))
        dmat = _distance_matrix_m(cells) if cells else np.zeros((0, 0))
        idx = {c: i for i, c in enumerate(cells)}
        ci = np.array([idx[c] for c in cand.h3_id], dtype=int)
        # conflict[i, j]: rows i and j may not both be selected (same cell, or too close)
        self.conflict = ((dmat[np.ix_(ci, ci)] < min_dist_m) | (ci[:, None] == ci[None, :]))
        np.fill_diagonal(self.conflict, False)
        tid = [(transformer_of or {}).get(c, f"cell:{c}") for c in cand.h3_id]
        self.tid = np.array(tid, dtype=object)
        self.tcap = {t: float(cand.headroom_before_kw[self.tid == t].min()) for t in dict.fromkeys(tid)}

    def admits(self, chosen: list[int], i: int, budget: float, n_sites: int) -> bool:
        c = self.cand
        if len(chosen) >= n_sites or c.capex_eur[chosen].sum() + c.capex_eur[i] > budget + 1e-9:
            return False
        if self.conflict[i, chosen].any():
            return False
        same = [j for j in chosen if self.tid[j] == self.tid[i]]
        return c.power_kw[same].sum() + c.power_kw[i] <= self.tcap[self.tid[i]] + 1e-9


def _result(cand: pd.DataFrame, chosen: list[int], columns) -> pd.DataFrame:
    return cand.loc[sorted(chosen), list(columns)].reset_index(drop=True)


def _required(prob: _Problem, required: list[tuple[str, str]] | None, budget: float, n_sites: int) -> list[int]:
    """Validate manually pinned sites against the same constraints as automatic choices."""
    indices = {(r.h3_id, r.charger_type): i for i, r in enumerate(prob.cand.itertuples())}
    chosen = []
    for key in dict.fromkeys(required or []):
        if key not in indices:
            raise ValueError(f"Added site {key[0]} ({key[1]}) is filtered out, infeasible or has non-positive NPV. "
                             "Change the assumptions or remove it from the plan.")
        i = indices[key]
        if not prob.admits(chosen, i, budget, n_sites):
            raise ValueError("Added sites exceed the budget, site count, spacing or transformer constraints. "
                             "Adjust the controls or remove a site from the plan.")
        chosen.append(i)
    return chosen


def greedy_select(assessments: pd.DataFrame, budget_eur: float, n_sites: int,
                  transformer_of: Mapping[str, str] | None = None, config: dict | None = None, *,
                  required: list[tuple[str, str]] | None = None) -> pd.DataFrame:
    """Baseline: walk candidates by score (desc) and keep each one that still satisfies every constraint."""
    cfg = config if config is not None else load_config()
    cand = _candidates(assessments, cfg)
    prob = _Problem(cand, transformer_of, planning_param(cfg, "min_site_distance_m"))
    order = sorted(range(prob.n), key=lambda i: (-cand.score[i], cand.h3_id[i], cand.charger_type[i]))
    chosen = _required(prob, required, budget_eur, n_sites)
    for i in order:
        if i not in chosen and prob.admits(chosen, i, budget_eur, n_sites):
            chosen.append(i)
    return _result(cand, chosen, assessments.columns)


def ilp_select(assessments: pd.DataFrame, budget_eur: float, n_sites: int,
               transformer_of: Mapping[str, str] | None = None, config: dict | None = None, *,
               required: list[tuple[str, str]] | None = None) -> pd.DataFrame:
    """Maximise total NPV subject to the module constraints. Falls back to greedy if no solution is found."""
    cfg = config if config is not None else load_config()
    cand = _candidates(assessments, cfg)
    prob = _Problem(cand, transformer_of, planning_param(cfg, "min_site_distance_m"))
    pinned = _required(prob, required, budget_eur, n_sites)
    if cand.empty:
        return assessments.iloc[0:0].reset_index(drop=True)
    n = prob.n
    rows, ub = [], []

    def add(vec, bound):
        rows.append(vec)
        ub.append(bound)

    add(np.ones(n), n_sites)
    add(cand.capex_eur.to_numpy(), budget_eur)
    for t, cap in prob.tcap.items():
        add(np.where(prob.tid == t, cand.power_kw.to_numpy(), 0.0), cap)
    for i, j in zip(*np.nonzero(np.triu(prob.conflict, 1))):   # pairwise spacing / one type per cell
        v = np.zeros(n)
        v[[i, j]] = 1.0
        add(v, 1.0)
    lower = np.zeros(n)
    lower[pinned] = 1
    res = milp(c=-cand.npv_eur.to_numpy(), integrality=np.ones(n), bounds=Bounds(lower, 1),
               constraints=LinearConstraint(np.array(rows), -np.inf, np.array(ub)),
               options={"time_limit": planning_param(cfg, "time_limit_s")})
    if res.x is None:
        return greedy_select(assessments, budget_eur, n_sites, transformer_of, cfg, required=required)
    chosen = [i for i in range(n) if res.x[i] > 0.5]
    return _result(cand, chosen, assessments.columns)


def compare(assessments: pd.DataFrame, budget_eur: float, n_sites: int,
            transformer_of: Mapping[str, str] | None = None, config: dict | None = None) -> pd.DataFrame:
    """One row per method: objective (total NPV, EUR), capex, sites, runtime in seconds."""
    cfg = config if config is not None else load_config()
    types = cfg["financial"]["charger_types"]
    out = []
    for name, fn in (("ilp", ilp_select), ("greedy", greedy_select)):
        t0 = time.perf_counter()
        sel = fn(assessments, budget_eur, n_sites, transformer_of, cfg)
        runtime = time.perf_counter() - t0
        out.append({"method": name, "objective_npv_eur": float(sel.npv_eur.sum()),
                    "capex_eur": float(sum(types[t]["capex_eur"] for t in sel.charger_type)),
                    "n_sites": len(sel), "runtime_s": runtime})
    return pd.DataFrame(out)
