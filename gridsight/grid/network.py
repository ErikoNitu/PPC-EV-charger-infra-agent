"""pandapower model of the study area: MV feeder -> one LV bus per transformer, built from `grid_zones`."""
from __future__ import annotations

import pandapower as pp
import pandas as pd

from gridsight.contracts.config import load_config
from gridsight.contracts.schemas import validate
from gridsight.grid.profiles import POWER_FACTOR, base_load_kw

MV_KV = 20.0
LV_KV = 0.4


class PandapowerGrid:
    """Implements `GridModel` (`build` and `check`). Thresholds come from `configs/default.yaml`."""

    def __init__(self, config: dict | None = None) -> None:
        grid_cfg = (config if config is not None else load_config())["grid"]
        self.max_loading_pct: float = float(grid_cfg["max_loading_pct"])
        self.v_min_pu, self.v_max_pu = (float(v) for v in grid_cfg["voltage_pu"])
        self.net: pp.pandapowerNet | None = None
        self.zones: pd.DataFrame | None = None
        self.transformers: pd.DataFrame | None = None

    def build(self, grid_zones: pd.DataFrame) -> None:
        validate("grid_zones", grid_zones)
        if grid_zones.h3_id.duplicated().any():
            raise ValueError("grid_zones maps a cell to more than one row")
        per_trafo = grid_zones.groupby("transformer_id").agg(
            rated_kva=("rated_kva", "first"), n_rated=("rated_kva", "nunique"),
            n_profiles=("base_load_profile_id", "nunique"),
            base_load_profile_id=("base_load_profile_id", "first"))
        if (per_trafo.n_rated > 1).any() or (per_trafo.n_profiles > 1).any():
            raise ValueError("a transformer must have one rating and one base-load profile")
        self.zones = grid_zones.reset_index(drop=True)
        self.transformers = per_trafo.drop(columns=["n_rated", "n_profiles"])

        net = pp.create_empty_network(name="gridsight")
        mv = pp.create_bus(net, vn_kv=MV_KV, name="MV")
        pp.create_ext_grid(net, mv, vm_pu=1.0)
        for tid, row in self.transformers.iterrows():
            lv = pp.create_bus(net, vn_kv=LV_KV, name=f"LV_{tid}")
            pp.create_transformer_from_parameters(
                net, mv, lv, sn_mva=row.rated_kva / 1000.0, vn_hv_kv=MV_KV, vn_lv_kv=LV_KV,
                vk_percent=6.0, vkr_percent=1.0, pfe_kw=0.0, i0_percent=0.0, name=str(tid))
            pp.create_load(net, lv, p_mw=0.0, q_mvar=0.0, name=str(tid))
        self.net = net

    # --- mapping -----------------------------------------------------------------
    def transformer_for_cell(self, h3_id: str) -> str:
        z = self._zones()
        hit = z.loc[z.h3_id == h3_id, "transformer_id"]
        if hit.empty:
            raise KeyError(f"cell {h3_id!r} is not in any grid zone")
        return hit.iloc[0]

    def transformer_for_site(self, site_id: str, site_cell: dict[str, str]) -> str:
        """Sites carry no coordinates in the contracts, so the caller supplies site -> h3_id."""
        if site_id not in site_cell:
            raise KeyError(f"site {site_id!r} has no cell assigned")
        return self.transformer_for_cell(site_cell[site_id])

    def cells_of(self, transformer_id: str) -> list[str]:
        z = self._zones()
        return z.loc[z.transformer_id == transformer_id, "h3_id"].tolist()

    # --- base load ---------------------------------------------------------------
    def base_load(self, ts: pd.DatetimeIndex) -> pd.DataFrame:
        """Long table (transformer_id, ts, base_load_kw) for every transformer."""
        if self.transformers is None:
            raise RuntimeError("call build() first")
        frames = []
        for tid, row in self.transformers.iterrows():
            s = base_load_kw(row.base_load_profile_id, row.rated_kva, ts)
            frames.append(pd.DataFrame({"transformer_id": tid, "ts": s.index, "base_load_kw": s.values}))
        return pd.concat(frames, ignore_index=True)

    def apply_load(self, loads_kw: dict[str, float]) -> None:
        """Set each transformer's total load (kW, at the module power factor) on the network."""
        net = self._net()
        q_ratio = (1 / POWER_FACTOR**2 - 1) ** 0.5
        for tid, kw in loads_kw.items():
            idx = net.load.index[net.load.name == tid]
            if len(idx) == 0:
                raise KeyError(f"unknown transformer {tid!r}")
            net.load.loc[idx, "p_mw"] = kw / 1000.0
            net.load.loc[idx, "q_mvar"] = kw * q_ratio / 1000.0

    def check(self, extra_load_kw: pd.DataFrame) -> pd.DataFrame:
        """Grid check. `extra_load_kw` has columns transformer_id, ts (UTC), extra_load_kw (>= 0).

        Each transformer's load at a step is its base load plus the extra load (0 when no row).
        Steps checked are the distinct `ts` values given. Returns the `grid_check_result` contract.
        Voltages are at the transformer's LV bus (one bus per transformer, so min == max).
        Headroom is the loading margin to `max_loading_pct` converted to kW at the module power
        factor (linear estimate, a few % optimistic near the limit because losses grow
        quadratically), floored at 0.
        A step whose power flow does not converge is reported for every transformer as overload and
        voltage violation (voltage 0 p.u., linear loading estimate, headroom 0) instead of raising (GRI-50).
        """
        if self.transformers is None:
            raise RuntimeError("call build() first")
        need = {"transformer_id", "ts", "extra_load_kw"}
        if not need <= set(extra_load_kw.columns):
            raise ValueError(f"extra_load_kw needs columns {sorted(need)}")
        if (extra_load_kw.extra_load_kw < 0).any():
            raise ValueError("extra_load_kw must be >= 0")
        unknown = set(extra_load_kw.transformer_id) - set(self.transformers.index)
        if unknown:
            raise KeyError(f"unknown transformer(s) {sorted(unknown)}")
        ts_all = pd.to_datetime(extra_load_kw.ts, utc=True)
        ts_index = pd.DatetimeIndex(sorted(ts_all.unique()))
        extra = (extra_load_kw.assign(ts=ts_all)
                 .groupby(["transformer_id", "ts"]).extra_load_kw.sum())
        base = self.base_load(ts_index).set_index(["transformer_id", "ts"]).base_load_kw
        net = self._net()
        rows = []
        for ts in ts_index:
            total = {tid: float(base[(tid, ts)] + extra.get((tid, ts), 0.0))
                     for tid in self.transformers.index}
            self.apply_load(total)
            try:
                pp.runpp(net)
                converged = True
            except pp.LoadflowNotConverged:
                # GRI-50: no solution means the load is far beyond what the network can carry. Report it as
                # a violation at this step (linear loading estimate, voltage outside limits, no headroom).
                converged = False
            for tid, row in self.transformers.iterrows():
                t_idx = net.trafo.index[net.trafo.name == tid][0]
                if converged:
                    vm = float(net.res_bus.vm_pu[net.trafo.lv_bus[t_idx]])
                    loading = float(net.res_trafo.loading_percent[t_idx])
                else:
                    vm = 0.0
                    loading = 100.0 * total[tid] / (row.rated_kva * POWER_FACTOR)
                margin_pct = self.max_loading_pct - loading
                rows.append({
                    "transformer_id": tid, "ts": ts, "loading_pct": loading,
                    "min_voltage_pu": vm, "max_voltage_pu": vm,
                    "headroom_kw": max(0.0, margin_pct / 100.0 * row.rated_kva * POWER_FACTOR),
                    "overload": (not converged) or loading > self.max_loading_pct,
                    "voltage_violation": not (self.v_min_pu <= vm <= self.v_max_pu)})
        out = pd.DataFrame(rows, columns=["transformer_id", "ts", "loading_pct", "min_voltage_pu",
                                          "max_voltage_pu", "headroom_kw", "overload",
                                          "voltage_violation"])
        validate("grid_check_result", out)
        return out

    def run_powerflow(self) -> pp.pandapowerNet:
        net = self._net()
        pp.runpp(net)
        return net

    def _net(self) -> pp.pandapowerNet:
        if self.net is None:
            raise RuntimeError("call build() first")
        return self.net

    def _zones(self) -> pd.DataFrame:
        if self.zones is None:
            raise RuntimeError("call build() first")
        return self.zones
