"""pandapower model of the study area: MV feeder -> one LV bus per transformer, built from `grid_zones`."""
from __future__ import annotations

import pandapower as pp
import pandas as pd

from gridsight.contracts.schemas import validate
from gridsight.grid.profiles import POWER_FACTOR, base_load_kw

MV_KV = 20.0
LV_KV = 0.4


class PandapowerGrid:
    """Implements `GridModel.build`; `check` is added by ticket G2."""

    def __init__(self) -> None:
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
