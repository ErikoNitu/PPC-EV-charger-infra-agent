"""Operations stage of the pipeline (GRI-49): one hub, next 24 h, LP controller vs uncontrolled charging.

Inputs come from `gridsight.agent.real_data.OpsCase`: the hub's sessions for the run day, its cell and
(synthetic) transformer. The LP keeps a reserve for arrivals it cannot see yet: the Model A P90 forecast
of the hub's hourly energy (kWh per hour = average kW), as the scope doc specifies (section 5b).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from gridsight.grid.network import PandapowerGrid
from gridsight.ops import kpis
from gridsight.ops.lp_controller import _hourly_lookup, simulate_hub_lp
from gridsight.ops.simulator import STEP_H, simulate_hub

PV_KWP = 50.0   # rooftop PV assumed at the hub (scope doc 5b); only used for the self-consumption KPI
HEADROOM_MARGIN = 0.95   # same default as simulate_hub_lp: the LP sees 95% of the grid-check headroom


@dataclass
class OpsResult:
    schedule: pd.DataFrame            # LP schedule (`schedule` contract)
    schedule_uncontrolled: pd.DataFrame
    kpis: pd.DataFrame                # one row per controller
    grid_check: pd.DataFrame          # hub transformer under the LP schedule (`grid_check_result`)
    grid_check_uncontrolled: pd.DataFrame
    alerts: list[dict] = field(default_factory=list)
    timeseries: pd.DataFrame | None = None   # 15-min: power per controller, PV, cap, price, loading (for the UI)
    sessions: pd.DataFrame | None = None     # hub sessions with energy delivered per controller
    meta: dict = field(default_factory=dict)


def p90_reserve(forecast: pd.DataFrame, hub_site: str) -> pd.DataFrame | None:
    f = forecast[forecast.entity_id == hub_site]
    if f.empty:
        return None
    return pd.DataFrame({"ts": f.ts, "p90_kw": f.p90.clip(lower=0.0)}).reset_index(drop=True)


def _grid_check(grid: PandapowerGrid, tid: str, schedule: pd.DataFrame, steps: pd.DatetimeIndex) -> pd.DataFrame:
    load = schedule.groupby("ts").power_kw.sum().reindex(steps, fill_value=0.0)
    req = pd.DataFrame({"transformer_id": tid, "ts": steps, "extra_load_kw": load.clip(lower=0.0).to_numpy()})
    res = grid.check(req)
    return res[res.transformer_id == tid].reset_index(drop=True)


def _kpi_row(name, sessions, schedule, delivered, chk, prices, pv) -> dict:
    served = sessions.assign(kwh_requested=sessions.kwh_delivered,
                             kwh_delivered=sessions.session_id.map(delivered).fillna(0.0).to_numpy() + 1e-6)
    row = {"controller": name,
           "energy_delivered_kwh": float(served.kwh_delivered.sum() - 1e-6 * len(served)),
           "requests_fully_met_share": kpis.requests_fully_met_share(served),
           "energy_cost_eur": kpis.energy_cost_eur(schedule, prices) if len(schedule) else 0.0,
           "peak_demand_kw": kpis.peak_demand_kw(schedule) if len(schedule) else 0.0,
           "transformer_overload_hours": kpis.transformer_overload_hours(chk, STEP_H),
           "voltage_violation_hours": kpis.voltage_violation_hours(chk, STEP_H),
           "max_loading_pct": float(chk.loading_pct.max()) if len(chk) else 0.0}
    try:
        row["pv_self_consumption_share"] = kpis.pv_self_consumption_share(schedule, pv, PV_KWP, window=chk.ts)
    except (ValueError, KeyError, AttributeError):
        row["pv_self_consumption_share"] = float("nan")
    return row


def _hours(mask: pd.Series, ts: pd.Series) -> str:
    t = ts[mask.to_numpy()]
    return f"{t.min():%H:%M}-{(t.max() + pd.Timedelta(minutes=15)):%H:%M} UTC"


def operate_hub(ops, grid_zones: pd.DataFrame, prices: pd.DataFrame, pv: pd.DataFrame | None,
                forecast: pd.DataFrame, ts: pd.DatetimeIndex) -> OpsResult:
    sess, hub, tid = ops.sessions, ops.hub_site, ops.transformer_id
    catalog_kva = float(grid_zones.loc[grid_zones.transformer_id == tid, "rated_kva"].iloc[0])
    if getattr(ops, "transformer_kva", None):   # SYNTHETIC demo-sized hub transformer (GRI-55); other zones untouched
        grid_zones = grid_zones.assign(rated_kva=grid_zones.rated_kva.where(grid_zones.transformer_id != tid,
                                                                             float(ops.transformer_kva)))
    grid = PandapowerGrid()
    grid.build(grid_zones)
    steps = pd.date_range(ts[0], ts[-1] + pd.Timedelta(minutes=45), freq="15min")
    if len(sess):
        end = max(steps[-1], sess.disconnect_ts.max().floor("15min"))
        steps = pd.date_range(ts[0], end, freq="15min")

    lp, delivered_lp = simulate_hub_lp(sess, hub, grid, tid, prices, p90_reserve_kw=p90_reserve(forecast, hub),
                                       charger_max_kw=ops.charger_kw, return_delivered=True)
    per_session = sess.assign(station_id=sess.session_id)   # one row per session gives exact delivered energy
    unc = simulate_hub(per_session, hub, "uncontrolled", hub_cap_kw=None, charger_max_kw=ops.charger_kw)
    delivered_unc = unc.groupby("charger_id").power_kw.sum().mul(STEP_H)
    chk_lp, chk_unc = (_grid_check(grid, tid, s, steps) for s in (lp, unc))
    rows = [_kpi_row("uncontrolled", sess, unc, delivered_unc, chk_unc, prices, pv),
            _kpi_row("lp_p90", sess, lp, delivered_lp, chk_lp, prices, pv)]
    table = pd.DataFrame(rows).set_index("controller")

    iso = ts[0].isoformat()
    alerts = []
    if chk_unc.overload.any() and not chk_lp.overload.any():
        peak_lp = table.loc["lp_p90", "peak_demand_kw"]
        alerts.append(dict(ts=iso, type="alert", message=(
            f"transformer_overload_avoided: {tid} forecast at {chk_unc.loading_pct.max():.0f}% load "
            f"{_hours(chk_unc.overload, chk_unc.ts)} if uncontrolled; LP schedule caps hub {hub} at {peak_lp:.0f} kW")))
    if chk_lp.overload.any():
        alerts.append(dict(ts=iso, type="alert", message=(
            f"transformer_overload: {tid} still at {chk_lp.loading_pct.max():.0f}% under the LP schedule "
            f"{_hours(chk_lp.overload, chk_lp.ts)} (base load alone is near the limit)")))
    unmet = 1.0 - table.loc["lp_p90", "requests_fully_met_share"]
    if unmet > 0:
        alerts.append(dict(ts=iso, type="alert", message=(
            f"unmet_demand: {unmet:.0%} of sessions at {hub} leave before their energy is delivered under the LP")))
    chk_base = _grid_check(grid, tid, lp.iloc[0:0], steps)
    load = lambda s: s.groupby("ts").power_kw.sum().reindex(steps, fill_value=0.0).to_numpy()  # noqa: E731
    pv_kw = (_hourly_lookup(pv.set_index("ts").pv_kw_per_kwp, steps) * PV_KWP if pv is not None and len(pv)
             else np.zeros(len(steps)))
    timeseries = pd.DataFrame({
        "ts": steps, "lp_kw": load(lp), "uncontrolled_kw": load(unc), "pv_kw": pv_kw,
        "cap_kw": chk_base.headroom_kw.to_numpy() * HEADROOM_MARGIN,
        "price_eur_mwh": _hourly_lookup(prices.set_index("ts").eur_per_mwh, steps),
        "loading_lp_pct": chk_lp.loading_pct.to_numpy(), "loading_uncontrolled_pct": chk_unc.loading_pct.to_numpy(),
        "loading_base_pct": chk_base.loading_pct.to_numpy()})
    sessions = sess[["session_id", "station_id", "connect_ts", "disconnect_ts", "kwh_delivered"]].rename(
        columns={"kwh_delivered": "kwh_requested"}).assign(
        kwh_lp=sess.session_id.map(delivered_lp).fillna(0.0).to_numpy(),
        kwh_uncontrolled=sess.session_id.map(delivered_unc).fillna(0.0).to_numpy())
    rated = float(grid_zones.loc[grid_zones.transformer_id == tid, "rated_kva"].iloc[0])
    meta = {"hub_id": hub, "hub_cell": ops.hub_cell, "transformer_id": tid, "rated_kva": rated,
            "charger_kw": ops.charger_kw, "n_chargers": int(sess.station_id.nunique()), "n_sessions": len(sess),
            "pv_kwp": PV_KWP, "battery": "off", "headroom_margin": HEADROOM_MARGIN,
            "analogue_date": str(ops.analogue_date.date()), "source_site": ops.hub_site,
            "rating_synthetic_demo": bool(getattr(ops, "transformer_kva", None)), "catalog_kva": catalog_kva}
    station_of = sess.set_index("session_id").station_id
    unc = unc.assign(charger_id=unc.charger_id.map(station_of))
    unc = unc.groupby(["hub_id", "charger_id", "ts"], as_index=False).agg(
        power_kw=("power_kw", "sum"), binding_constraint=("binding_constraint", lambda tags: "departure" if "departure" in set(tags) else "none"))
    return OpsResult(schedule=lp, schedule_uncontrolled=unc, kpis=table, grid_check=chk_lp, grid_check_uncontrolled=chk_unc, alerts=alerts,
                     timeseries=timeseries, sessions=sessions, meta=meta)
