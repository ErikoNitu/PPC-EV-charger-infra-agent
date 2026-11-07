"""Compare the LP controller with the O1 baselines on the O2 KPIs (GRI-27). Synthetic data only.

Run: `python -m gridsight.ops.compare` prints a markdown table.
"""
from __future__ import annotations

import pandas as pd

from gridsight.grid.network import PandapowerGrid
from gridsight.ops import kpis
from gridsight.ops.battery import BatteryConfig
from gridsight.ops.lp_controller import headroom_series, simulate_hub_lp
from gridsight.ops.simulator import STEP_H, simulate_hub
from gridsight.synthetic.generate import generate

HUB = "site0"
TRANSFORMER = "T0"
RATED_KVA = 90.0
PV_KWP = 50.0


def p90_arrival_reserve(sessions: pd.DataFrame, hub_id: str, quantile: float = 0.9) -> pd.DataFrame:
    """P90 over days of the hourly demand (kW) of sessions starting in that hour of day, as a stand-in
    for a Model A P90 forecast of arrivals. Computed from the same synthetic data (in-sample)."""
    s = sessions[sessions.site_id == hub_id]
    hourly = (s.kwh_delivered.groupby([s.connect_ts.dt.floor("D"), s.connect_ts.dt.hour]).sum()
              .unstack(fill_value=0.0).reindex(columns=range(24), fill_value=0.0))
    return hourly.quantile(quantile).rename("p90_kw").rename_axis("hour").reset_index()


def _reserve_frame(by_hour: pd.DataFrame, ts_start: pd.Timestamp, ts_end: pd.Timestamp) -> pd.DataFrame:
    ts = pd.date_range(ts_start.floor("h"), ts_end.ceil("h"), freq="h")
    return pd.DataFrame({"ts": ts, "p90_kw": by_hour.set_index("hour").p90_kw.reindex(ts.hour).to_numpy()})


def build_case(seed: int = 42, days: int = 3, first_day: int = 4, rated_kva: float = RATED_KVA):
    """Synthetic case: one hub, one small transformer, `days` days of sessions."""
    data = generate(seed=seed, n_sites=3, days=14)
    s = data["sessions"]
    day0 = s.connect_ts.min().floor("D") + pd.Timedelta(days=first_day)
    window = s[(s.site_id == HUB) & (s.connect_ts >= day0) & (s.connect_ts < day0 + pd.Timedelta(days=days))]
    window = window.reset_index(drop=True)
    zones = data["grid_zones"].assign(transformer_id=TRANSFORMER, rated_kva=rated_kva)
    grid = PandapowerGrid()
    grid.build(zones)
    reserve = _reserve_frame(p90_arrival_reserve(s, HUB), window.connect_ts.min(), window.disconnect_ts.max())
    return window, grid, data["prices"], data["pv_profile"], reserve


def kpi_row(name: str, sessions: pd.DataFrame, schedule: pd.DataFrame, delivered: pd.Series, grid: PandapowerGrid,
            prices: pd.DataFrame, pv: pd.DataFrame) -> dict:
    served = sessions.assign(kwh_requested=sessions.kwh_delivered,
                             kwh_delivered=sessions.session_id.map(delivered).to_numpy())
    load = schedule.groupby("ts").power_kw.sum().rename("extra_load_kw").reset_index()
    load["transformer_id"] = TRANSFORMER
    chk = grid.check(load)
    return {"controller": name,
            "energy_delivered_kwh": kpis.energy_delivered_kwh(served),
            "requests_fully_met_share": kpis.requests_fully_met_share(served.assign(
                kwh_delivered=served.kwh_delivered + 1e-6)),  # 1e-6 absorbs float rounding
            "energy_cost_eur": kpis.energy_cost_eur(schedule, prices),
            "peak_demand_kw": kpis.peak_demand_kw(schedule),
            "pv_self_consumption_share": kpis.pv_self_consumption_share(schedule, pv, PV_KWP),
            "transformer_overload_hours": kpis.transformer_overload_hours(chk, STEP_H),
            "voltage_violation_hours": kpis.voltage_violation_hours(chk, STEP_H)}


def grid_import_schedule(hub_id: str, battery_frame: pd.DataFrame) -> pd.DataFrame:
    """Schedule-shaped hub grid import (EV + battery charge - discharge) for KPIs and the grid check."""
    return pd.DataFrame({"hub_id": hub_id, "charger_id": "grid_import", "ts": battery_frame.ts,
                         "power_kw": battery_frame.grid_import_kw.clip(lower=0.0),
                         "binding_constraint": "none"})


def compare_battery(seed: int = 42, days: int = 3, rated_kva: float = RATED_KVA,
                    battery: BatteryConfig | None = None) -> pd.DataFrame:
    """LP controller with and without a battery on the synthetic hub (KPIs on hub grid import)."""
    battery = battery or BatteryConfig()
    sessions, grid, prices, pv, reserve = build_case(seed, days, rated_kva=rated_kva)
    rows = []
    sch, delivered = simulate_hub_lp(sessions, HUB, grid, TRANSFORMER, prices, p90_reserve_kw=reserve,
                                     return_delivered=True)
    rows.append(kpi_row("lp_p90_no_battery", sessions, sch, delivered, grid, prices, pv))
    sch, delivered, bat = simulate_hub_lp(sessions, HUB, grid, TRANSFORMER, prices, p90_reserve_kw=reserve,
                                          return_delivered=True, battery=battery, return_battery=True)
    imp = grid_import_schedule(HUB, bat)
    row = kpi_row("lp_p90_battery", sessions, imp, delivered, grid, prices, pv)
    row["battery_throughput_kwh"] = float((bat.charge_kw + bat.discharge_kw).sum() * STEP_H)
    # The battery starts part full: credit/charge the change in stored energy at the mean price so the
    # cost is not flattered by draining the initial charge.
    d_soc = float(bat.soc_kwh.iloc[-1] - battery.soc0_kwh)
    mean_price = float(prices.eur_per_mwh.mean()) / 1000.0
    row["battery_soc_change_kwh"] = d_soc
    row["energy_cost_soc_adjusted_eur"] = row["energy_cost_eur"] - d_soc * mean_price * battery.eta
    rows.append(row)
    return pd.DataFrame(rows).set_index("controller")


def compare(seed: int = 42, days: int = 3, rated_kva: float = RATED_KVA) -> pd.DataFrame:
    sessions, grid, prices, pv, reserve = build_case(seed, days, rated_kva=rated_kva)
    ts = pd.date_range(sessions.connect_ts.min().floor("15min"), sessions.disconnect_ts.max(), freq="15min")
    min_headroom = float(headroom_series(grid, TRANSFORMER, ts).min())
    rows = []
    for name, ctrl in (("uncontrolled", "uncontrolled"), ("equal_share", "equal_share")):
        # One charger per session so the schedule gives exact per-session energy (hub load is unchanged).
        per_session = sessions.assign(station_id=sessions.session_id)
        sch = simulate_hub(per_session, HUB, ctrl, hub_cap_kw=min_headroom)
        delivered = sch.groupby("charger_id").power_kw.sum().mul(STEP_H).reindex(sessions.session_id, fill_value=0.0)
        rows.append(kpi_row(name, sessions, sch, delivered, grid, prices, pv))
    sch, delivered = simulate_hub_lp(sessions, HUB, grid, TRANSFORMER, prices, p90_reserve_kw=reserve,
                                     return_delivered=True)
    rows.append(kpi_row("lp_p90", sessions, sch, delivered, grid, prices, pv))
    return pd.DataFrame(rows).set_index("controller")


def to_markdown(df: pd.DataFrame) -> str:
    cols = ["controller", *df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for name, r in df.round(3).iterrows():
        lines.append("| " + " | ".join([name, *(f"{v:g}" for v in r)]) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(to_markdown(compare()))
    print()
    print(to_markdown(compare_battery()))
