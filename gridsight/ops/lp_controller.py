"""Receding-horizon LP charging controller with P90 headroom (GRI-27, plan item O3).

At every 15-minute step the controller sees the sessions already connected (not future arrivals),
solves one LP over the next `horizon_steps` steps and commits only the first step, then replans.

LP, per replan:
  minimise  energy cost (price of each step) + a large penalty on energy not served
            + a tiny preference for charging earlier (breaks ties deterministically)
  s.t.      each session gets at most its remaining energy, only while connected, at most its charger kW
            total hub power in step k <= cap_k

Grid headroom: `cap_k` is the transformer headroom from `PandapowerGrid.check` (base load already
included). The current step uses the actual headroom. Future steps use headroom minus the P90 forecast
of demand the controller cannot see yet (`p90_reserve_kw`, kW per hour, e.g. the P90 of arrivals), so
the plan keeps room for arrivals that the P90 forecast says may show up.

Output follows the `schedule` contract. `binding_constraint` per row:
  `transformer`  power cut below the session's own limit because the hub cap was reached
  `price`        power deferred to cheaper steps (hub cap not reached)
  `departure`    session leaves with energy still unserved
  `none`         session charged at its own limit
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from gridsight.contracts.schemas import validate
from gridsight.grid.network import PandapowerGrid
from gridsight.ops.simulator import DEFAULT_CHARGER_KW, STEP_H, STEP_MIN, _empty_schedule

SHORTFALL_EUR_PER_KWH = 10.0   # far above any price, so energy is delivered whenever feasible
EARLY_EUR_PER_KWH_STEP = 1e-6  # tie-break: charge earlier
_PRIO = {"none": 0, "price": 1, "departure": 2, "transformer": 3}
_TOL = 1e-6


def _hourly_lookup(series: pd.Series, ts: pd.DatetimeIndex) -> np.ndarray:
    """Hourly series value at each ts (floored to the hour); gaps filled forward then backward."""
    s = series.sort_index()
    hours = ts.floor("h")
    out = s.reindex(hours)
    if out.isna().any():
        # 15-min steps repeat each hour: union with the unique hours, or the index gets duplicate labels
        out = s.reindex(s.index.union(hours.unique())).ffill().bfill().reindex(hours)
    return out.to_numpy(float)


def headroom_series(grid: PandapowerGrid, transformer_id: str, ts: pd.DatetimeIndex) -> pd.Series:
    """Transformer headroom (kW) at each ts with no extra load (grid check, floored at 0)."""
    req = pd.DataFrame({"transformer_id": transformer_id, "ts": ts, "extra_load_kw": 0.0})
    res = grid.check(req)
    res = res[res.transformer_id == transformer_id].set_index("ts")
    return res["headroom_kw"].reindex(ts)


def plan_step(remaining: np.ndarray, avail_h: np.ndarray, own_kw: np.ndarray, price_eur_kwh: np.ndarray,
              cap_kw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve one horizon LP. avail_h is (sessions, steps) hours of connection in each step.

    Returns (power kW (sessions, steps), unserved kWh per session).
    """
    n, h = avail_h.shape
    nv = n * h + n  # power vars (row-major session, step) then one shortfall var per session
    c = np.zeros(nv)
    for k in range(h):
        c[np.arange(n) * h + k] = (price_eur_kwh[k] + EARLY_EUR_PER_KWH_STEP * k) * avail_h[:, k]
    c[n * h:] = SHORTFALL_EUR_PER_KWH
    a_eq = np.zeros((n, nv))
    for i in range(n):
        a_eq[i, i * h:(i + 1) * h] = avail_h[i]
        a_eq[i, n * h + i] = 1.0
    a_ub = np.zeros((h, nv))
    for k in range(h):
        a_ub[k, np.arange(n) * h + k] = 1.0
    ub = np.where(avail_h > 0, own_kw[:, None], 0.0).ravel()
    bounds = list(zip(np.zeros(n * h), ub)) + [(0.0, None)] * n
    res = linprog(c, A_ub=a_ub, b_ub=np.maximum(cap_kw, 0.0), A_eq=a_eq, b_eq=remaining,
                  bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(f"LP controller: solver failed ({res.message})")
    x = np.maximum(res.x, 0.0)
    return x[:n * h].reshape(n, h), x[n * h:]


def simulate_hub_lp(sessions: pd.DataFrame, hub_id: str, grid: PandapowerGrid, transformer_id: str,
                    prices: pd.DataFrame, p90_reserve_kw: pd.DataFrame | None = None,
                    horizon_steps: int = 32, headroom_margin: float = 0.95, charger_max_kw: float | dict[str, float] = DEFAULT_CHARGER_KW,
                    return_delivered: bool = False, battery=None, return_battery: bool = False):
    """Replay one hub under the receding-horizon LP controller; return a `schedule` DataFrame.

    prices: contract `prices` (ts, eur_per_mwh). p90_reserve_kw: optional (ts, p90_kw) hourly P90 of
    demand not yet visible to the controller; subtracted from headroom for future steps only.
    headroom_margin scales headroom: the grid check's linear headroom estimate is slightly optimistic near
    the limit (see PandapowerGrid.check). With return_delivered=True returns (schedule, delivered kWh per session_id as a Series).

    battery: optional `gridsight.ops.battery.BatteryConfig` (None = no battery, results identical to before).
    The `schedule` contract has no battery column, so it still holds EV charging power only. With
    return_battery=True the battery frame is appended to the returned tuple: columns `ts`, `charge_kw`,
    `discharge_kw`, `soc_kwh` (end of step), `grid_import_kw` (EV + charge - discharge; the transformer cap applies
    to this). Without a battery that frame is empty with the same columns.
    """
    out = _simulate(sessions, hub_id, grid, transformer_id, prices, p90_reserve_kw, horizon_steps, headroom_margin,
                    charger_max_kw, battery)
    sch, remaining_demand, bat = out
    res = [sch]
    if return_delivered:
        res.append(remaining_demand)
    if return_battery:
        res.append(bat)
    return res[0] if len(res) == 1 else tuple(res)


BATTERY_COLUMNS = ["ts", "charge_kw", "discharge_kw", "soc_kwh", "grid_import_kw"]


def _simulate(sessions, hub_id, grid, transformer_id, prices, p90_reserve_kw, horizon_steps, headroom_margin,
              charger_max_kw, battery):
    from gridsight.ops.battery import plan_step_battery

    s = sessions[sessions.site_id == hub_id].reset_index(drop=True)
    if s.empty:
        return _empty_schedule(), pd.Series(dtype=float), pd.DataFrame(columns=BATTERY_COLUMNS)
    step = pd.Timedelta(minutes=STEP_MIN)
    t0 = s.connect_ts.min().floor(f"{STEP_MIN}min")
    t1 = s.disconnect_ts.max()
    grid_ts = pd.date_range(t0, t1 + horizon_steps * step, freq=step)
    headroom = headroom_series(grid, transformer_id, grid_ts).to_numpy(float) * headroom_margin
    price_kwh = _hourly_lookup(prices.set_index("ts")["eur_per_mwh"], grid_ts) / 1000.0
    reserve = np.zeros(len(grid_ts))
    if p90_reserve_kw is not None:
        reserve = _hourly_lookup(p90_reserve_kw.set_index("ts")["p90_kw"], grid_ts)
        reserve = np.nan_to_num(reserve, nan=0.0)

    demand = s.kwh_delivered.to_numpy(float)
    remaining = demand.copy()
    if isinstance(charger_max_kw, dict):
        own = s.station_id.map(lambda k: charger_max_kw.get(k, DEFAULT_CHARGER_KW)).to_numpy(float)
    else:
        own = np.full(len(s), float(charger_max_kw))
    conn = s.connect_ts.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()
    disc = s.disconnect_ts.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()
    one_h = np.timedelta64(1, "h")
    rows = []
    bat_rows = []
    soc = battery.soc0_kwh if battery is not None else 0.0
    for j, t in enumerate(pd.date_range(t0, t1, freq=step)):
        tn = t.tz_convert("UTC").tz_localize(None).to_datetime64()
        te = tn + np.timedelta64(STEP_MIN, "m")
        vis = np.where((conn < te) & (disc > tn) & (remaining > 1e-9))[0]
        starts = tn + np.arange(horizon_steps) * np.timedelta64(STEP_MIN, "m")
        ends = starts + np.timedelta64(STEP_MIN, "m")
        avail = (np.minimum(disc[vis][:, None], ends[None, :])
                 - np.maximum(conn[vis][:, None], starts[None, :])) / one_h
        avail = np.maximum(avail, 0.0)
        live = avail[:, 0] > 0 if vis.size else np.zeros(0, bool)  # skips zero-length sessions (never chargeable)
        if not live.any() and battery is None:
            continue
        vis, avail = vis[live], avail[live]
        cap = headroom[j:j + horizon_steps] - np.r_[0.0, reserve[j + 1:j + horizon_steps]]
        if battery is None:
            power, _ = plan_step(remaining[vis], avail, own[vis], price_kwh[j:j + horizon_steps], cap)
            c0 = d0 = 0.0
        else:
            power, _, ch, dis, _ = plan_step_battery(remaining[vis], avail, own[vis], price_kwh[j:j + horizon_steps],
                                                     cap, battery, soc)
            c0, d0 = float(ch[0]), float(dis[0])
            soc = soc + battery.eta * c0 * STEP_H - d0 * STEP_H / battery.eta
            soc = min(max(soc, battery.soc_min_kwh), battery.capacity_kwh)  # absorbs solver tolerance
        if vis.size == 0:
            bat_rows.append((t, c0, d0, soc, c0 - d0))
            continue
        p0 = power[:, 0]
        served = p0 * avail[:, 0]
        limit = np.minimum(own[vis], remaining[vis] / avail[:, 0])
        at_cap = p0.sum() + c0 - d0 >= max(cap[0], 0.0) - 1e-6
        unserved_dep = (disc[vis] <= te) & (remaining[vis] - served > 1e-6)
        remaining[vis] = np.maximum(remaining[vis] - served, 0.0)
        if battery is not None:
            bat_rows.append((t, c0, d0, soc, served.sum() / STEP_H + c0 - d0))
        for k, i in enumerate(vis):
            if p0[k] <= _TOL:
                continue
            if p0[k] < limit[k] - 1e-6:
                label = "transformer" if at_cap else "price"
            else:
                label = "departure" if unserved_dep[k] else "none"
            rows.append((s.station_id[i], t, float(served[k] / STEP_H), _PRIO[label]))
    if not rows:
        sch = _empty_schedule()
    else:
        df = pd.DataFrame(rows, columns=["charger_id", "ts", "power_kw", "_p"])
        g = df.groupby(["charger_id", "ts"], as_index=False).agg(power_kw=("power_kw", "sum"), _p=("_p", "max"))
        inv = {v: k for k, v in _PRIO.items()}
        g["binding_constraint"] = g["_p"].map(inv)
        g["hub_id"] = hub_id
        g["ts"] = pd.to_datetime(g["ts"], utc=True)
        sch = validate("schedule", g[["hub_id", "charger_id", "ts", "power_kw", "binding_constraint"]]
                       .sort_values(["ts", "charger_id"]).reset_index(drop=True))
    bat = pd.DataFrame(bat_rows, columns=BATTERY_COLUMNS)
    if not bat.empty:
        bat["ts"] = pd.to_datetime(bat["ts"], utc=True)
    return sch, pd.Series(demand - remaining, index=s.session_id, name="kwh_delivered"), bat
