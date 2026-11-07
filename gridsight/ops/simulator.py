"""Hub simulator: replays charging sessions in 15-minute steps under a pluggable controller.

Each session is a demand of `kwh_delivered` that can be served between `connect_ts` and
`disconnect_ts`. A controller decides per-step power for the active sessions. Output rows
follow the `schedule` contract (hub_id, charger_id=station_id, ts, power_kw, binding_constraint);
if several sessions overlap on one station their power is summed in one row.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from gridsight.contracts.schemas import validate

STEP_MIN = 15
STEP_H = STEP_MIN / 60.0
DEFAULT_CHARGER_KW = 22.0

# A controller maps (per-session power limits in kW, hub cap in kW or None) -> per-session power.
Controller = Callable[[np.ndarray, "float | None"], np.ndarray]


def uncontrolled(limits_kw: np.ndarray, hub_cap_kw: float | None) -> np.ndarray:
    """Every session charges at its own limit; the hub cap is ignored (may overload)."""
    return limits_kw.astype(float).copy()


def equal_share(limits_kw: np.ndarray, hub_cap_kw: float | None) -> np.ndarray:
    """Split hub capacity equally among active sessions (water-filling, per-session limits)."""
    if hub_cap_kw is None:
        return limits_kw.astype(float).copy()
    power = np.zeros(len(limits_kw), dtype=float)
    remaining_cap = float(hub_cap_kw)
    todo = list(np.argsort(limits_kw))  # smallest limit first
    while todo:
        share = remaining_cap / len(todo)
        i = todo[0]
        if limits_kw[i] <= share:
            power[i] = limits_kw[i]
            remaining_cap -= limits_kw[i]
            todo.pop(0)
        else:
            for j in todo:
                power[j] = share
            break
    return power


CONTROLLERS: dict[str, Controller] = {"uncontrolled": uncontrolled, "equal_share": equal_share}


def _empty_schedule() -> pd.DataFrame:
    return validate("schedule", pd.DataFrame({
        "hub_id": pd.Series(dtype=str), "charger_id": pd.Series(dtype=str),
        "ts": pd.Series(dtype="datetime64[ns, UTC]"), "power_kw": pd.Series(dtype=float),
        "binding_constraint": pd.Series(dtype=str)}))


def simulate_hub(sessions: pd.DataFrame, hub_id: str, controller: str | Controller = "uncontrolled",
                 hub_cap_kw: float | None = None,
                 charger_max_kw: float | dict[str, float] = DEFAULT_CHARGER_KW) -> pd.DataFrame:
    """Replay the sessions of one hub; return a `schedule` DataFrame (zero-power steps omitted).

    Power is constant within a step; a partial first/last step reports the step-average power.
    binding_constraint per row: `transformer` if the hub cap reduced a session below its own
    limit, else `departure` if the session leaves with energy still unserved, else `none`.

    Zero-duration sessions (disconnect_ts == connect_ts) have no time window to charge in, so
    they cannot be served. Their kwh_delivered is not silently dropped: each such session with
    energy > 0 gets one zero-power row at the 15-minute step of its connect_ts, with
    binding_constraint `departure` (energy left unserved). The schedule contract has no
    unserved-energy column, so the kWh amount itself is only available from the sessions.
    """
    ctrl = CONTROLLERS[controller] if isinstance(controller, str) else controller
    s = sessions[sessions.site_id == hub_id].reset_index(drop=True)
    if s.empty:
        return _empty_schedule()
    step = pd.Timedelta(minutes=STEP_MIN)
    t0, t1 = s.connect_ts.min().floor(f"{STEP_MIN}min"), s.disconnect_ts.max()
    remaining = s.kwh_delivered.to_numpy(dtype=float).copy()
    if isinstance(charger_max_kw, dict):
        own = s.station_id.map(lambda k: charger_max_kw.get(k, DEFAULT_CHARGER_KW)).to_numpy(float)
    else:
        own = np.full(len(s), float(charger_max_kw))
    conn = s.connect_ts.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()
    disc = s.disconnect_ts.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()
    instant = disc <= conn  # zero-duration sessions: no time window, never active
    prio = {"none": 0, "departure": 1, "transformer": 2}
    rows = []
    for t in pd.date_range(t0, t1, freq=step):
        tn = t.tz_convert("UTC").tz_localize(None).to_datetime64()
        te = tn + np.timedelta64(STEP_MIN, "m")
        active = np.where((conn < te) & (disc > tn) & (remaining > 1e-9) & ~instant)[0]
        if active.size == 0:
            continue
        avail_h = (np.minimum(disc[active], te) - np.maximum(conn[active], tn)) / np.timedelta64(1, "h")
        limits = np.minimum(own[active], remaining[active] / np.maximum(avail_h, 1e-9))
        p = ctrl(limits, hub_cap_kw)
        served = p * avail_h
        unserved = (disc[active] <= te) & (remaining[active] - served > 1e-6)
        remaining[active] = np.maximum(remaining[active] - served, 0.0)
        for k, i in enumerate(active):
            if p[k] <= 0:
                continue
            label = "transformer" if p[k] < limits[k] - 1e-9 else ("departure" if unserved[k] else "none")
            rows.append((s.station_id[i], t, float(served[k] / STEP_H), prio[label]))
    # Zero-duration sessions with energy: report the demand as unserved at the connect step.
    for i in np.where(instant & (s.kwh_delivered.to_numpy(dtype=float) > 1e-9))[0]:
        t = s.connect_ts.iloc[i].floor(f"{STEP_MIN}min")  # same tz as the loop's step stamps
        rows.append((s.station_id[i], t, 0.0, prio["departure"]))
    if not rows:
        return _empty_schedule()
    df = pd.DataFrame(rows, columns=["charger_id", "ts", "power_kw", "_p"])
    g = df.groupby(["charger_id", "ts"], as_index=False).agg(power_kw=("power_kw", "sum"), _p=("_p", "max"))
    inv = {v: k for k, v in prio.items()}
    g["binding_constraint"] = g["_p"].map(inv)
    g["hub_id"] = hub_id
    g["ts"] = pd.to_datetime(g["ts"], utc=True)
    out = g[["hub_id", "charger_id", "ts", "power_kw", "binding_constraint"]]
    return validate("schedule", out.sort_values(["ts", "charger_id"]).reset_index(drop=True))


def hub_load(schedule: pd.DataFrame) -> pd.Series:
    """Total hub power (kW) per 15-minute step."""
    return schedule.groupby("ts").power_kw.sum()
