"""Session-aware counterfactuals using an existing learned grid model.

Rows are hypothetical vehicles on independent virtual connectors, not a reconstruction
of real connector occupancy. Proxy energy becomes available at connection and can only
be served until disconnection. An earliest-departure rule shares each candidate cap;
it is an experiment policy, not a replacement for the application's LP controller.

Charging is allocated at connection, departure and energy-completion boundaries inside
each quarter-hour. Energy uses the exact overlap duration. Grid predictions use the
maximum charging power inside the quarter-hour, so flagged quarter-hours conservatively
count intervals containing a violation, rather than exact violation durations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from gridsight.ops.simulator import STEP_H

_ENERGY_EPS = 1e-9
_NS_PER_HOUR = 3_600_000_000_000
_SESSION_OUTPUTS = {
    "scenario", "cap_kw", "delivered_kwh", "remaining_kwh", "unmet_departure_kwh", "pending_kwh",
    "status", "first_charge_ts", "last_charge_ts",
}


def _utc_index(values, name: str) -> pd.DatetimeIndex:
    try:
        if any(pd.Timestamp(value).tzinfo is None for value in values):
            raise ValueError("timestamps must include a timezone")
        index = pd.DatetimeIndex(pd.to_datetime(values, utc=True))
        if index.hasnans:
            raise ValueError("timestamps cannot be null")
        return index
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {name}: {exc}") from exc


def _background(model, base_kw: pd.Series) -> tuple[pd.DatetimeIndex, np.ndarray]:
    if not isinstance(base_kw, pd.Series) or not isinstance(base_kw.index, pd.DatetimeIndex):
        raise ValueError("base_kw must be a Series with a timezone-aware 15-minute DatetimeIndex")
    index = _utc_index(base_kw.index, "background timestamps")
    if (not len(index) or not index.is_unique or not index.is_monotonic_increasing
            or not (index == index.floor("15min")).all()
            or (len(index) > 1 and not (index[1:] - index[:-1] == pd.Timedelta(minutes=15)).all())):
        raise ValueError("background timestamps must be nonempty, sorted, unique and spaced every 15 minutes")
    try:
        base = base_kw.to_numpy(dtype=float)
        if not np.isfinite(base).all() or (base < 0).any() or (base > model.spec.max_base_kw).any():
            raise ValueError("outside the grid model's supported background-load domain")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid background load: {exc}") from exc
    return index, base


def _sessions(sessions: pd.DataFrame, energy_column: str, start: pd.Timestamp, charger_max_kw: float):
    required = {"session_id", "connect_ts", "disconnect_ts", energy_column}
    if not isinstance(sessions, pd.DataFrame) or not required <= set(sessions):
        raise ValueError(f"sessions need columns {sorted(required)}")
    if _SESSION_OUTPUTS & set(sessions):
        raise ValueError("sessions contain reserved rollout-result columns")
    frame = sessions.copy().reset_index(drop=True)
    if frame.session_id.isna().any() or not frame.session_id.map(lambda value: isinstance(value, str)).all():
        raise ValueError("session_id must contain non-null strings")
    if frame.session_id.duplicated().any():
        raise ValueError("session_id must be unique")
    connect = _utc_index(frame.connect_ts, "connect_ts")
    disconnect = _utc_index(frame.disconnect_ts, "disconnect_ts")
    if (disconnect < connect).any():
        raise ValueError("disconnect_ts must be at or after connect_ts")
    frame["connect_ts"], frame["disconnect_ts"] = connect, disconnect
    try:
        energy = frame[energy_column].to_numpy(dtype=float)
        prior = (frame.initial_delivered_kwh.to_numpy(dtype=float) if "initial_delivered_kwh" in frame
                 else np.zeros(len(frame)))
        own = (frame.max_power_kw.to_numpy(dtype=float) if "max_power_kw" in frame
               else np.full(len(frame), charger_max_kw))
        if (not np.isfinite(energy).all() or (energy < 0).any() or not np.isfinite(prior).all()
                or (prior < 0).any() or (prior > energy).any()):
            raise ValueError("proxy energy and prior delivered energy must be finite, with 0 <= prior <= proxy")
        if (prior[connect >= start] > 0).any():
            raise ValueError("initial_delivered_kwh is allowed only for carry-in sessions connected before the horizon")
        if not np.isfinite(own).all() or (own < 0).any():
            raise ValueError("per-session max_power_kw must be finite and nonnegative")
        own = np.minimum(own, charger_max_kw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid session energy or charger limit: {exc}") from exc
    frame["initial_delivered_kwh"] = prior
    # Convert explicitly to nanoseconds: pandas may retain a coarser datetime unit.
    conn_ns = connect.as_unit("ns").asi8
    disc_ns = disconnect.as_unit("ns").asi8
    return frame, conn_ns, disc_ns, energy - prior, own


def _grid_limits(model):
    try:
        loading = float(model.metadata["grid_limits"]["max_loading_pct"])
        voltage = np.asarray(model.metadata["grid_limits"]["voltage_pu"], dtype=float)
        if (not np.isfinite(loading) or loading <= 0 or voltage.shape != (2,)
                or not np.isfinite(voltage).all() or not 0 < voltage[0] <= voltage[1]):
            raise ValueError("invalid thresholds")
        return loading, voltage
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("grid model needs valid saved grid_limits") from exc


def _simulate(index, sessions, conn, disc, need, own, cap):
    start = index[0].value
    end = (index[-1] + pd.Timedelta(minutes=15)).value
    # Already-departed rows are retained for transparency, but their unmet energy is
    # outside this counterfactual. A zero-duration arrival exactly at start is in scope.
    expired = (disc < start) | ((disc == start) & (conn < start))
    scope = (conn < end) & ~expired
    remaining = need.copy()
    delivered = np.zeros(len(sessions))
    first_charge = np.full(len(sessions), pd.NaT.value, dtype=np.int64)
    last_charge = first_charge.copy()
    priority = np.lexsort((sessions.session_id.to_numpy(dtype=str), disc))
    rows = []
    for step, timestamp in enumerate(index):
        left, right = timestamp.value, (timestamp + pd.Timedelta(minutes=15)).value
        boundaries = np.unique(np.r_[left, right, conn[(conn > left) & (conn < right)],
                                     disc[(disc > left) & (disc < right)]])
        delivered_before = float(delivered.sum())
        arrived_before = scope & (conn <= left)
        peak = 0.0
        for lo, hi in zip(boundaries[:-1], boundaries[1:]):
            available_h = float(hi - lo) / _NS_PER_HOUR
            elapsed_h = 0.0
            connected = scope & (conn <= lo) & (disc > lo)
            while available_h > 1e-12 and cap > 0:
                active = priority[connected[priority] & (remaining[priority] > _ENERGY_EPS) & (own[priority] > 0)]
                if not len(active):
                    break
                rates = np.zeros(len(sessions))
                budget = cap
                for session in active:
                    rates[session] = min(own[session], budget)
                    budget -= rates[session]
                    if budget <= 1e-12:
                        break
                charging = np.flatnonzero(rates > 0)
                duration_h = min(available_h, float((remaining[charging] / rates[charging]).min()))
                peak = max(peak, float(rates.sum()))
                served = np.minimum(remaining, rates * duration_h)
                remaining = np.maximum(0.0, remaining - served)
                delivered += served
                begin_ns = int(lo) + round(elapsed_h * _NS_PER_HOUR)
                finish_ns = min(int(hi), int(lo) + round((elapsed_h + duration_h) * _NS_PER_HOUR))
                newly_charging = charging[first_charge[charging] == pd.NaT.value]
                first_charge[newly_charging] = begin_ns
                last_charge[charging] = finish_ns
                available_h = max(0.0, available_h - duration_h)
                elapsed_h += duration_h
        arrived = scope & (conn < right)
        departed = arrived & (disc <= right)
        active_after = arrived & (disc > right)
        delivered_step = float(delivered.sum()) - delivered_before
        outstanding = max(0.0, float(need[arrived].sum()) - float(delivered.sum()))
        new_arrivals = scope & (conn >= left) & (conn < right)
        arrived_energy = float(need[new_arrivals].sum())
        if step == 0:
            arrived_energy += float(need[scope & (conn < left)].sum())
        rows.append({
            "step": step, "ts": timestamp, "action_kw": cap, "applied_power_kw": delivered_step / STEP_H,
            "peak_applied_power_kw": peak, "grid_query_power_kw": peak,
            "grid_response_basis": "maximum_within_step", "delivered_kwh": delivered_step,
            "remaining_before_kwh": max(0.0, float(need[arrived_before].sum()) - delivered_before),
            "remaining_kwh": outstanding, "active_remaining_kwh": float(remaining[active_after].sum()),
            "cumulative_unserved_kwh": float(remaining[departed].sum()),
            "arrived_proxy_kwh": arrived_energy, "cumulative_arrived_proxy_kwh": float(need[arrived].sum()),
            "arrivals": int(new_arrivals.sum()), "connected_sessions": int(active_after.sum()),
        })
    departed = scope & (disc <= end)
    pending = scope & (disc > end)
    status = np.full(len(sessions), "not_arrived", dtype=object)
    status[expired] = "expired_before_horizon"
    status[departed & (remaining <= _ENERGY_EPS)] = "departed_met"
    status[departed & (remaining > _ENERGY_EPS)] = "departed_unserved"
    status[pending & (remaining <= _ENERGY_EPS)] = "connected_met"
    status[pending & (remaining > _ENERGY_EPS)] = "connected_pending"
    details = sessions.assign(delivered_kwh=delivered, remaining_kwh=remaining,
                              unmet_departure_kwh=np.where(departed, remaining, 0.0),
                              pending_kwh=np.where(pending, remaining, 0.0), status=status,
                              first_charge_ts=pd.to_datetime(first_charge, utc=True),
                              last_charge_ts=pd.to_datetime(last_charge, utc=True))
    departures_with_need = departed & (need > _ENERGY_EPS)
    totals = {"arrived_proxy_kwh": float(need[scope].sum()), "n_arrived": int(scope.sum()),
              "n_departed": int(departed.sum()), "delivered_kwh": float(delivered.sum()),
              "remaining_kwh": float(remaining[scope].sum()),
              "unmet_departure_kwh": float(remaining[departed].sum()),
              "pending_kwh": float(remaining[pending].sum()),
              "served_share": (float((remaining[departures_with_need] <= _ENERGY_EPS).mean())
                               if departures_with_need.any() else float("nan"))}
    return pd.DataFrame(rows), details, totals


def compare_session_caps(model, sessions: pd.DataFrame, base_kw: pd.Series, caps_kw=(20.0, 60.0),
                         charger_max_kw: float = 6.6, power_factor=0.95, supply_voltage_pu=1.0,
                         energy_column: str = "energy_proxy_kwh") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare two caps on exactly the same supplied hypothetical sessions.

    ``base_kw`` has consecutive UTC quarter-hour timestamps. Each session needs
    ``session_id``, ``connect_ts``, ``disconnect_ts`` and ``energy_column``; optional
    ``max_power_kw`` can lower its independent connector limit. Ties in the earliest
    departure policy are broken by session ID, so input row order does not affect it.

    Carry-in proxy energy is assumed still outstanding at the horizon start unless
    ``initial_delivered_kwh`` explicitly records earlier delivery. Expired and future
    sessions remain in the result table but are excluded from preview demand totals.
    Unserved energy at departure and energy pending beyond the horizon are separate.
    ``served_share`` concerns positive-need sessions whose departure is in the preview.

    Returns ``(rollouts, summary, session_results)``. Rollout ``remaining_kwh`` is
    arrived demand not delivered, including already-departed unmet energy; the active
    queue and cumulative departed unmet energy are also exposed separately. Charging
    ``applied_power_kw`` is the quarter-hour average, while ``grid_query_power_kw``
    is its instantaneous maximum used for learned loading and voltage predictions.
    """
    index, base = _background(model, base_kw)
    try:
        caps = np.asarray(caps_kw, dtype=float)
        charger = float(charger_max_kw)
        if (caps.shape != (2,) or not np.isfinite(caps).all() or (caps < 0).any()
                or (caps > model.spec.max_charge_kw).any()):
            raise ValueError("choose two finite caps within the grid model's supported charging domain")
        if not np.isfinite(charger) or charger <= 0:
            raise ValueError("charger_max_kw must be finite and positive")
        pf = np.broadcast_to(np.asarray(power_factor, dtype=float), base.shape)
        vm = np.broadcast_to(np.asarray(supply_voltage_pu, dtype=float), base.shape)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid caps, charger limit or grid context: {exc}") from exc
    prepared, conn, disc, need, own = _sessions(sessions, energy_column, index[0], charger)
    loading_limit, voltage_limits = _grid_limits(model)
    rollouts, summaries, session_results = [], [], []
    for scenario, cap in zip(("A", "B"), caps):
        frame, details, totals = _simulate(index, prepared, conn, disc, need, own, float(cap))
        prediction = model.predict(base, frame.grid_query_power_kw.to_numpy(), pf, vm)
        if not isinstance(prediction, pd.DataFrame) or len(prediction) != len(index):
            raise ValueError("grid model returned an unexpected prediction shape")
        required = ["loading_pct", "voltage_pu"]
        if not set(required) <= set(prediction):
            raise ValueError("grid model predictions need loading_pct and voltage_pu")
        numeric = required + [name for name in prediction if name.endswith("_std")]
        if not np.isfinite(prediction[numeric].to_numpy(dtype=float)).all():
            raise ValueError("grid model predictions must be finite")
        if any((prediction[name] < 0).any() for name in numeric if name.endswith("_std")):
            raise ValueError("grid model disagreement must be nonnegative")
        frame = pd.concat([frame, prediction.reset_index(drop=True)], axis=1).assign(
            scenario=scenario, cap_kw=float(cap), base_load_kw=base, power_factor=pf, supply_voltage_pu=vm)
        frame["overload"] = frame.loading_pct > loading_limit
        frame["voltage_violation"] = ~frame.voltage_pu.between(*voltage_limits)
        summaries.append({"scenario": scenario, "cap_kw": float(cap), **totals,
                          "peak_loading_pct": float(frame.loading_pct.max()),
                          "min_voltage_pu": float(frame.voltage_pu.min()),
                          "overload_hours": float(frame.overload.sum() * STEP_H),
                          "voltage_violation_hours": float(frame.voltage_violation.sum() * STEP_H)})
        rollouts.append(frame)
        session_results.append(details.assign(scenario=scenario, cap_kw=float(cap)))
    return (pd.concat(rollouts, ignore_index=True), pd.DataFrame(summaries),
            pd.concat(session_results, ignore_index=True))
