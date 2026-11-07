"""Edge-case tests for the hub simulator (GRI-29). Inline sessions only; deterministic; no network."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gridsight.contracts.schemas import validate
from gridsight.ops.simulator import DEFAULT_CHARGER_KW, STEP_H, equal_share, hub_load, simulate_hub, uncontrolled

BASE = pd.Timestamp("2025-06-01 08:00", tz="UTC")


def _sess(rows, site="h"):
    """rows: (station, start offset in minutes, duration in minutes, kwh_delivered)."""
    recs = []
    for i, (st, off_min, dur_min, kwh) in enumerate(rows):
        c = BASE + pd.Timedelta(minutes=off_min)
        recs.append(dict(session_id=f"s{i}", source="synthetic", city="x", site_id=site, station_id=st,
                         connect_ts=c, disconnect_ts=c + pd.Timedelta(minutes=dur_min),
                         done_charging_ts=None, kwh_delivered=kwh, kwh_requested=None,
                         requested_departure_ts=None))
    return pd.DataFrame(recs)


def _energy_by_charger(sch):
    return sch.groupby("charger_id").power_kw.apply(lambda p: float(p.sum() * STEP_H))


# --- controllers ----------------------------------------------------------------------

def test_equal_share_zero_cap_yields_empty_schedule():
    s = _sess([("a", 0, 60, 11.0), ("b", 0, 60, 11.0)])
    sch = simulate_hub(s, "h", "equal_share", hub_cap_kw=0.0)
    validate("schedule", sch)
    assert sch.empty


def test_equal_share_with_none_cap_equals_uncontrolled():
    limits = np.array([3.0, 22.0, 7.5])
    np.testing.assert_allclose(equal_share(limits, None), uncontrolled(limits, None))


def test_equal_share_never_exceeds_cap_and_fills_it_under_full_overlap():
    s = _sess([("a", 0, 60, 100.0), ("b", 0, 60, 100.0), ("c", 0, 60, 100.0), ("d", 0, 60, 100.0)])
    sch = simulate_hub(s, "h", "equal_share", hub_cap_kw=30.0)
    validate("schedule", sch)
    load = hub_load(sch)
    assert (load <= 30.0 + 1e-9).all()
    assert load.iloc[0] == pytest.approx(30.0)  # full overlap: the cap is used fully
    assert sch.groupby("charger_id").power_kw.first().tolist() == pytest.approx([7.5, 7.5, 7.5, 7.5])


def test_cap_above_total_demand_matches_uncontrolled():
    s = _sess([("a", 0, 120, 11.0), ("b", 0, 120, 22.0)])
    unc = simulate_hub(s, "h", "uncontrolled", charger_max_kw=22.0)
    capped = simulate_hub(s, "h", "equal_share", hub_cap_kw=1000.0, charger_max_kw=22.0)
    pd.testing.assert_frame_equal(unc, capped)


def test_custom_callable_controller_is_used():
    def half(limits, cap):
        return limits * 0.5

    s = _sess([("a", 0, 60, 44.0)])  # limit is 22 kW, controller halves it
    sch = simulate_hub(s, "h", controller=half)
    validate("schedule", sch)
    assert sch.power_kw.tolist() == pytest.approx([11.0, 11.0, 11.0, 11.0])


def test_unknown_controller_name_raises():
    with pytest.raises(KeyError):
        simulate_hub(_sess([("a", 0, 60, 5.0)]), "h", "not_a_controller")


# --- timing and partial steps ----------------------------------------------------------

def test_partial_first_step_reports_step_average_power_and_still_delivers_demand():
    s = _sess([("a", 7, 60, 11.0)])  # plugs in at 08:07, 8 minutes in the 08:00 step
    sch = simulate_hub(s, "h")
    validate("schedule", sch)
    assert sch.power_kw.iloc[0] == pytest.approx(22.0 * 8 / 15)
    assert _energy_by_charger(sch)["a"] == pytest.approx(11.0)


def test_output_timestamps_are_utc_for_non_utc_inputs():
    s = _sess([("a", 0, 60, 11.0)])
    local = s.copy()
    local["connect_ts"] = local.connect_ts.dt.tz_convert("Europe/Bucharest")
    local["disconnect_ts"] = local.disconnect_ts.dt.tz_convert("Europe/Bucharest")
    sch_utc = simulate_hub(s, "h")
    sch_local = simulate_hub(local, "h")
    assert str(sch_local.ts.dt.tz) == "UTC"
    pd.testing.assert_frame_equal(sch_utc, sch_local)


def test_schedule_rows_are_unique_per_charger_and_step_and_sorted():
    s = _sess([("a", 0, 60, 30.0), ("a", 30, 60, 30.0), ("b", 15, 90, 40.0)])
    sch = simulate_hub(s, "h")
    assert not sch.duplicated(["charger_id", "ts"]).any()
    assert sch.ts.is_monotonic_increasing
    assert (sch.ts.diff().dropna() >= pd.Timedelta(0)).all()


def test_overlapping_sessions_on_one_station_sum_into_one_row_per_step():
    # Two 11 kWh sessions share station a. Each is capped by the 22 kW charger, so both finish in two steps.
    s = _sess([("a", 0, 60, 11.0), ("a", 0, 60, 11.0)])
    sch = simulate_hub(s, "h", "uncontrolled", charger_max_kw=22.0)
    assert len(sch) == 2  # one row per step for station a, not one per session
    assert sch.power_kw.tolist() == pytest.approx([44.0, 44.0])
    assert _energy_by_charger(sch)["a"] == pytest.approx(22.0)


# --- inputs ---------------------------------------------------------------------------

def test_sessions_of_other_hubs_are_ignored():
    s = pd.concat([_sess([("a", 0, 60, 11.0)], site="h"), _sess([("z", 0, 60, 50.0)], site="other")],
                  ignore_index=True)
    sch = simulate_hub(s, "h")
    assert set(sch.charger_id) == {"a"}
    assert (sch.hub_id == "h").all()


def test_zero_energy_session_produces_no_rows():
    sch = simulate_hub(_sess([("a", 0, 60, 0.0)]), "h")
    validate("schedule", sch)
    assert sch.empty


def test_station_limit_map_falls_back_to_default_for_unknown_station():
    s = _sess([("a", 0, 60, 44.0), ("x", 0, 60, 44.0)])
    sch = simulate_hub(s, "h", "uncontrolled", charger_max_kw={"a": 7.0})
    per_charger = sch.groupby("charger_id").power_kw.first()
    assert per_charger["a"] == pytest.approx(7.0)
    assert per_charger["x"] == pytest.approx(DEFAULT_CHARGER_KW)


def test_inputs_are_not_mutated():
    s = _sess([("a", 0, 60, 11.0), ("b", 15, 60, 11.0)])
    before = s.copy()
    simulate_hub(s, "h", "equal_share", hub_cap_kw=10.0)
    pd.testing.assert_frame_equal(s, before)


def test_hub_load_of_empty_schedule_is_empty():
    sch = simulate_hub(_sess([("a", 0, 60, 0.0)]), "h")
    assert hub_load(sch).empty


# --- zero-duration sessions (GRI-44) ----------------------------------------------------

def test_zero_duration_session_energy_is_not_silently_dropped():
    # Unserved demand is flagged: one zero-power row at the connect step, binding_constraint departure.
    sch = simulate_hub(_sess([("a", 0, 0, 5.0)]), "h")
    validate("schedule", sch)
    assert len(sch) == 1
    assert sch.charger_id.iloc[0] == "a"
    assert sch.ts.iloc[0] == BASE
    assert sch.power_kw.iloc[0] == 0.0
    assert sch.binding_constraint.iloc[0] == "departure"


def test_zero_duration_session_is_flagged_at_its_own_step_when_connect_is_unaligned():
    sch = simulate_hub(_sess([("a", 7, 0, 5.0)]), "h")
    assert sch.ts.iloc[0] == BASE  # 08:07 falls in the 08:00 step
    assert sch.binding_constraint.iloc[0] == "departure"


def test_zero_duration_session_does_not_change_energy_of_other_sessions():
    s = _sess([("a", 0, 60, 11.0), ("b", 30, 0, 5.0)])
    sch = simulate_hub(s, "h")
    validate("schedule", sch)
    energy = _energy_by_charger(sch)
    assert energy["a"] == pytest.approx(11.0)
    assert energy["b"] == pytest.approx(0.0)
    assert sch.loc[sch.charger_id == "b", "binding_constraint"].tolist() == ["departure"]


def test_zero_duration_session_without_energy_produces_no_rows():
    sch = simulate_hub(_sess([("a", 0, 0, 0.0)]), "h")
    assert sch.empty
