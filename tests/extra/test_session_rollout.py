"""Session scenarios preserve availability and instantaneous charging limits."""
import numpy as np
import pandas as pd
import pytest

from gridsight.extra.session_rollout import compare_session_caps
from gridsight.extra.world_model import HubSpec


class GridModel:
    def __init__(self):
        self.spec = HubSpec()
        self.metadata = {"grid_limits": {"max_loading_pct": 100.0, "voltage_pu": [0.95, 1.05]}}
        self.calls = []

    def predict(self, base, power, power_factor, supply_voltage_pu):
        self.calls.append((np.array(base), np.array(power), np.array(power_factor), np.array(supply_voltage_pu)))
        total = np.asarray(base) + np.asarray(power)
        return pd.DataFrame({"loading_pct": total * 2.0, "voltage_pu": 1.0 - total / 1000,
                             "loading_pct_std": 0.5, "voltage_pu_std": 0.001})


def _background(steps=2, base=10.0):
    return pd.Series(base, index=pd.date_range("2025-06-12", periods=steps, freq="15min", tz="UTC"))


def _sessions(rows):
    return pd.DataFrame([
        {"session_id": name, "connect_ts": pd.Timestamp(connect, tz="UTC"),
         "disconnect_ts": pd.Timestamp(disconnect, tz="UTC"), "energy_proxy_kwh": energy,
         "energy_label": "historical_delivered_energy_proxy", "is_proxy": True}
        for name, connect, disconnect, energy in rows
    ], columns=["session_id", "connect_ts", "disconnect_ts", "energy_proxy_kwh", "energy_label", "is_proxy"])


def test_partial_overlaps_respect_cap_and_departure_priority():
    sessions = _sessions([
        ("early", "2025-06-12 00:00", "2025-06-12 00:10", 1.0),
        ("late", "2025-06-12 00:05", "2025-06-12 00:15", 1.0),
    ])
    before = sessions.copy(deep=True)
    rollout, summary, detail = compare_session_caps(GridModel(), sessions, _background(1), (6.0, 12.0), 6.0)
    first = detail[detail.scenario == "A"].set_index("session_id")
    assert first.delivered_kwh.to_dict() == pytest.approx({"early": 1.0, "late": 0.5})
    assert first.unmet_departure_kwh.to_dict() == pytest.approx({"early": 0.0, "late": 0.5})
    assert summary.set_index("scenario").served_share.to_dict() == {"A": 0.5, "B": 1.0}
    assert rollout.set_index("scenario").applied_power_kw.to_dict() == pytest.approx({"A": 6.0, "B": 8.0})
    assert rollout.set_index("scenario").peak_applied_power_kw.to_dict() == {"A": 6.0, "B": 12.0}
    assert (detail.first_charge_ts >= detail.connect_ts).all()
    assert (detail.last_charge_ts <= detail.disconnect_ts).all()
    pd.testing.assert_frame_equal(sessions, before)


def test_disjoint_partial_windows_get_full_cap_in_their_own_intervals():
    sessions = _sessions([
        ("a", "2025-06-12 00:00", "2025-06-12 00:05", 1.0),
        ("b", "2025-06-12 00:10", "2025-06-12 00:15", 1.0),
    ])
    rollout, summary, detail = compare_session_caps(GridModel(), sessions, _background(1), (6, 6), 6)
    np.testing.assert_allclose(detail.delivered_kwh, 0.5)
    np.testing.assert_allclose(summary.delivered_kwh, 1.0)
    np.testing.assert_allclose(rollout.applied_power_kw, 4.0)
    assert (rollout.peak_applied_power_kw == 6).all()


def test_completion_frees_capacity_within_step_and_grid_queries_use_peak():
    sessions = _sessions([("a", "2025-06-12 00:00", "2025-06-12 00:15", 1.0)])
    model = GridModel()
    rollout, summary, detail = compare_session_caps(model, sessions, _background(1), (60, 60), 60)
    assert (rollout.delivered_kwh == 1).all()
    assert (rollout.applied_power_kw == 4).all()
    assert (rollout.grid_query_power_kw == 60).all()
    assert (rollout.loading_pct == 140).all()  # 60 kW peak, rather than the 4 kW average
    assert (rollout.overload).all()
    assert (summary.overload_hours == 0.25).all()  # conservative flagged quarter-hour
    assert (detail.last_charge_ts == pd.Timestamp("2025-06-12 00:01", tz="UTC")).all()
    assert len(model.calls) == 2
    assert all(call[1].tolist() == [60.0] for call in model.calls)


def test_energy_exhaustion_reallocates_to_next_session_without_waiting():
    sessions = _sessions([
        ("a", "2025-06-12 00:00", "2025-06-12 00:15", 0.25),
        ("b", "2025-06-12 00:00", "2025-06-12 00:30", 2.0),
    ])
    rollout, summary, detail = compare_session_caps(GridModel(), sessions, _background(), (6, 6), 6)
    first = rollout[rollout.scenario == "A"]
    assert first.delivered_kwh.tolist() == pytest.approx([1.5, 0.75])
    assert first.remaining_kwh.tolist() == pytest.approx([0.75, 0.0])
    np.testing.assert_allclose(summary.delivered_kwh, 2.25)
    assert (detail.remaining_kwh == 0).all()


def test_future_arrivals_carry_in_expired_and_pending_have_separate_accounting():
    sessions = _sessions([
        ("expired", "2025-06-11 23:00", "2025-06-11 23:45", 3.0),
        ("carry", "2025-06-11 23:50", "2025-06-12 00:05", 2.0),
        ("late", "2025-06-12 00:10", "2025-06-12 00:20", 1.0),
        ("pending", "2025-06-12 00:20", "2025-06-12 01:00", 3.0),
        ("future", "2025-06-12 00:30", "2025-06-12 01:00", 8.0),
    ])
    sessions["initial_delivered_kwh"] = [0, 1, 0, 0, 0]
    rollout, summary, detail = compare_session_caps(GridModel(), sessions, _background(), (6, 6), 6)
    result = detail[detail.scenario == "A"].set_index("session_id")
    assert result.status.to_dict() == {
        "expired": "expired_before_horizon", "carry": "departed_unserved", "late": "departed_met",
        "pending": "connected_pending", "future": "not_arrived",
    }
    assert result.delivered_kwh.to_dict() == pytest.approx({"expired": 0, "carry": 0.5, "late": 1,
                                                        "pending": 1, "future": 0})
    row = summary.iloc[0]
    assert row.arrived_proxy_kwh == 5
    assert row.delivered_kwh == 2.5
    assert row.unmet_departure_kwh == 0.5
    assert row.pending_kwh == 2
    assert row.remaining_kwh == row.unmet_departure_kwh + row.pending_kwh
    assert row.served_share == 0.5
    first = rollout[rollout.scenario == "A"]
    np.testing.assert_allclose(first.cumulative_arrived_proxy_kwh,
                               first.delivered_kwh.cumsum() + first.remaining_kwh)
    np.testing.assert_allclose(first.remaining_kwh, first.active_remaining_kwh + first.cumulative_unserved_kwh)


def test_zero_duration_and_zero_cap_never_deliver():
    sessions = _sessions([
        ("zero", "2025-06-12 00:00", "2025-06-12 00:00", 2),
        ("open", "2025-06-12 00:00", "2025-06-12 01:00", 3),
    ])
    rollout, summary, detail = compare_session_caps(GridModel(), sessions, _background(1), (0, 0))
    assert not rollout.delivered_kwh.any()
    assert not rollout.peak_applied_power_kw.any()
    assert (summary.unmet_departure_kwh == 2).all()
    assert (summary.pending_kwh == 3).all()
    assert detail.first_charge_ts.isna().all()


def test_empty_sessions_still_query_background_and_preserve_output_schema():
    rollout, summary, detail = compare_session_caps(GridModel(), _sessions([]), _background())
    assert len(rollout) == 4 and len(summary) == 2 and detail.empty
    assert not rollout.applied_power_kw.any()
    assert not summary.delivered_kwh.any()
    assert summary.served_share.isna().all()
    assert {"session_id", "scenario", "status", "remaining_kwh"} <= set(detail)


def test_row_order_does_not_change_tied_departure_policy():
    sessions = _sessions([
        ("b", "2025-06-12 00:00", "2025-06-12 00:15", 1.0),
        ("a", "2025-06-12 00:00", "2025-06-12 00:15", 1.0),
    ])
    first = compare_session_caps(GridModel(), sessions, _background(1), (4, 4), 4)[2]
    second = compare_session_caps(GridModel(), sessions.iloc[::-1], _background(1), (4, 4), 4)[2]
    pd.testing.assert_frame_equal(first.sort_values(["scenario", "session_id"]).reset_index(drop=True),
                                  second.sort_values(["scenario", "session_id"]).reset_index(drop=True))


def test_per_session_limit_cannot_exceed_global_connector_limit():
    sessions = _sessions([("a", "2025-06-12 00:00", "2025-06-12 00:15", 10)])
    sessions["max_power_kw"] = 80
    rollout, _, _ = compare_session_caps(GridModel(), sessions, _background(1), (60, 60), 4)
    assert (rollout.peak_applied_power_kw == 4).all()


@pytest.mark.parametrize("mutate,match", [
    (lambda s: s.assign(energy_proxy_kwh=-1), "energy"),
    (lambda s: s.assign(energy_proxy_kwh=np.nan), "energy"),
    (lambda s: s.assign(connect_ts=pd.Timestamp("2025-06-12")), "timezone"),
    (lambda s: s.assign(disconnect_ts=s.connect_ts - pd.Timedelta(minutes=1)), "disconnect"),
    (lambda s: pd.concat([s, s]), "unique"),
    (lambda s: s.assign(initial_delivered_kwh=1), "carry-in"),
    (lambda s: s.assign(max_power_kw=np.inf), "charger"),
])
def test_invalid_sessions_are_rejected(mutate, match):
    sessions = _sessions([("a", "2025-06-12 00:00", "2025-06-12 00:15", 2)])
    with pytest.raises(ValueError, match=match):
        compare_session_caps(GridModel(), mutate(sessions), _background())


@pytest.mark.parametrize("background", [
    pd.Series([10.0], index=pd.date_range("2025-06-12", periods=1, freq="15min")),
    pd.Series([10.0, 10.0], index=pd.date_range("2025-06-12", periods=2, freq="30min", tz="UTC")),
    pd.Series([81.0], index=pd.date_range("2025-06-12", periods=1, freq="15min", tz="UTC")),
])
def test_invalid_background_is_rejected(background):
    with pytest.raises(ValueError):
        compare_session_caps(GridModel(), _sessions([]), background)


@pytest.mark.parametrize("caps", [(-1, 10), (10, 81), (np.nan, 20), (20,), (20, np.inf)])
def test_invalid_caps_are_rejected(caps):
    with pytest.raises(ValueError, match="caps"):
        compare_session_caps(GridModel(), _sessions([]), _background(), caps)


def test_nonfinite_grid_predictions_fail_instead_of_showing_safe_flags():
    model = GridModel()
    model.predict = lambda *args: pd.DataFrame({"loading_pct": [np.nan], "voltage_pu": [1.0]})
    with pytest.raises(ValueError, match="finite"):
        compare_session_caps(model, _sessions([]), _background(1))


def test_grid_context_and_saved_thresholds_apply_to_each_scenario():
    model = GridModel()
    model.metadata["grid_limits"] = {"max_loading_pct": 10, "voltage_pu": [0.995, 1.005]}
    rollout, _, _ = compare_session_caps(model, _sessions([]), _background(), power_factor=[0.9, 1],
                                         supply_voltage_pu=[0.98, 1.02])
    assert rollout.overload.all() and rollout.voltage_violation.all()
    for call in model.calls:
        np.testing.assert_array_equal(call[2], [0.9, 1])
        np.testing.assert_array_equal(call[3], [0.98, 1.02])


def test_explicit_energy_column_accepts_observed_delivery_as_a_proxy():
    sessions = _sessions([("a", "2025-06-12 00:00", "2025-06-12 00:15", 1)])
    sessions = sessions.rename(columns={"energy_proxy_kwh": "kwh_delivered"})
    _, summary, _ = compare_session_caps(GridModel(), sessions, _background(1), energy_column="kwh_delivered")
    assert (summary.delivered_kwh == 1).all()


def test_actual_world_model_predict_is_used_with_existing_artifact_contract():
    from gridsight.extra.world_model import WorldModel

    class Regressor:
        def __init__(self, value):
            self.value = value

        def predict(self, features, num_threads):
            return np.full(len(features), self.value)

    model = WorldModel(HubSpec(), {"loading_pct": Regressor(77), "voltage_pu": Regressor(0.99)},
                       {"grid_limits": {"max_loading_pct": 100, "voltage_pu": [0.95, 1.05]}})
    rollout, _, _ = compare_session_caps(model, _sessions([]), _background())
    assert (rollout.loading_pct == 77).all()
    assert (rollout.voltage_pu == 0.99).all()
