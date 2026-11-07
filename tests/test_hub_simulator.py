import pandas as pd
import pytest

from gridsight.contracts.schemas import validate
from gridsight.ops.simulator import STEP_H, hub_load, simulate_hub
from gridsight.synthetic.generate import generate


def _sess(rows):
    base = pd.Timestamp("2025-06-01 08:00", tz="UTC")
    recs = []
    for i, (st, off_min, dur_min, kwh) in enumerate(rows):
        c = base + pd.Timedelta(minutes=off_min)
        recs.append(dict(session_id=f"s{i}", source="synthetic", city="x", site_id="h", station_id=st,
                         connect_ts=c, disconnect_ts=c + pd.Timedelta(minutes=dur_min),
                         done_charging_ts=None, kwh_delivered=kwh, kwh_requested=None,
                         requested_departure_ts=None))
    return pd.DataFrame(recs)


def test_uncontrolled_serves_all_energy_and_conforms():
    s = _sess([("a", 0, 120, 11.0), ("b", 0, 120, 22.0)])
    sch = simulate_hub(s, "h", "uncontrolled", charger_max_kw=22.0)
    validate("schedule", sch)
    delivered = sch.groupby("charger_id").power_kw.sum() * STEP_H
    assert delivered["a"] == pytest.approx(11.0) and delivered["b"] == pytest.approx(22.0)
    assert hub_load(sch).iloc[0] == pytest.approx(44.0)


def test_equal_share_respects_cap_and_shares_equally():
    s = _sess([("a", 0, 240, 20.0), ("b", 0, 240, 20.0)])
    sch = simulate_hub(s, "h", "equal_share", hub_cap_kw=20.0, charger_max_kw=22.0)
    first = sch[sch.ts == sch.ts.min()]
    assert first.power_kw.tolist() == pytest.approx([10.0, 10.0])
    assert (first.binding_constraint == "transformer").all()
    assert hub_load(sch).max() <= 20.0 + 1e-9


def test_equal_share_redistributes_unused_share():
    s = _sess([("a", 0, 240, 1.0), ("b", 0, 240, 40.0)])  # a needs only 4 kW for one step
    sch = simulate_hub(s, "h", "equal_share", hub_cap_kw=30.0, charger_max_kw=22.0)
    first = sch[sch.ts == sch.ts.min()].set_index("charger_id").power_kw
    assert first["a"] == pytest.approx(4.0)
    assert first["b"] == pytest.approx(22.0)


def test_departure_binding_when_window_too_short():
    s = _sess([("a", 0, 30, 20.0)])  # 30 min at 22 kW = 11 kWh < 20
    sch = simulate_hub(s, "h", "uncontrolled", charger_max_kw=22.0)
    assert sch.binding_constraint.iloc[-1] == "departure"


def test_empty_hub_and_synthetic_replay():
    assert simulate_hub(_sess([("a", 0, 60, 5.0)]), "nope").empty
    d = generate()["sessions"]
    for c in ("uncontrolled", "equal_share"):
        sch = simulate_hub(d, "site0", c, hub_cap_kw=60.0)
        validate("schedule", sch)
        assert (sch.power_kw >= 0).all()
    assert hub_load(simulate_hub(d, "site0", "equal_share", hub_cap_kw=60.0)).max() <= 60.0 + 1e-6
