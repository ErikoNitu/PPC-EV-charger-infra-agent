import json

import numpy as np
import pandas as pd
import pytest

from gridsight.extra.world_model import HubSpec, HubState, PhysicsOracle, WorldModel, simulation_data
from gridsight.models.evaluation import evaluate_world_model


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    spec = HubSpec()
    train = simulation_data(spec, days=6, seed=7)
    val = simulation_data(spec, days=2, seed=7, first_day=6)
    model = WorldModel.fit(train, val, spec, seed=7)
    out = tmp_path_factory.mktemp("world-model")
    model.save(out)
    return model, train, val, out


def test_separate_days_and_reproducible_simulation(fitted):
    model, train, val, _ = fitted
    assert set(train.scenario_id).isdisjoint(val.scenario_id)
    repeated = simulation_data(model.spec, days=1, seed=7, first_day=6)
    pd.testing.assert_frame_equal(repeated, val.iloc[:96].reset_index(drop=True))
    assert (train.loading_pct > 100).any()
    assert (train.charge_kw == 0).any()


def test_rejects_validation_leakage(fitted):
    model, train, _, _ = fitted
    with pytest.raises(ValueError, match="disjoint"):
        WorldModel.fit(train, train.iloc[:96], model.spec)


def test_saved_model_matches_physics_on_validation(fitted):
    model, _, val, out = fitted
    loaded = WorldModel.load(out)
    pred = loaded.predict(val.base_load_kw, val.charge_kw)
    pd.testing.assert_frame_equal(pred, model.predict(val.base_load_kw, val.charge_kw))
    assert np.abs(pred.loading_pct - val.loading_pct).mean() < 2.0  # percentage points, small fixture
    assert np.abs(pred.voltage_pu - val.voltage_pu).mean() < 0.002
    assert loaded.predict(60, 60).loading_pct.iloc[0] > 100
    assert loaded.predict(20, 0).loading_pct.iloc[0] < 100


def test_model_monotonic_with_charging_power(fitted):
    model = fitted[0]
    pred = model.predict(30, np.linspace(0, 80, 101))
    assert (np.diff(pred.loading_pct) >= -1e-9).all()
    assert (np.diff(pred.voltage_pu) <= 1e-9).all()


def test_step_conserves_energy_and_runs_without_simulator(fitted, monkeypatch):
    model = fitted[0]

    def forbidden(*args, **kwargs):
        raise AssertionError("learned inference must not invoke physics")

    monkeypatch.setattr(PhysicsOracle, "predict", forbidden)
    one = model.step(HubState(1, 30), 100)
    assert one.applied_power_kw == 4
    assert one.delivered_kwh == 1
    assert one.next_state.remaining_kwh == 0
    two = model.step(one.next_state, 80)
    assert two.applied_power_kw == two.delivered_kwh == 0
    capped = model.step(HubState(100, 30), 200)
    assert capped.applied_power_kw == model.spec.max_charge_kw
    assert capped.next_state.remaining_kwh + capped.delivered_kwh == 100


def test_rollout_uses_updated_state_and_exogenous_load(fitted):
    frame = fitted[0].rollout(12, [20, 30, 40], [40, 40, 40])
    assert frame.delivered_kwh.tolist() == [10, 2, 0]
    assert frame.remaining_kwh.tolist() == [2, 0, 0]
    assert frame.base_load_kw.tolist() == [20, 30, 40]
    assert frame.delivered_kwh.sum() == 12


@pytest.mark.parametrize("base,power", [(-1, 0), (81, 0), (0, -1), (0, 81), (np.nan, 1), (0, np.inf)])
def test_rejects_invalid_or_out_of_domain_loads(fitted, base, power):
    with pytest.raises(ValueError):
        fitted[0].predict(base, power)


def test_invalid_state_and_rollout(fitted):
    model = fitted[0]
    with pytest.raises(ValueError):
        model.step(HubState(-1, 20), 5)
    with pytest.raises(ValueError):
        model.step(HubState(10, 20), np.nan)
    with pytest.raises(ValueError):
        model.rollout(10, [20], [5, 5])
    with pytest.raises(ValueError):
        model.rollout(10, [], [])
    with pytest.raises(ValueError):
        HubSpec(rated_kva=0)


def test_evaluation_uses_unseen_scenarios_and_preserves_model(fitted):
    model, _, _, out = fitted
    before = {p.name: p.read_bytes() for p in out.glob("*.txt")}
    metadata = (out / "model.json").read_bytes()
    result = evaluate_world_model(out, days=1)
    assert set(result.index) == {"world_model", "lossless_baseline"}
    assert (result.n == 96).all()
    predictions = pd.read_csv(out / "test_predictions.csv")
    seen = model.metadata["train_scenarios"] + model.metadata["val_scenarios"]
    assert set(predictions.scenario_id).isdisjoint(seen)
    assert before == {p.name: p.read_bytes() for p in out.glob("*.txt")}
    assert metadata == (out / "model.json").read_bytes()


def test_missing_and_incompatible_artifacts(fitted, tmp_path):
    with pytest.raises(ValueError, match="world-train"):
        WorldModel.load(tmp_path)
    fitted[0].save(tmp_path)
    meta = json.loads((tmp_path / "model.json").read_text())
    meta["version"] = -1
    (tmp_path / "model.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="incompatible"):
        WorldModel.load(tmp_path)
