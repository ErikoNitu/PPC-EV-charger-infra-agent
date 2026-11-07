import numpy as np
import pandas as pd
import pytest

from gridsight.extra.world_model import HubSpec, HubState, PhysicsOracle, WorldModel, simulation_data
from gridsight.models.evaluation import evaluate_world_model

torch = pytest.importorskip("torch", reason="install the [world] extra to test neural training")

from gridsight.extra.neural_world_model import NeuralWorldModel, neural_inputs, resolve_device, train_neural  # noqa: E402


@pytest.fixture(scope="module")
def neural(tmp_path_factory):
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    spec = HubSpec()
    train = simulation_data(spec, 6, seed=19, rich=True)
    val = simulation_data(spec, 2, seed=19, first_day=6, rich=True)
    model = NeuralWorldModel.fit(train, val, spec, seed=19, device="cpu", epochs=100, batch_size=256, width=64)
    out = tmp_path_factory.mktemp("neural-world")
    model.save(out)
    yield model, train, val, out
    torch.set_num_threads(threads)


def test_neural_validation_improves_physics_baseline(neural):
    model, _, val, _ = neural
    args = (val.base_load_kw, val.charge_kw, val.power_factor, val.supply_voltage_pu)
    pred = model.predict(*args)
    _, baseline = neural_inputs(model.spec, *args)
    for i, target in enumerate(("loading_pct", "voltage_pu")):
        error = np.abs(pred[target] - val[target]).mean()
        assert error < np.abs(baseline[:, i] - val[target]).mean()
        assert np.isfinite(pred[target + "_std"]).all()
        assert (pred[target + "_std"] >= 0).all()
    assert pred.loading_pct_std.max() > 0  # independently trained members, not duplicated weights


def test_neural_checkpoint_dispatch_and_cpu_portability(neural):
    model, _, val, out = neural
    loaded = WorldModel.load(out, device="cpu")
    assert isinstance(loaded, NeuralWorldModel)
    args = (val.base_load_kw, val.charge_kw, val.power_factor, val.supply_voltage_pu)
    pd.testing.assert_frame_equal(loaded.predict(*args), model.predict(*args))


def test_neural_step_and_batch_rollout_match(neural, monkeypatch):
    model = neural[0]
    monkeypatch.setattr(PhysicsOracle, "predict", lambda *a, **kw: pytest.fail("inference called physics"))
    base, actions = np.array([20, 30, 40, 50]), np.array([20, 60, 10, 50])
    pf, vm = np.array([.9, .95, 1, .85]), np.array([.98, 1, 1.02, 1.03])
    batched = model.rollout(22, base, actions, pf, vm)
    remaining = 22
    for i in range(len(base)):
        step = model.step(HubState(remaining, base[i], pf[i], vm[i]), actions[i])
        assert step.loading_pct == pytest.approx(batched.loading_pct.iloc[i], abs=1e-4)
        assert step.next_state.remaining_kwh == pytest.approx(batched.remaining_kwh.iloc[i])
        assert step.next_state.power_factor == pf[i]
        assert step.next_state.supply_voltage_pu == vm[i]
        remaining = step.next_state.remaining_kwh
    assert batched.delivered_kwh.sum() == pytest.approx(22)


def test_context_changes_physics_and_is_not_ignored(neural):
    model = neural[0]
    a = model.predict(30, 20, power_factor=.85, supply_voltage_pu=.97)
    b = model.predict(30, 20, power_factor=1, supply_voltage_pu=1.03)
    assert a.loading_pct.iloc[0] > b.loading_pct.iloc[0]
    assert a.voltage_pu.iloc[0] < b.voltage_pu.iloc[0]
    with pytest.raises(ValueError, match="supported domain"):
        model.predict(30, 20, power_factor=.6)
    with pytest.raises(ValueError, match="supported domain"):
        model.predict(30, 20, supply_voltage_pu=1.2)


def test_cuda_requirement_fails_before_generation(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr("gridsight.extra.neural_world_model.simulation_data", lambda *a, **kw: pytest.fail("generated data"))
    with pytest.raises(ValueError, match="CUDA was requested"):
        train_neural(tmp_path, days=1, device="cuda")
    assert resolve_device("auto").type == "cpu"
    assert not (tmp_path / "model.json").exists()


def test_neural_rejects_overlapping_days(neural):
    model, train, _, _ = neural
    with pytest.raises(ValueError, match="disjoint"):
        NeuralWorldModel.fit(train, train.iloc[:96], model.spec, device="cpu")


def test_parallel_labels_equal_serial():
    a = simulation_data(HubSpec(), 2, seed=3, rich=True)
    b = simulation_data(HubSpec(), 2, seed=3, rich=True, workers=2)
    pd.testing.assert_frame_equal(a, b)


def test_neural_evaluation_keeps_training_checkpoint(neural):
    _, _, _, out = neural
    before = (out / "ensemble.pt").read_bytes()
    result = evaluate_world_model(out, days=1, device="cpu")
    assert (result.n == 96).all()
    predictions = pd.read_csv(out / "test_predictions.csv")
    assert set(predictions.scenario_id) == {8}
    assert {"power_factor", "supply_voltage_pu", "world_model_loading_pct_std"} <= set(predictions)
    assert before == (out / "ensemble.pt").read_bytes()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an actual CUDA GPU")
def test_cuda_training_checkpoint_loads_on_cpu(neural, tmp_path):
    _, train, val, _ = neural
    model = NeuralWorldModel.fit(train, val, HubSpec(), device="cuda", epochs=2, batch_size=256, width=32)
    model.save(tmp_path)
    loaded = WorldModel.load(tmp_path, device="cpu")
    np.testing.assert_allclose(model.predict(20, 30)[["loading_pct", "voltage_pu"]],
                               loaded.predict(20, 30)[["loading_pct", "voltage_pu"]], rtol=1e-5, atol=1e-5)
