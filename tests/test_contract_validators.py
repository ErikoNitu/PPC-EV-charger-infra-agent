"""Every contract has a valid example and rejects a missing column and a null in a required field."""
import pandas as pd
import pytest

from gridsight.contracts.schemas import CONTRACTS, ContractError, validate
from gridsight.synthetic.generate import generate

TS = pd.to_datetime(["2025-06-12 10:00"], utc=True)


def _outputs() -> dict[str, pd.DataFrame]:
    return {
        "forecast": pd.DataFrame(dict(entity_id=["s0"], ts=TS, p10=[1.0], p50=[2.0], p90=[3.0],
                                      model_version="v1", is_fallback=False)),
        "grid_check_result": pd.DataFrame(dict(
            transformer_id=["T0"], ts=TS, loading_pct=[55.0], min_voltage_pu=[0.97],
            max_voltage_pu=[1.02], headroom_kw=[120.0], overload=False, voltage_violation=False)),
        "site_assessment": pd.DataFrame(dict(
            h3_id=["c0"], charger_type="DC50", score=[0.7], score_breakdown="{}", npv_eur=[1000.0],
            payback_years=[4.0], feasible=True, confidence=[0.8])),
        "schedule": pd.DataFrame(dict(hub_id=["h0"], charger_id=["c0"], ts=TS, power_kw=[11.0],
                                      binding_constraint="none")),
        "decision_record": pd.DataFrame(dict(
            decision_id=["d0"], ts=TS, type="schedule", action="charge", input_refs="[]",
            forecast_refs="[]", binding_constraint="none", confidence=[0.9], status="auto",
            explanation="{}")),
    }


@pytest.fixture(scope="module")
def examples() -> dict[str, pd.DataFrame]:
    return {**generate(), **_outputs()}


def test_every_contract_has_an_example(examples):
    assert set(examples) == set(CONTRACTS)


@pytest.mark.parametrize("name", sorted(CONTRACTS))
def test_valid_example_passes(name, examples):
    validate(name, examples[name])


@pytest.mark.parametrize("name", sorted(CONTRACTS))
def test_missing_column_rejected(name, examples):
    col = next(iter(CONTRACTS[name][0]))
    with pytest.raises(ContractError, match="missing columns"):
        validate(name, examples[name].drop(columns=col))


@pytest.mark.parametrize("name", sorted(CONTRACTS))
def test_null_in_required_column_rejected(name, examples):
    cols, nullable = CONTRACTS[name]
    required = [c for c, k in cols.items() if c not in nullable and k in ("f", "t")]
    df = examples[name].copy()
    df[required[0]] = df[required[0]].astype(object)
    df.loc[df.index[0], required[0]] = None
    with pytest.raises(ContractError):
        validate(name, df)


def test_decision_status_restricted(examples):
    df = examples["decision_record"].assign(status="maybe")
    with pytest.raises(ContractError, match="invalid values"):
        validate("decision_record", df)


def test_non_utc_timestamps_rejected(examples):
    df = examples["schedule"].assign(ts=TS.tz_convert("Europe/Bucharest"))
    with pytest.raises(ContractError):
        validate("schedule", df)


def test_disconnect_before_connect_rejected(examples):
    s = examples["sessions"].copy()
    s.loc[s.index[0], "disconnect_ts"] = s.loc[s.index[0], "connect_ts"] - pd.Timedelta(hours=1)
    with pytest.raises(ContractError, match="disconnect before connect"):
        validate("sessions", s)
