import pandas as pd
import pytest

from gridsight.contracts.schemas import ContractError, validate
from gridsight.synthetic.generate import generate


def test_synthetic_valid_and_deterministic():
    a, b = generate(), generate()
    pd.testing.assert_frame_equal(a["site_hourly"], b["site_hourly"])


def test_bad_sessions_rejected():
    s = generate()["sessions"].copy()
    s.loc[0, "kwh_delivered"] = -1.0
    with pytest.raises(ContractError):
        validate("sessions", s)


def test_quantile_order_enforced():
    f = pd.DataFrame(dict(entity_id=["a"], ts=pd.to_datetime(["2025-01-01"], utc=True), p10=[3.0], p50=[2.0],
                          p90=[4.0], model_version="x", is_fallback=False))
    with pytest.raises(ContractError):
        validate("forecast", f)
