"""GRI-52: planning limits come from configs/default.yaml and a charger type may carry its own tariff."""
from gridsight.contracts.config import load_config
from gridsight.planning import finance
from gridsight.planning.portfolio import planning_param


def test_planning_limits_are_in_the_config():
    cfg = load_config()
    assert cfg["planning"]["budget_eur"] == planning_param(cfg, "budget_eur")
    assert cfg["planning"]["max_sites"] == planning_param(cfg, "max_sites")
    assert cfg["planning"]["min_site_distance_m"] == planning_param(cfg, "min_site_distance_m")


def test_limits_follow_the_config_not_a_constant():
    cfg = {"planning": {"budget_eur": 55_000, "max_sites": 2, "min_site_distance_m": 900}}
    assert planning_param(cfg, "budget_eur") == 55_000
    assert planning_param(cfg, "max_sites") == 2
    assert planning_param(cfg, "min_site_distance_m") == 900


def test_charger_tariff_overrides_the_global_tariff():
    fin = {"horizon_years": 3, "tariff_eur_per_kwh": 0.50, "ev_growth_multiplier_per_year": 1.0}
    base = {"power_kw": 22, "capex_eur": 1000}
    own = {**base, "tariff_eur_per_kwh": 0.30}
    flows_global = finance.cash_flows(10_000, base, fin)
    flows_own = finance.cash_flows(10_000, own, fin)
    assert flows_global[1] > flows_own[1]
    margin = 0.30 - finance.DEFAULTS["energy_cost_eur_per_kwh"]
    assert abs(flows_own[1] - (10_000 * margin - 1000 * finance.DEFAULTS["opex_fraction_of_capex"])) < 1e-9
