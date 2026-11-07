"""Stress-test scenarios (GRI-33): each configs/scenarios/*.yaml must produce its documented outcome.

Runs use the synthetic generator and write only under tmp_path. No network, no test split.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gridsight import stress
from gridsight.stress import UnknownScenario, apply_mutations, check, list_scenarios, load_scenario, main, run_scenario
from gridsight.synthetic.generate import generate

DOCS = Path(stress.__file__).resolve().parents[1] / "docs" / "stress_scenarios.md"
SCENARIOS = list_scenarios()
KNOWN_BUG = {n: load_scenario(n)["known_bug"] for n in SCENARIOS if load_scenario(n).get("known_bug")}
PASSING = [n for n in SCENARIOS if n not in KNOWN_BUG]


def _docs_section(name: str) -> str:
    text = DOCS.read_text()
    parts = text.split("\n### `")
    for part in parts[1:]:
        head, _, body = part.partition("\n")
        if head.startswith(f"{name}`"):
            return body
    raise AssertionError(f"docs/stress_scenarios.md has no section for {name}")


# --- every scenario produces its documented outcome -----------------------------------------

@pytest.mark.parametrize("name", PASSING)
def test_scenario_outcome_matches_expectations(tmp_path, name):
    result = run_scenario(name, tmp_path / name)
    assert result["status"] == "pass", result["mismatches"]
    assert result["mismatches"] == []
    # A3 adds the investment report and the dashboard parquet to every run with cells and grid zones.
    assert result["files"] == ["alerts.json", "decision_log.json", "forecast.csv", "investment_report.md", "report.md",
                               "review_queue.json", "run_meta.json", "schedule.csv", "site_assessment.parquet"]


def test_expected_scenario_set_is_complete():
    assert set(SCENARIOS) == {
        "nominal", "nan_energy", "negative_kwh", "duplicate_timestamps", "missing_column", "empty_input",
        "site_without_history", "crashing_model", "wide_intervals", "infinite_energy",
    }


@pytest.mark.parametrize("name", SCENARIOS)
def test_every_scenario_is_documented(name):
    section = _docs_section(name)
    spec = load_scenario(name)
    assert spec["title"] in section
    for flag in spec.get("expect", {}).get("input_quality", {}):
        assert f"`{flag}`" in section, f"{name}: docs must name the flag {flag}"


def test_documented_fallback_and_review_outcomes_are_stated():
    # The docs state fallback and review outcomes in words; keep them aligned with the configs.
    assert "fallback" in _docs_section("crashing_model").lower()
    assert "degraded" in _docs_section("missing_column").lower()
    assert "human review" in _docs_section("wide_intervals").lower()


# --- infinite energy (GRI-47, fixed) ---------------------------------------------------------

def test_infinite_energy_is_flagged(tmp_path):
    result = run_scenario("infinite_energy", tmp_path / "inf")
    assert result["status"] == "pass"
    assert result["observed"]["flagged_rows"] >= 3


# --- known-bug reporting, exercised on a temporary scenario ---------------------------------

@pytest.fixture
def known_bug_scenario(tmp_path, monkeypatch):
    """A copy of infinite_energy marked `known_bug`, in a temporary scenario directory."""
    scenario_dir = tmp_path / "scenarios"
    scenario_dir.mkdir()
    spec = (stress.SCENARIO_DIR / "infinite_energy.yaml").read_text()
    (scenario_dir / "infinite_energy.yaml").write_text(spec + "known_bug: GRI-TEST\n")
    monkeypatch.setattr(stress, "SCENARIO_DIR", scenario_dir)


def _reproduce_bug(monkeypatch):
    real = stress.observe

    def buggy(out_dir):
        obs = real(out_dir)
        obs["flagged_rows"] = 0
        return obs
    monkeypatch.setattr(stress, "observe", buggy)


def test_known_bug_scenario_reports_xfail_not_fail(tmp_path, monkeypatch, known_bug_scenario):
    _reproduce_bug(monkeypatch)
    result = run_scenario("infinite_energy", tmp_path / "inf")
    assert result["known_bug"] == "GRI-TEST"
    assert result["status"] == "xfail"
    assert result["mismatches"]


# --- the check itself must be able to fail ---------------------------------------------------

def test_check_reports_a_wrong_expectation(tmp_path):
    observed = run_scenario("nan_energy", tmp_path / "nan")["observed"]
    assert check({"input_quality": {"missing_energy": 3}}, observed) == []
    bad = check({"input_quality": {"missing_energy": 2}, "degraded": True}, observed)
    assert len(bad) == 2
    assert any("input_quality" in b for b in bad) and any("degraded" in b for b in bad)


def test_run_exception_is_reported_as_a_failed_scenario(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("pipeline blew up")
    monkeypatch.setattr(stress, "run", boom)
    result = run_scenario("nominal", tmp_path / "x")
    assert result["status"] == "fail"
    assert result["mismatches"] == ["run raised RuntimeError: pipeline blew up"]


def test_unknown_expect_key_is_rejected(tmp_path, monkeypatch):
    (tmp_path / "typo.yaml").write_text("name: typo\nexpect:\n  degradd: true\n")
    monkeypatch.setattr(stress, "SCENARIO_DIR", tmp_path)
    with pytest.raises(ValueError, match="unknown expect keys"):
        load_scenario("typo")


def test_name_field_must_match_file_name(tmp_path, monkeypatch):
    (tmp_path / "alpha.yaml").write_text("name: beta\nexpect: {}\n")
    monkeypatch.setattr(stress, "SCENARIO_DIR", tmp_path)
    with pytest.raises(ValueError, match="name field"):
        load_scenario("alpha")


# --- mutation ops ----------------------------------------------------------------------------

def _base():
    return generate(seed=42)


def test_set_value_by_site_touches_only_that_site():
    d = apply_mutations(_base(), [{"op": "set_value", "column": "energy_kwh", "value": np.nan,
                                   "rows": {"site": "site0"}}])
    sh = d["site_hourly"]
    assert sh.loc[sh.site_id == "site0", "energy_kwh"].isna().all()
    assert sh.loc[sh.site_id != "site0", "energy_kwh"].notna().all()


def test_duplicate_rows_appends_copies():
    d = apply_mutations(_base(), [{"op": "duplicate_rows", "rows": [10, 11]}])
    assert len(d["site_hourly"]) == len(_base()["site_hourly"]) + 2


def test_keep_rows_zero_gives_an_empty_frame_with_columns():
    d = apply_mutations(_base(), [{"op": "keep_rows", "n": 0}])
    assert d["site_hourly"].empty
    assert "energy_kwh" in d["site_hourly"].columns


def test_drop_column_removes_only_that_column():
    d = apply_mutations(_base(), [{"op": "drop_column", "column": "energy_kwh"}])
    assert "energy_kwh" not in d["site_hourly"].columns
    assert "site_id" in d["site_hourly"].columns


def test_mutations_do_not_change_the_input_mapping():
    base = _base()
    before = base["site_hourly"].copy()
    apply_mutations(base, [{"op": "drop_column", "column": "energy_kwh"}])
    pd.testing.assert_frame_equal(base["site_hourly"], before)


def test_unknown_mutation_op_is_rejected():
    with pytest.raises(ValueError, match="unknown mutation op"):
        apply_mutations(_base(), [{"op": "shuffle"}])


def test_infinite_energy_mutation_sets_positive_infinity():
    d = apply_mutations(_base(), [{"op": "set_value", "column": "energy_kwh", "value": np.inf, "rows": [62]}])
    assert np.isposinf(d["site_hourly"].energy_kwh.iloc[62])


# --- command line ----------------------------------------------------------------------------

def test_cli_runs_one_scenario_and_exits_zero(tmp_path, capsys):
    assert main(["nan_energy", "--out", str(tmp_path / "nan")]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["scenario"] == "nan_energy" and printed["status"] == "pass"


def test_cli_known_bug_exits_zero(tmp_path, capsys, monkeypatch, known_bug_scenario):
    _reproduce_bug(monkeypatch)
    assert main(["infinite_energy", "--out", str(tmp_path / "inf")]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "xfail"


def test_cli_unknown_scenario_exits_two(capsys):
    assert main(["no_such_scenario"]) == 2
    assert "unknown scenario" in capsys.readouterr().err


def test_cli_without_name_is_a_usage_error():
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2


def test_cli_list_prints_every_scenario(capsys):
    assert main(["--list"]) == 0
    assert capsys.readouterr().out.split() == SCENARIOS


def test_unknown_scenario_raises_for_run_scenario():
    with pytest.raises(UnknownScenario):
        run_scenario("no_such_scenario")


def test_fixed_known_bug_is_flagged_for_removal(tmp_path, known_bug_scenario):
    # The bug is fixed in the pipeline, so a scenario still marked known_bug must say so and fail the run.
    result = run_scenario("infinite_energy", tmp_path / "fixed")
    assert result["status"] == "fixed_known_bug"
    assert main(["infinite_energy", "--out", str(tmp_path / "fixed2")]) == 1
