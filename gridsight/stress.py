"""Stress-test runner: bad and missing inputs as runnable scenarios (GRI-33).

    python -m gridsight.stress <name> [--out DIR]     run one scenario, print a JSON result
    python -m gridsight.stress --list                 list scenario names
    make stress SCENARIO=<name>                       same, through the Makefile

Each scenario is `configs/scenarios/<name>.yaml`. It corrupts the synthetic inputs, optionally injects a
model, runs `gridsight.run.run` in an output directory, and compares what the run wrote with the `expect`
block. `docs/stress_scenarios.md` documents the same expected outcomes in prose.

Exit status: 0 for pass, or for a documented known bug that still reproduces (`xfail`); 1 for a failed
expectation, a run that raised, or a known bug that no longer reproduces (`fixed_known_bug`, remove the
`known_bug` key); 2 for usage errors. Nothing here changes the pipeline or the contracts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import yaml

from gridsight.run import run
from gridsight.synthetic.generate import generate

SCENARIO_DIR = Path(__file__).resolve().parents[1] / "configs" / "scenarios"
DEFAULT_CITY, DEFAULT_DATE = "bucharest", "2025-06-12"
FALLBACK_MESSAGE = "forecast uses fallback baseline"
EXPECT_KEYS = {
    "degraded", "input_unusable", "model_failure", "fallback_forecast", "input_quality",
    "flagged_rows_min", "decision_types", "review_entries_min", "review_reasons_contain", "alerts",
}


class UnknownScenario(LookupError):
    pass


# --- scenario loading -----------------------------------------------------------------------

def list_scenarios() -> list[str]:
    return sorted(p.stem for p in SCENARIO_DIR.glob("*.yaml"))


def load_scenario(name: str) -> dict:
    path = SCENARIO_DIR / f"{name}.yaml"
    if not path.is_file():
        raise UnknownScenario(f"unknown scenario {name!r}; available: {', '.join(list_scenarios())}")
    spec = yaml.safe_load(path.read_text())
    if spec.get("name") != name:
        raise ValueError(f"{path.name}: name field must be {name!r}")
    unknown = set(spec.get("expect", {})) - EXPECT_KEYS
    if unknown:
        raise ValueError(f"{path.name}: unknown expect keys {sorted(unknown)}")
    return spec


# --- input corruption -----------------------------------------------------------------------

def _positions(df: pd.DataFrame, sel) -> np.ndarray:
    """`rows: [i, ...]` is positional; `rows: {site: siteN}` selects every row of that site."""
    if isinstance(sel, dict):
        return np.flatnonzero(df["site_id"].to_numpy() == sel["site"])
    return np.asarray(sel, dtype=int)


def apply_mutations(data: dict, mutations: list[dict]) -> dict:
    data = dict(data)
    for m in mutations:
        op = m["op"]
        sh = data["site_hourly"]
        if op == "set_value":
            sh = sh.copy()
            col = m["column"]
            sh[col] = sh[col].astype(float)
            sh.iloc[_positions(sh, m["rows"]), sh.columns.get_loc(col)] = float(m["value"])
        elif op == "drop_column":
            sh = sh.drop(columns=[m["column"]])
        elif op == "keep_rows":
            sh = sh.iloc[: int(m["n"])]
        elif op == "duplicate_rows":
            sh = pd.concat([sh, sh.iloc[_positions(sh, m["rows"])]], ignore_index=True)
        else:
            raise ValueError(f"unknown mutation op {op!r}")
        data["site_hourly"] = sh
    return data


# --- injected models ------------------------------------------------------------------------

def _crashing_model(sh, sites, ts):
    raise RuntimeError("scenario model crashed on purpose")


def _wide_interval_model(sh, sites, ts):
    return pd.DataFrame([dict(entity_id=s, ts=t, p10=1.0, p50=10.0, p90=100.0, model_version="scenario-wide",
                              is_fallback=False) for s in sites for t in ts])


MODELS: dict[str, Callable | None] = {
    "baseline": None,            # run() uses its own hour-of-week fallback
    "crash": _crashing_model,
    "wide_intervals": _wide_interval_model,
}


# --- observation and checks -----------------------------------------------------------------

def observe(out_dir: Path) -> dict:
    alerts = json.loads((out_dir / "alerts.json").read_text())
    queue = json.loads((out_dir / "review_queue.json").read_text())
    dec = json.loads((out_dir / "decision_log.json").read_text())
    messages = [a["message"] for a in alerts]
    flagged = {}
    for a in alerts:
        if a["message"].startswith("input_quality: "):
            flagged[a["message"].split(": ", 1)[1]] = int(a["rows"])
    return {
        "degraded": any(d["type"] == "alert" for d in dec),
        "input_unusable": any(m.startswith("input_unusable:") for m in messages),
        "model_failure": any(m.startswith("model_failure:") for m in messages),
        "fallback_forecast": FALLBACK_MESSAGE in messages,
        "input_quality": dict(sorted(flagged.items())),
        "flagged_rows": sum(flagged.values()),
        "decision_types": sorted({d["type"] for d in dec}),
        "review_entries": len(queue),
        "review_reasons": sorted({r for e in queue for r in e["reasons"]}),
        "alerts": len(alerts),
    }


def check(expect: dict, observed: dict) -> list[str]:
    """Return one human-readable line per expectation that does not hold."""
    bad = []
    for key, want in expect.items():
        if key == "flagged_rows_min":
            if observed["flagged_rows"] < want:
                bad.append(f"flagged_rows: expected at least {want}, got {observed['flagged_rows']}")
        elif key == "review_entries_min":
            if observed["review_entries"] < want:
                bad.append(f"review_entries: expected at least {want}, got {observed['review_entries']}")
        elif key == "review_reasons_contain":
            for sub in want:
                if not any(sub in r for r in observed["review_reasons"]):
                    bad.append(f"review_reasons: no reason contains {sub!r}")
        elif observed.get(key) != want:
            bad.append(f"{key}: expected {want!r}, got {observed.get(key)!r}")
    return bad


def run_scenario(name: str, out_dir: str | Path | None = None) -> dict:
    spec = load_scenario(name)
    out = Path(out_dir) if out_dir is not None else Path("outputs") / "stress" / name
    data = apply_mutations(generate(seed=int(spec.get("seed", 42))), spec.get("mutations", []))
    model = MODELS[spec.get("model", "baseline")]
    result = dict(scenario=name, out_dir=str(out), known_bug=spec.get("known_bug"))
    try:
        run_info = run(spec.get("city", DEFAULT_CITY), spec.get("date", DEFAULT_DATE), out,
                       seed=int(spec.get("seed", 42)), data=data, model=model)
    except Exception as exc:  # noqa: BLE001 - a crash is a finding, reported as a failed expectation
        result.update(status="fail", observed=None, mismatches=[f"run raised {type(exc).__name__}: {exc}"])
        return result
    observed = observe(out)
    mismatches = check(spec.get("expect", {}), observed)
    if not mismatches:
        status = "fixed_known_bug" if spec.get("known_bug") else "pass"
    else:
        status = "xfail" if spec.get("known_bug") else "fail"
    result.update(status=status, observed=observed, mismatches=mismatches, files=run_info["files"])
    return result


_EXIT = {"pass": 0, "xfail": 0, "fail": 1, "fixed_known_bug": 1}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m gridsight.stress",
                                 description="Run one stress-test scenario from configs/scenarios/.")
    ap.add_argument("scenario", nargs="?", help="scenario name, see --list")
    ap.add_argument("--list", action="store_true", help="list scenario names and exit")
    ap.add_argument("--out", default=None, help="output directory (default outputs/stress/<name>)")
    a = ap.parse_args(argv)
    if a.list:
        print("\n".join(list_scenarios()))
        return 0
    if not a.scenario:
        ap.error("a scenario name is required (see --list)")
    try:
        result = run_scenario(a.scenario, a.out)
    except UnknownScenario as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, default=str))
    return _EXIT[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
