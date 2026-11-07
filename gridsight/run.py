"""Pipeline entry point: python -m gridsight.run --city bucharest --date 2025-06-12

Phase 0: stubbed stages on synthetic data. Real stages replace the stubs per the Linear tickets.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from gridsight.agent.decision_log import DecisionLog
from gridsight.agent.outputs import write_alerts, write_report, write_schedule
from gridsight.contracts.schemas import validate
from gridsight.synthetic.generate import generate


def run(city: str, date: str, out_dir: str | Path = "outputs", seed: int = 42) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = generate(seed=seed)                                    # perceive (stub: synthetic)
    sh = data["site_hourly"]
    hour = pd.Timestamp(date, tz="UTC")
    # estimate (stub): hour-of-week mean as p50, fixed band
    sh = sh.assign(how=sh.ts.dt.day_of_week * 24 + sh.ts.dt.hour)
    mean = sh.groupby(["site_id", "how"]).energy_kwh.mean().rename("p50").reset_index()
    ts = pd.date_range(hour, periods=24, freq="h")
    fc = pd.DataFrame({"site_id": s, "ts": t} for s in sh.site_id.unique() for t in ts)
    fc["how"] = fc.ts.dt.day_of_week * 24 + fc.ts.dt.hour
    fc = fc.merge(mean, on=["site_id", "how"])
    fc = pd.DataFrame(dict(entity_id=fc.site_id, ts=fc.ts, p10=fc.p50 * 0.6, p50=fc.p50, p90=fc.p50 * 1.5,
                           model_version="stub-0", is_fallback=True))
    validate("forecast", fc)
    sched = pd.DataFrame(dict(hub_id="hub0", charger_id="c0", ts=ts, power_kw=fc.groupby("ts").p50.sum().values / 4,
                              binding_constraint="stub"))   # decide (stub)
    validate("schedule", sched)
    log = DecisionLog()                                           # explain + log
    alerts = []
    if bool(fc.is_fallback.any()):
        alerts.append(dict(ts=hour.isoformat(), type="alert", message="forecast uses fallback baseline"))
        log.record(hour, "alert", "flag fallback forecast", input_refs=["synthetic"],
                   forecast_refs=["stub-0"], confidence=1.0, status="auto",
                   explanation={"reason": "is_fallback=True on forecast rows"})
    log.record(hour, "schedule", "stub schedule", input_refs=["synthetic"], forecast_refs=["stub-0"],
               explanation={"reason": "stub pipeline"})
    dec = log.write(out / "decision_log.json")
    write_schedule(sched, out / "schedule.csv")
    write_alerts(alerts, out / "alerts.json")
    write_report(city, date, dec, alerts, out / "report.md")
    return {"files": sorted(p.name for p in out.iterdir())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="bucharest")
    ap.add_argument("--date", default="2025-06-12")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    print(json.dumps(run(a.city, a.date, a.out)))


if __name__ == "__main__":
    main()
