"""Pipeline entry point: python -m gridsight.run --city bucharest --date 2025-06-12

Phase 0: stubbed stages on synthetic data. Real stages replace the stubs per the Linear tickets.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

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
    dec = pd.DataFrame([dict(decision_id="d0", ts=hour, type="schedule", action="stub schedule",
                             input_refs="synthetic", forecast_refs="stub-0", binding_constraint="none",
                             confidence=0.0, status="human_review", explanation="stub pipeline")])
    validate("decision_record", dec)
    sched.to_csv(out / "schedule.csv", index=False)
    dec.to_json(out / "decision_log.json", orient="records", date_format="iso")
    (out / "alerts.json").write_text("[]")
    (out / "report.md").write_text(f"# GridSight report — {city} {date}\n\nStub pipeline on SYNTHETIC data.\n")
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
