"""Pipeline entry point: python -m gridsight.run --city bucharest --date 2025-06-12

Phase 0: stubbed stages on synthetic data. Real stages replace the stubs per the Linear tickets.
A2 wraps them in a validation layer: corrupted inputs are flagged, a failing model falls back to the
baseline (is_fallback=True), and low-confidence decisions go to the human-review queue.
A3 adds the investment stage (site_assessment -> portfolio) and the final outputs: investment_report.md,
site_assessment.parquet (read by the dashboard) and grid / low-confidence alerts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from gridsight.agent.decision_log import DecisionLog
from gridsight.agent.investment import (
    BUDGET_EUR,
    LOW_CONFIDENCE,
    N_SITES,
    PLANNING_MODEL_VERSION,
    alert,
    plan_investment,
)
from gridsight.agent.outputs import (
    write_alerts,
    write_investment_report,
    write_report,
    write_schedule,
    write_site_assessment,
)
from gridsight.agent.validation import (
    DEFAULT_CONFIG,
    SITE_HOURLY_COLS,
    ReviewQueue,
    baseline_forecast,
    entity_confidence,
    history_stats,
    load_confidence,
    repair_forecast,
    sanitize_site_hourly,
)
from gridsight.contracts.schemas import validate
from gridsight.explain import build_explanation, explain_binding_constraints, similar_stations
from gridsight.synthetic.generate import generate

SYNTHETIC_CELLS = 6   # cells in the default synthetic data; each cell costs ~3 grid checks, keep the run fast


def run(city: str, date: str, out_dir: str | Path = "outputs", seed: int = 42,
        data: dict | None = None, model=None, config_path: str | Path = DEFAULT_CONFIG,
        explainer=None, new_sites: list[str] | None = None) -> dict:
    """`data` and `model(sh, sites, ts) -> forecast` can be injected (tests, real models).

    `explainer` (e.g. `LGBMExplainer`) adds feature attributions to each schedule decision;
    `new_sites` (h3 ids in `data["cells"]`) adds one `site` decision each with a similar-station lookup.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_confidence(config_path)
    data = data if data is not None else generate(seed=seed, n_cells=SYNTHETIC_CELLS)  # perceive (stub: synthetic)
    hour = pd.Timestamp(date, tz="UTC")
    ts = pd.date_range(hour, periods=24, freq="h")
    issues: list[dict] = []
    try:
        sh, qissues = sanitize_site_hourly(data.get("site_hourly"))
        issues += qissues
    except Exception as exc:  # noqa: BLE001 - corrupted input must never crash the run
        sh = pd.DataFrame({c: [] for c in SITE_HOURLY_COLS})
        sh["ts"] = pd.to_datetime(sh.ts, utc=True)
        issues.append(dict(kind="input_unusable", reason=f"{type(exc).__name__}: {exc}"))
    sites = sorted(sh.site_id.unique())
    stats = history_stats(sh)
    baseline = baseline_forecast(sh, sites, ts)
    degraded = any(i["kind"] == "input_unusable" for i in issues)
    # estimate: model if it works and is valid, else the hour-of-week baseline
    try:
        fc = baseline.assign(model_version="stub-0") if model is None else model(sh, sites, ts)
        fc, fissues = repair_forecast(fc, baseline)
        issues += fissues
    except Exception as exc:  # noqa: BLE001 - a failing model must never crash the pipeline
        issues.append(dict(kind="model_failure", reason=f"{type(exc).__name__}: {exc}"))
        fc = baseline
        degraded = True
    validate("forecast", fc)
    sched = pd.DataFrame(dict(
        hub_id="hub0", charger_id="c0", ts=ts,
        power_kw=fc.groupby("ts").p50.sum().reindex(ts, fill_value=0.0).values / 4,
        binding_constraint="stub"))                               # decide (stub)
    validate("schedule", sched)

    alerts = [dict(ts=hour.isoformat(), type="alert", message=f"{i['kind']}: {i['reason']}",
                   **{k: v for k, v in i.items() if k not in ("kind", "reason")}) for i in issues]
    if bool(fc.is_fallback.any()):
        alerts.append(dict(ts=hour.isoformat(), type="alert", message="forecast uses fallback baseline"))

    plan, plan_unavailable = None, None                           # invest (A3)
    if data.get("cells") is None or data.get("grid_zones") is None:
        plan_unavailable = "data has no cells or grid_zones"
    else:
        try:
            plan = plan_investment(data["cells"], data["grid_zones"], ts, n_sites=N_SITES, budget_eur=BUDGET_EUR)
        except Exception as exc:  # noqa: BLE001 - a planning failure must never crash the run
            plan_unavailable = f"{type(exc).__name__}: {exc}"
    if plan is not None:
        alerts += plan.alerts
    else:
        alerts.append(alert(hour.isoformat(), f"planning_unavailable: {plan_unavailable}"))

    log, queue = DecisionLog(), ReviewQueue()                     # explain + log
    binding = explain_binding_constraints(sched)
    for r in entity_confidence(fc, stats, cfg).itertuples():
        attrs = None
        if explainer is not None:
            try:
                attrs = explainer.explain_entity(r.entity_id, hour, len(ts))
            except Exception as exc:  # noqa: BLE001 - explanations must never crash the run
                issues.append(dict(kind="explanation_failure", reason=f"{type(exc).__name__}: {exc}"))
        did = log.record(hour, "schedule", f"stub schedule using forecast for {r.entity_id}",
                         input_refs=[f"site_hourly:{r.entity_id}"],
                         forecast_refs=sorted(fc[fc.entity_id == r.entity_id].model_version.unique()),
                         binding_constraint=binding["dominant"], confidence=r.confidence, status=r.status,
                         explanation=build_explanation("stub pipeline", attributions=attrs, binding=binding,
                                                       extra={"review_reasons": r.reasons}))
        if r.status == "human_review":
            queue.add(did, r.entity_id, r.reasons, r.confidence)
    if plan is not None:
        for r in plan.selection.itertuples():                     # one decision per selected site
            low = bool(r.confidence < LOW_CONFIDENCE)
            payback = None if pd.isna(r.payback_years) else float(r.payback_years)
            did = log.record(hour, "site", f"select {r.charger_type} at {r.h3_id}",
                             input_refs=[f"site_assessment:{r.h3_id}:{r.charger_type}"],
                             forecast_refs=[PLANNING_MODEL_VERSION], confidence=float(r.confidence),
                             status="human_review" if low else "auto",
                             explanation={"reason": "portfolio ILP maximising total NPV", "score": float(r.score),
                                          "npv_eur": float(r.npv_eur), "payback_years": payback})
            if low:
                reason = f"confidence {r.confidence:.2f} < {LOW_CONFIDENCE:g}"
                queue.add(did, r.h3_id, [reason], float(r.confidence))
                alerts.append(alert(hour.isoformat(), f"low_confidence_decision: {did} {r.charger_type} at "
                                                      f"{r.h3_id} ({reason})"))
    cells = data.get("cells")
    for cid in new_sites or []:
        sim = similar_stations(cells, cid)
        log.record(hour, "site", f"candidate site {cid}", input_refs=[f"cells:{cid}"], forecast_refs=[],
                   confidence=0.0, status="human_review",
                   explanation=build_explanation(f"new site {cid}", similar=sim))
    if degraded or not len(log):
        reasons = [i["reason"] for i in issues] or ["no forecast produced"]
        did = log.record(hour, "alert", "degraded run: fallback used", input_refs=["site_hourly"],
                         forecast_refs=sorted(fc.model_version.unique()), confidence=0.0,
                         status="human_review", explanation={"issues": issues})
        queue.add(did, "*", reasons, 0.0)
    dec = log.write(out / "decision_log.json")
    write_schedule(sched, out / "schedule.csv")
    write_alerts(alerts, out / "alerts.json")
    queue.write(out / "review_queue.json")
    write_report(city, date, dec, alerts, out / "report.md")
    if plan is not None:
        write_site_assessment(plan.assessments, out / "site_assessment.parquet")
    write_investment_report(city, date, plan.assessments if plan else None,
                            plan.selection if plan else pd.DataFrame(), out / "investment_report.md",
                            budget_eur=BUDGET_EUR, n_sites=N_SITES, low_confidence=LOW_CONFIDENCE,
                            unavailable=plan_unavailable)
    return {"files": sorted(p.name for p in out.iterdir()), "review_entries": len(queue),
            "n_alerts": len(alerts)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="bucharest")
    ap.add_argument("--date", default="2025-06-12")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    print(json.dumps(run(a.city, a.date, a.out)))


if __name__ == "__main__":
    main()
