"""Pipeline entry point: python -m gridsight.run --city bucharest --date 2025-06-12

Phase 0: stubbed stages on synthetic data. Real stages replace the stubs per the Linear tickets.
A2 wraps them in a validation layer: corrupted inputs are flagged, a failing model falls back to the
baseline (is_fallback=True), and low-confidence decisions go to the human-review queue.
A3 adds the investment stage (site_assessment -> portfolio) and the final outputs: investment_report.md,
site_assessment.parquet (read by the dashboard) and grid / low-confidence alerts.
I1 (GRI-49) adds the real-data path (`--data-dir data/processed`): real inputs (gridsight.agent.real_data),
the trained Model A with SHAP attributions, and the LP controller vs uncontrolled charging at one hub
(gridsight.agent.operations). Without `--data-dir` the synthetic stub path is unchanged.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import pandas as pd

from gridsight.agent.decision_log import DecisionLog
from gridsight.agent.investment import (
    LOW_CONFIDENCE,
    PLANNING_MODEL_VERSION,
    alert,
    plan_investment,
)
from gridsight.agent.operations import operate_hub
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
from gridsight.contracts.config import load_config
from gridsight.contracts.schemas import validate
from gridsight.explain import build_explanation, explain_binding_constraints, similar_stations
from gridsight.grid.sensitivity import rating_sensitivity
from gridsight.planning.portfolio import planning_param
from gridsight.synthetic.generate import generate

DEFAULT_MODEL_DIR = Path("outputs/model_a/model")
REAL_REPORT_NOTE = ("Real-data run: Palo Alto charging history transplanted to the Bucharest hub (no public Romanian "
                    "session data), available OPCOM prices or a flagged flat-price fallback, PVGIS solar, OSM POIs and stations. Transformer positions "
                    "are real OSM where one is near a cell (else assumed); ratings, base load and topology are ASSUMED. "
                    "See the data notes below.")
REAL_INVEST_NOTE = ("Bucharest cells from OpenStreetMap POIs, roads and charging stations. Demand per cell is the "
                    "transparent heuristic in `gridsight.planning.heuristic_demand` (approved Model B fallback, "
                    "anchored on real Palo Alto site energy), so confidence is discounted. Transformer ratings, base "
                    "load and topology are ASSUMED (positions real where OSM has them).")

SYNTHETIC_CELLS = 6   # cells in the default synthetic data; each cell costs ~3 grid checks, keep the run fast

# Only these files belong to a pipeline run. Models, evaluation artifacts and human audit history are retained.
RUN_OUTPUTS = {
    "decision_log.json", "schedule.csv", "schedule_uncontrolled.csv", "forecast.csv", "grid_check_result.csv",
    "grid_check_result.parquet", "grid_check_uncontrolled.csv", "ops_kpis.csv", "ops_timeseries.csv",
    "ops_sessions.csv", "ops_meta.json", "grid_zones.csv", "transformer_headroom.csv", "grid_sensitivity.csv",
    "cells.parquet", "cell_names.csv", "stations.parquet", "alerts.json", "review_queue.json", "report.md",
    "site_assessment.parquet", "investment_report.md", "run_meta.json",
}


def run(city: str, date: str, out_dir: str | Path = "outputs", seed: int = 42,
        data: dict | None = None, model=None, config_path: str | Path = DEFAULT_CONFIG,
        explainer=None, new_sites: list[str] | None = None, data_dir: str | Path | None = None,
        model_dir: str | Path = DEFAULT_MODEL_DIR) -> dict:
    """Build a fresh run before publishing it; failures preserve the previously displayed results."""
    out = Path(out_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{out.name}-run-", dir=out.parent) as tmp:
        stage = Path(tmp)
        result = _run(city, date, stage, seed, data, model, config_path, explainer, new_sites, data_dir, model_dir)
        publish_outputs(stage, out)
        result["files"] = sorted(p.name for p in out.iterdir())
        return result


def publish_outputs(stage: Path, out: Path) -> None:
    """Publish a bundle, restoring the previous files if publication fails.

    Keep unrelated models and human audit history. The run metadata is written
    last; backing up every affected file also protects against failures between
    the individual file replacements or while removing obsolete run outputs.
    """
    out.mkdir(parents=True, exist_ok=True)
    generated = {p.name for p in stage.iterdir()}
    affected = generated | RUN_OUTPUTS
    with tempfile.TemporaryDirectory(prefix=f".{out.name}-rollback-", dir=out.parent) as tmp:
        backup = Path(tmp)
        previous = {name for name in affected if (out / name).exists()}
        # A backup failure happens before any published file is changed.
        for name in previous:
            shutil.copy2(out / name, backup / name)
        try:
            for name in sorted(generated - {"run_meta.json"}):
                (stage / name).replace(out / name)
            for name in RUN_OUTPUTS - generated:
                (out / name).unlink(missing_ok=True)
            (stage / "run_meta.json").replace(out / "run_meta.json")
        except BaseException:
            for name in affected:
                if name in previous:
                    (backup / name).replace(out / name)
                else:
                    (out / name).unlink(missing_ok=True)
            raise


def _run(city: str, date: str, out_dir: str | Path = "outputs", seed: int = 42,
         data: dict | None = None, model=None, config_path: str | Path = DEFAULT_CONFIG,
         explainer=None, new_sites: list[str] | None = None, data_dir: str | Path | None = None,
         model_dir: str | Path = DEFAULT_MODEL_DIR) -> dict:
    """`data` and `model(sh, sites, ts) -> forecast` can be injected (tests, real models).

    `explainer` (e.g. `LGBMExplainer`) adds feature attributions to each schedule decision;
    `new_sites` (h3 ids in `data["cells"]`) adds one `site` decision each with a similar-station lookup.
    `data_dir` switches to real inputs; the trained model in `model_dir` is then used when `model` is None.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clock = _Stages()
    cfg = load_confidence(config_path)
    hour = pd.Timestamp(date, tz="UTC")
    ts = pd.date_range(hour, periods=24, freq="h")
    issues: list[dict] = []
    notes: list[str] = []
    if data is None and data_dir is not None:                     # perceive: real data
        from gridsight.agent.real_data import load_real_inputs
        data = load_real_inputs(data_dir, date, city)
        notes = list(data.get("notes", []))
        if model is None:
            model, explainer, mnote = _load_model(model_dir, data, explainer)
            notes.append(mnote)
    data = data if data is not None else generate(seed=seed, n_cells=SYNTHETIC_CELLS)  # perceive (stub: synthetic)
    cell_names: dict[str, str] = dict(data.get("cell_names") or {})   # GRI-66: real runs only, else H3 labels
    try:
        sh, qissues = sanitize_site_hourly(data.get("site_hourly"))
        issues += qissues
    except Exception as exc:  # noqa: BLE001 - corrupted input must never crash the run
        sh = pd.DataFrame({c: [] for c in SITE_HOURLY_COLS})
        sh["ts"] = pd.to_datetime(sh.ts, utc=True)
        issues.append(dict(kind="input_unusable", reason=f"{type(exc).__name__}: {exc}"))
    sites = sorted(sh.site_id.unique())
    clock.mark("perceive")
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
    clock.mark("estimate")
    ops_res, ops = None, data.get("ops")
    if ops is not None:                                           # decide: LP controller at the hub
        try:
            ops_res = operate_hub(ops, data["grid_zones"], data["prices"], data.get("pv_profile"), fc, ts)
        except Exception as exc:  # noqa: BLE001 - an optimiser failure must never crash the run
            issues.append(dict(kind="operations_failure", reason=f"{type(exc).__name__}: {exc}"))
            degraded = True
    if ops_res is not None:
        sched = ops_res.schedule
    else:
        sched = pd.DataFrame(dict(
            hub_id="hub0", charger_id="c0", ts=ts,
            power_kw=fc.groupby("ts").p50.sum().reindex(ts, fill_value=0.0).values / 4,
            binding_constraint="stub"))                           # decide (stub)
    validate("schedule", sched)
    clock.mark("operate")

    alerts = [dict(ts=hour.isoformat(), type="alert", message=f"data_note: {n}") for n in notes]
    alerts += [dict(ts=hour.isoformat(), type="alert", message=f"{i['kind']}: {i['reason']}",
                    **{k: v for k, v in i.items() if k not in ("kind", "reason")}) for i in issues]
    if ops_res is not None:
        alerts += ops_res.alerts
    if bool(fc.is_fallback.any()):
        alerts.append(dict(ts=hour.isoformat(), type="alert", message="forecast uses fallback baseline"))

    plan, plan_unavailable = None, None                           # invest (A3)
    if data.get("cells") is None or data.get("grid_zones") is None:
        plan_unavailable = "data has no cells or grid_zones"
    else:
        try:
            plan = plan_investment(data["cells"], data["grid_zones"], ts)
        except Exception as exc:  # noqa: BLE001 - a planning failure must never crash the run
            plan_unavailable = f"{type(exc).__name__}: {exc}"
    sens = None
    if plan is not None and data_dir is not None:                 # GRI-58: ratings are assumed, show how much that matters
        try:
            sens = rating_sensitivity(data["cells"], data["grid_zones"], ts)
        except Exception as exc:  # noqa: BLE001 - a side analysis must never crash the run
            notes.append(f"grid_sensitivity unavailable: {type(exc).__name__}: {exc}")
    if plan is not None:
        alerts += plan.alerts
    else:
        alerts.append(alert(hour.isoformat(), f"planning_unavailable: {plan_unavailable}"))
    clock.mark("plan")

    log, queue = DecisionLog(), ReviewQueue()                     # explain + log
    binding = explain_binding_constraints(sched)
    for r in entity_confidence(fc, stats, cfg).itertuples():
        attrs = None
        if explainer is not None:
            try:
                attrs = explainer.explain_entity(r.entity_id, hour, len(ts))
            except Exception as exc:  # noqa: BLE001 - explanations must never crash the run
                issues.append(dict(kind="explanation_failure", reason=f"{type(exc).__name__}: {exc}"))
        if ops_res is not None and r.entity_id == ops.hub_site:
            action = (f"LP schedule for hub {ops.hub_site} ({len(ops.sessions)} sessions, "
                      f"transformer {ops.transformer_id}) using forecast for {r.entity_id}")
        elif ops_res is not None:
            action = f"day-ahead forecast for {r.entity_id}"
        else:
            action = f"stub schedule using forecast for {r.entity_id}"
        did = log.record(hour, "schedule", action,
                         input_refs=[f"site_hourly:{r.entity_id}"],
                         forecast_refs=sorted(fc[fc.entity_id == r.entity_id].model_version.unique()),
                         binding_constraint=binding["dominant"], confidence=r.confidence, status=r.status,
                         explanation=build_explanation("lp controller with P90 reserve" if ops_res is not None
                                                       else "stub pipeline", attributions=attrs, binding=binding,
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
    clock.mark("log")
    dec = log.write(out / "decision_log.json")
    write_schedule(sched, out / "schedule.csv")
    validate("forecast", fc)
    fc.to_csv(out / "forecast.csv", index=False)
    if ops_res is not None:
        write_schedule(ops_res.schedule_uncontrolled, out / "schedule_uncontrolled.csv")
        ops_res.grid_check.to_csv(out / "grid_check_result.csv", index=False)
        ops_res.grid_check_uncontrolled.to_csv(out / "grid_check_uncontrolled.csv", index=False)
        ops_res.kpis.to_csv(out / "ops_kpis.csv")
        ops_res.timeseries.to_csv(out / "ops_timeseries.csv", index=False)
        ops_res.sessions.to_csv(out / "ops_sessions.csv", index=False)
        (out / "ops_meta.json").write_text(json.dumps(ops_res.meta, indent=2))
    if data_dir is not None:                                      # map layers for the dashboard
        if data.get("grid_zones") is not None:
            data["grid_zones"].to_csv(out / "grid_zones.csv", index=False)   # REAL/ASSUMED zones (transformer_source column)
            try:
                _transformer_headroom(data["grid_zones"], ts).to_csv(out / "transformer_headroom.csv", index=False)
            except Exception as exc:  # noqa: BLE001 - a map layer must never crash the run
                notes.append(f"transformer_headroom unavailable: {type(exc).__name__}: {exc}")
        if sens is not None:
            sens.to_csv(out / "grid_sensitivity.csv", index=False)
        if data.get("cells_all") is not None:
            data["cells_all"].to_parquet(out / "cells.parquet", index=False)
        if cell_names:
            pd.DataFrame(sorted(cell_names.items()), columns=["h3_id", "name"]).to_csv(out / "cell_names.csv", index=False)
        if data.get("stations") is not None:
            data["stations"].to_parquet(out / "stations.parquet", index=False)
    write_alerts(alerts, out / "alerts.json")
    queue.write(out / "review_queue.json")
    real = data_dir is not None
    write_report(city, date, dec, alerts, out / "report.md",
                 data_note=REAL_REPORT_NOTE if real else None, sections=_report_sections(notes, ops_res))
    if plan is not None:
        write_site_assessment(plan.assessments, out / "site_assessment.parquet")
    plan_cfg = load_config()
    write_investment_report(city, date, plan.assessments if plan else None,
                            plan.selection if plan else pd.DataFrame(), out / "investment_report.md",
                            budget_eur=planning_param(plan_cfg, "budget_eur"),
                            n_sites=int(planning_param(plan_cfg, "max_sites")), low_confidence=LOW_CONFIDENCE,
                            unavailable=plan_unavailable, data_note=REAL_INVEST_NOTE if real else None, names=cell_names)
    clock.mark("act")
    meta = _run_meta(city, date, seed, data_dir, clock, sh, sites, fc, ops_res, plan, plan_unavailable, dec, queue,
                     alerts, issues, notes, degraded)
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return {"files": sorted(p.name for p in out.iterdir()), "review_entries": len(queue),
            "n_alerts": len(alerts)}


class _Stages:
    """Wall-clock timing of the pipeline stages (for run_meta.json and the Agent log view)."""

    def __init__(self) -> None:
        self.started = pd.Timestamp.now(tz="UTC")
        self._last = time.perf_counter()
        self.seconds: dict[str, float] = {}

    def mark(self, name: str) -> None:
        now = time.perf_counter()
        self.seconds[name] = round(now - self._last, 2)
        self._last = now


def _transformer_headroom(zones: pd.DataFrame, ts: pd.DatetimeIndex) -> pd.DataFrame:
    """Base-load peak per transformer over the run day: loading and headroom at the peak hour (ratings assumed)."""
    from gridsight.grid.network import PandapowerGrid

    g = PandapowerGrid()
    g.build(zones)
    tids = sorted(zones.transformer_id.unique())
    res = g.check(pd.concat([pd.DataFrame({"transformer_id": t, "ts": ts, "extra_load_kw": 0.0}) for t in tids]))
    peak = res.loc[res.groupby("transformer_id").loading_pct.idxmax()].set_index("transformer_id")
    z = zones.groupby("transformer_id").agg(rated_kva=("rated_kva", "first"), n_cells=("h3_id", "size"),
                                            base_load_profile_id=("base_load_profile_id", "first"))
    z["transformer_source"] = zones.groupby("transformer_id").transformer_source.first() \
        if "transformer_source" in zones else "assumed"
    out = z.join(peak[["ts", "loading_pct", "headroom_kw"]]).rename(
        columns={"ts": "peak_ts", "loading_pct": "peak_loading_pct", "headroom_kw": "peak_headroom_kw"})
    out["headroom_pct"] = 100.0 - out.peak_loading_pct
    return out.reset_index()


def _run_meta(city, date, seed, data_dir, clock, sh, sites, fc, ops_res, plan, plan_unavailable, dec, queue,
              alerts, issues, notes, degraded) -> dict:
    """What the Agent log view shows per stage. Every number is counted from this run's objects."""
    flagged = [dict(reason=i["reason"], rows=int(i.get("rows", 0))) for i in issues if i["kind"] == "input_quality"]
    kinds = {i["kind"] for i in issues}
    fallback = bool(fc.is_fallback.any())
    n_review = int((dec.status == "human_review").sum()) if len(dec) else 0
    cmd = f"python -m gridsight.run --city {city} --date {date}" + (f" --data-dir {data_dir}" if data_dir else "")
    stages = [
        dict(name="Perceive", status="degraded" if "input_unusable" in kinds else ("flagged" if flagged else "ok"),
             summary=f"{len(sh):,} site-hours from {len(sites)} sites validated; "
                     f"{sum(f['rows'] for f in flagged):,} rows flagged", seconds=clock.seconds.get("perceive")),
        dict(name="Estimate", status="fallback" if fallback or "model_failure" in kinds else "ok",
             summary=f"{', '.join(sorted(fc.model_version.unique())) or 'no model'} for {fc.entity_id.nunique()} sites",
             seconds=clock.seconds.get("estimate")),
        dict(name="Operate", status="failed" if "operations_failure" in kinds else ("ok" if ops_res else "stub"),
             summary=(f"LP vs uncontrolled at hub {ops_res.meta['hub_id']}: {ops_res.meta['n_sessions']} sessions, "
                      f"transformer {ops_res.meta['transformer_id']}") if ops_res else "placeholder schedule (no hub data)",
             seconds=clock.seconds.get("operate")),
        dict(name="Plan", status="ok" if plan is not None else "unavailable",
             summary=(f"{plan.assessments.h3_id.nunique()} cells x {plan.assessments.charger_type.nunique()} charger "
                      f"types grid-checked; portfolio of {len(plan.selection)} sites") if plan is not None
             else f"unavailable: {plan_unavailable}", seconds=clock.seconds.get("plan")),
        dict(name="Log", status="review" if n_review else "ok",
             summary=f"{len(dec)} decisions linked to inputs and forecasts; {n_review} need a person",
             seconds=clock.seconds.get("log")),
        dict(name="Act", status="ok", summary=f"schedule, reports and {len(alerts)} alerts written",
             seconds=clock.seconds.get("act")),
    ]
    return dict(city=city, date=date, seed=seed, mode="real" if data_dir else "synthetic", command=cmd,
                started=clock.started.isoformat(), finished=pd.Timestamp.now(tz="UTC").isoformat(),
                seconds_total=round(sum(v for v in clock.seconds.values() if v), 2), degraded=bool(degraded),
                stages=stages, input_checks=flagged, notes=notes, review_entries=len(queue))


def _report_sections(notes: list[str], ops_res) -> list[str]:
    lines: list[str] = []
    if notes:
        lines += ["## Data notes", ""] + [f"- {n}" for n in notes] + [""]
    if ops_res is not None:
        k = ops_res.kpis
        cols = list(k.columns)
        lines += ["## Operations: LP controller vs uncontrolled", "",
                  "| controller | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
        lines += [f"| {name} | " + " | ".join(f"{v:.3g}" for v in r) + " |" for name, r in k.iterrows()]
        lines.append("")
    return lines


def _load_model(model_dir: str | Path, data: dict, explainer):
    """Load Model A and keep its source feature clock while mapping output times to the replay."""
    from gridsight.explain.shap_explainer import LGBMExplainer
    from gridsight.models.lgbm import LGBMQuantile, as_run_model

    if not (Path(model_dir) / "model_meta.json").exists():
        return None, explainer, (f"model: no trained Model A in {model_dir} (run `make train SOURCE=...`); "
                                 "hour-of-week baseline used")
    m = LGBMQuantile.load(model_dir)
    offset = pd.Timedelta(getattr(data.get("ops"), "offset", pd.Timedelta(0)))
    if pd.isna(offset):
        raise ValueError("real-data replay needs a finite source time offset")
    history, weather = data["site_hourly"], data.get("weather")
    if offset:
        history = history.assign(ts=history.ts - offset)
        if weather is not None:
            weather = weather.assign(ts=weather.ts - offset)
    m.update_history(history, weather)
    note = f"model: {m.version} loaded from {model_dir}"
    if offset:
        note += ("; forecast and SHAP features use the original source UTC calendar; "
                 f"output timestamps are shifted by {offset} for the replay")
    return as_run_model(m, time_offset=offset), explainer or LGBMExplainer(m, time_offset=offset), note


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="bucharest")
    ap.add_argument("--date", default="2025-06-12")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--data-dir", default=None, help="real inputs (e.g. data/processed); synthetic when omitted")
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    a = ap.parse_args()
    print(json.dumps(run(a.city, a.date, a.out, data_dir=a.data_dir, model_dir=a.model_dir)))


if __name__ == "__main__":
    main()
