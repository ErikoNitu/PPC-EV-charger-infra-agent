"""GRI-38 (R1): rebuild `reports/` from generated outputs, so every number in the slides comes from code.

    make eval            # evaluation on test -> pipeline run -> this module
    python -m gridsight.reports [--outputs outputs] [--reports reports]

Inputs (all generated, none hand-made):
  outputs/model_a/{val_metrics.md,test_metrics.md}   `make train` / `make eval`
  data/processed/palo_alto/data_quality_report.md     `make data FETCH=1`
  outputs/{report.md,ops_kpis.csv,investment_report.md,site_assessment.parquet,grid_zones.csv}   `make run`
Also recomputed here: LP vs baselines on the synthetic ops case (gridsight.ops.compare), and the ILP vs greedy
portfolio on the run's site assessments (gridsight.planning.portfolio.compare).
Missing inputs are listed in reports/README.md instead of failing, so a partial setup still builds.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd


def _table(df: pd.DataFrame, index_name: str) -> str:
    cols = [index_name, *df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for name, r in df.iterrows():
        lines.append("| " + " | ".join([str(name), *(f"{v:.4g}" if isinstance(v, float) else str(v) for v in r)]) + " |")
    return "\n".join(lines)


def model_a_report(outputs: Path) -> str | None:
    d = outputs / "model_a"
    if not (d / "test_metrics.md").exists():
        return None
    meta = (d / "best_params.json").read_text() if (d / "best_params.json").exists() else "{}"
    val = (d / "val_metrics.md").read_text() if (d / "val_metrics.md").exists() else "(run `make train`)"
    return "\n".join(["# Model A: day-ahead site demand (generated)", "",
                      "Splits from `configs/default.yaml`; parameters chosen on validation by `make train`, test read "
                      "once by `gridsight.models.evaluation`.", "", "Chosen parameters:", "", "```json", meta, "```", "",
                      "## Validation", "", val, "", "## Test (and stress windows)", "", (d / "test_metrics.md").read_text(), ""])


def operations_report(outputs: Path) -> str:
    from gridsight.ops.compare import compare, to_markdown

    L = ["# Operations: LP controller vs baselines (generated)", ""]
    if (outputs / "ops_kpis.csv").exists():
        k = pd.read_csv(outputs / "ops_kpis.csv", index_col=0)
        L += ["## Pipeline run (real sessions transplanted to the Bucharest hub, synthetic transformer)", "",
              _table(k, "controller"), "",
              "REAL: the hub's sessions (Palo Alto site replayed on its analogue day, validation split). "
              "SYNTHETIC: the transformer. The hub transformer is set to a demo-sized rating (see `ops_meta.json`, "
              "`rated_kva` vs `catalog_kva`) because real sessions never overload the 250-630 kVA catalog ratings. "
              "The grid binds only because of that choice. Prices use a flat fallback when OPCOM is not fetched, so "
              "the LP cost saving here comes from peak shaving, not price arbitrage.", ""]
    L += ["## Synthetic stress case (small transformer, `python -m gridsight.ops.compare`)", "",
          "Uncontrolled and equal-share baselines vs the LP with P90 reserve on SYNTHETIC sessions and a 90 kVA "
          "transformer, chosen so that the grid limit binds.", "", to_markdown(compare()), ""]
    return "\n".join(L)


def grid_inputs_section(outputs: Path) -> list[str]:
    """GRI-58: which grid elements are real and which assumed, and how much the assumed ratings matter."""
    from gridsight.grid.sensitivity import to_markdown as sens_md

    zp, sp = outputs / "grid_zones.csv", outputs / "grid_sensitivity.csv"
    if not zp.exists() or "transformer_source" not in pd.read_csv(zp, nrows=1):
        return []
    z = pd.read_csv(zp)
    t = z.drop_duplicates("transformer_id")
    n_osm = int((t.transformer_source == "osm").sum())
    L = ["## Grid inputs: real vs assumed", "",
         "| Grid element | Status | Source / rule |", "|---|---|---|",
         f"| Transformer position, {n_osm} of {len(t)} | REAL | OpenStreetMap `power=transformer` / `power=substation` "
         "within 500 m of the candidate cell (ODbL) |",
         f"| Transformer position, {len(t) - n_osm} of {len(t)} | ASSUMED | one transformer per H3 res-7 parent cell |",
         "| Transformer rating (250 / 400 / 630 kVA) | ASSUMED | fixed rule on the res-7 parent id; OSM carries no ratings |",
         "| Base-load profile | ASSUMED | `synthetic_residential` / `_commercial` / `_mixed` by the cells' POI mix |",
         "| Cell-to-transformer mapping | ASSUMED | nearest OSM element, not the operator's topology (not public) |", ""]
    if sp.exists():
        L += ["### Sensitivity of the planning result to the assumed ratings", "",
              "Every rating scaled (0.5x smaller, 1x as assumed, 2x larger); same candidate cells, budget and site limit.", "",
              sens_md(pd.read_csv(sp)), ""]
    return L


def investment_report(outputs: Path) -> str | None:
    from gridsight.contracts.config import load_config
    from gridsight.planning.portfolio import compare, planning_param

    cfg = load_config()

    sa_path = outputs / "site_assessment.parquet"
    if not sa_path.exists() or not (outputs / "investment_report.md").exists():
        return None
    L = [(outputs / "investment_report.md").read_text().rstrip(), ""]
    zones = outputs / "grid_zones.csv"
    tof = dict(pd.read_csv(zones)[["h3_id", "transformer_id"]].values) if zones.exists() else None
    cmp = compare(pd.read_parquet(sa_path), planning_param(cfg, "budget_eur"),
                  int(planning_param(cfg, "max_sites")), tof, cfg).set_index("method")
    L += ["## ILP portfolio vs greedy top-N baseline", "", _table(cmp, "method"), ""]
    L += grid_inputs_section(outputs)
    return "\n".join(L)


def build(outputs: str | Path = "outputs", reports: str | Path = "reports",
          processed: str | Path = "data/processed") -> list[str]:
    out, rep = Path(outputs), Path(reports)
    rep.mkdir(parents=True, exist_ok=True)
    written, missing = [], []

    def put(name: str, text: str | None, how: str) -> None:
        if text is None:
            missing.append(f"- `{name}`: {how}")
            return
        (rep / name).write_text(text if text.endswith("\n") else text + "\n")
        written.append(name)

    put("model_a.md", model_a_report(out), "run `make train` then `make eval`")
    put("operations.md", operations_report(out), "")
    put("investment.md", investment_report(out), "run `make run`")
    dq = Path(processed) / "palo_alto" / "data_quality_report.md"
    if dq.exists():
        shutil.copyfile(dq, rep / "data_quality_palo_alto.md")
        written.append("data_quality_palo_alto.md")
    else:
        missing.append("- `data_quality_palo_alto.md`: run `make data FETCH=1`")
    if (out / "report.md").exists():
        shutil.copyfile(out / "report.md", rep / "pipeline_run.md")
        written.append("pipeline_run.md")
    else:
        missing.append("- `pipeline_run.md`: run `make run`")
    index = ["# reports/ (generated by `make eval`; do not edit by hand)", "",
             *[f"- [{n}]({n})" for n in sorted(written)],
             "- [error_analysis_palo_alto.md](error_analysis_palo_alto.md), "
             "[error_analysis_GRI-30.md](error_analysis_GRI-30.md): `make error-analysis` (long; not part of `make eval`)",
             "- [data_quality_report.md](data_quality_report.md): synthetic cleaning demo, `python -m gridsight.data.harmonise`", ""]
    if missing:
        index += ["## Not built this time", "", *missing, ""]
    (rep / "README.md").write_text("\n".join(index))
    return sorted(written)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--processed", default="data/processed")
    a = ap.parse_args()
    print("reports written:", ", ".join(build(a.outputs, a.reports, a.processed)))


if __name__ == "__main__":
    main()
