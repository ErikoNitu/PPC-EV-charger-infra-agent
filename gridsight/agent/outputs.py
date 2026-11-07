"""Output writers for reports, schedules and alerts."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from gridsight.contracts.config import load_config
from gridsight.contracts.schemas import validate


def write_schedule(schedule: pd.DataFrame, path: str | Path) -> None:
    validate("schedule", schedule)
    schedule.to_csv(path, index=False)


def write_alerts(alerts: list[dict], path: str | Path) -> None:
    Path(path).write_text(json.dumps(alerts, indent=2, default=str))


def write_report(city: str, date: str, decisions: pd.DataFrame, alerts: list[dict],
                 path: str | Path, *, data_note: str | None = None, sections: list[str] | None = None) -> None:
    # An empty decisions frame may lack the `status` column entirely; count it as zero.
    statuses = decisions["status"] if "status" in decisions.columns else pd.Series([], dtype=object)
    n_review = int((statuses == "human_review").sum())
    lines = [f"# GridSight report: {city} {date}", "",
             data_note or "Stub pipeline on SYNTHETIC data.", "",
             f"- Decisions: {len(decisions)} ({n_review} need human review)",
             f"- Alerts: {len(alerts)}", ""]
    lines += sections or []
    Path(path).write_text("\n".join(lines))


def write_site_assessment(assessments: pd.DataFrame, path: str | Path) -> None:
    """Save the `site_assessment` table as parquet (the dashboard reads outputs/site_assessment.parquet)."""
    validate("site_assessment", assessments)
    assessments.to_parquet(path, index=False)


def _md_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return lines


def write_investment_report(city: str, date: str, assessments: pd.DataFrame | None,
                            selection: pd.DataFrame, path: str | Path, *, budget_eur: float, n_sites: int,
                            low_confidence: float, unavailable: str | None = None,
                            data_note: str | None = None, names: dict[str, str] | None = None) -> None:
    """Markdown investment report built from `site_assessment` rows and the portfolio selection.

    `names` (h3_id -> OSM neighbourhood / sector, GRI-66) shows as "Name (h3_id)"; cells without a name keep the bare H3 id.
    """
    cell = lambda h: f"{names[h]} ({h})" if names and names.get(h) else h  # noqa: E731
    lines = [f"# GridSight investment report: {city} {date}", "",
             data_note or ("SYNTHETIC data. Demand per cell is a heuristic (flat profile from `label_kwh`), "
                           "not a model forecast, so confidence is discounted."), ""]
    if assessments is None:
        lines += [f"Planning unavailable: {unavailable}", ""]
        Path(path).write_text("\n".join(lines))
        return
    n_cells = assessments.h3_id.nunique()
    n_feas = int(assessments.feasible.sum())
    lines += ["## Portfolio", "",
              f"- Method: ILP maximising total NPV, max {n_sites} sites, capex budget EUR {budget_eur:,.0f}, "
              "one charger type per cell, spacing and transformer headroom as in `planning.portfolio`.",
              f"- Selected: {len(selection)} sites, capex EUR "
              f"{sum(_capex(t) for t in selection.charger_type):,.0f}, total NPV EUR {selection.npv_eur.sum():,.0f}."]
    below = int((selection.confidence < low_confidence).sum())
    lines.append(f"- Selected sites below confidence {low_confidence:g} (human review): {below}")
    lines.append("")
    if len(selection):
        rows = [[cell(r.h3_id), r.charger_type, f"{r.score:.1f}", f"{r.npv_eur:,.0f}", _payback(r.payback_years),
                 f"{r.confidence:.2f}", "review" if r.confidence < low_confidence else "auto"]
                for r in selection.itertuples()]
        lines += _md_table(["Cell", "Charger", "Score", "NPV (EUR)", "Payback (y)", "Confidence", "Status"], rows)
        lines.append("")
    lines += ["## Candidates", "",
              f"- Cells assessed: {n_cells}; site assessments: {len(assessments)}; feasible: {n_feas}", ""]
    top = assessments.sort_values(["score", "h3_id", "charger_type"], ascending=[False, True, True]).head(10)
    rows = [[cell(r.h3_id), r.charger_type, f"{r.score:.1f}", f"{r.npv_eur:,.0f}", _payback(r.payback_years),
             f"{r.confidence:.2f}", "yes" if r.feasible else "no"] for r in top.itertuples()]
    lines += _md_table(["Cell", "Charger", "Score", "NPV (EUR)", "Payback (y)", "Confidence", "Feasible"], rows)
    lines += ["", "## Limitations", "",
              "- Demand is a flat heuristic per cell; no per-cell model forecast is used yet.",
              "- Grid checks use the synthetic transformer base-load profiles in `grid_zones`."]
    Path(path).write_text("\n".join(lines) + "\n")


def _capex(charger_type: str) -> float:
    return float(load_config()["financial"]["charger_types"][charger_type]["capex_eur"])


def _payback(years) -> str:
    return "never" if pd.isna(years) else f"{years:.1f}"
