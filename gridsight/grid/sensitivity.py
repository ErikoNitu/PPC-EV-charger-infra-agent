"""GRI-58: how much does the planning result depend on the ASSUMED transformer ratings?

Re-runs the investment planner with every rating scaled (default 0.5x smaller, 1x as assumed, 2x larger) and
tabulates what changes. Ratings are not public, so this shows which conclusions survive the assumption.
"""
from __future__ import annotations

import pandas as pd

SCALES = (0.5, 1.0, 2.0)


def rating_sensitivity(cells: pd.DataFrame, zones: pd.DataFrame, ts: pd.DatetimeIndex,
                       scales=SCALES) -> pd.DataFrame:
    from gridsight.agent.investment import plan_investment

    rows, base_sel = [], None
    for k in scales:
        plan = plan_investment(cells, zones.assign(rated_kva=zones.rated_kva * k), ts)
        a, sel = plan.assessments, plan.selection
        sites = tuple(sorted(sel.h3_id)) if len(sel) else ()
        if k == 1.0:
            base_sel = sites
        rows.append({"rating_scale": k, "mean_rated_kva": round(float(zones.drop_duplicates("transformer_id").rated_kva.mean() * k), 0),
                     "feasible_assessments": int(a.feasible.sum()), "assessments": int(len(a)),
                     "feasible_cells": int(a[a.feasible].h3_id.nunique()), "cells": int(a.h3_id.nunique()),
                     "base_load_violations": int(sum("base load" in x.get("message", "") for x in plan.alerts)),
                     "selected_sites": len(sites), "portfolio_npv_eur": round(float(sel.npv_eur.sum()), 0) if len(sel) else 0.0,
                     "_sites": sites})
    df = pd.DataFrame(rows)
    df["same_sites_as_base"] = [s == base_sel for s in df.pop("_sites")]
    return df


def to_markdown(df: pd.DataFrame) -> str:
    cols = ["rating_scale", "mean_rated_kva", "feasible_cells", "feasible_assessments", "base_load_violations",
            "selected_sites", "portfolio_npv_eur", "same_sites_as_base"]
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = "".join("| " + " | ".join(f"{r[c]:,.0f}" if isinstance(r[c], float) and c.endswith("eur") else str(r[c])
                                    for c in cols) + " |\n" for _, r in df.iterrows())
    return head + body
