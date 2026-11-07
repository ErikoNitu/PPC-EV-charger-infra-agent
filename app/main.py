"""GridSight Streamlit app: site map and investment view. Reads `site_assessment` outputs only."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import data  # noqa: E402


@st.cache_data(show_spinner=False)
def _load(path: str, mtime: float) -> pd.DataFrame:
    return data.load_site_assessment(path)


def _fmt_payback(v) -> str:
    return "never" if pd.isna(v) else f"{v:.1f} y"


def render_map(df: pd.DataFrame) -> None:
    st.subheader("Candidate sites by score")
    best = data.with_positions(data.best_per_cell(df))
    if best.empty:
        st.warning("No rows have a valid H3 cell id, so nothing can be placed on the map.")
        return
    lo, hi = float(best.score.min()), float(best.score.max())
    best["color"] = [data.score_color(s, lo, hi, f) for s, f in zip(best.score, best.feasible, strict=True)]
    best["radius"] = 120
    best["payback"] = best.payback_years.map(_fmt_payback)
    layer = pdk.Layer("ScatterplotLayer", best, get_position="[lon, lat]", get_fill_color="color",
                      get_radius="radius", pickable=True)
    view = pdk.ViewState(latitude=float(best.lat.mean()), longitude=float(best.lon.mean()), zoom=11.5)
    tip = {"text": "{h3_id}\n{charger_type}  score {score}\nNPV {npv_eur} EUR  payback {payback}\nfeasible: {feasible}"}
    st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view, tooltip=tip, map_style=None))
    st.caption("Best charger type per cell. Green = high score, red = low, grey = fails the grid check.")


def render_investment(df: pd.DataFrame) -> None:
    st.subheader("Investment view")
    cells = sorted(df.sort_values("score", ascending=False).h3_id.unique(),
                   key=lambda c: -df[df.h3_id == c].score.max())
    cid = st.selectbox("Candidate cell (best first)", cells, key="cell")
    rows = df[df.h3_id == cid].sort_values("score", ascending=False).reset_index(drop=True)
    ctype = st.radio("Charger type", list(rows.charger_type), horizontal=True, key="ctype")
    r = rows[rows.charger_type == ctype].iloc[0]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Score", f"{r.score:.1f}")
    c2.metric("NPV", f"{r.npv_eur:,.0f} EUR")
    c3.metric("Payback", _fmt_payback(r.payback_years))
    c4.metric("Feasible (grid)", "yes" if r.feasible else "NO")
    c5.metric("Confidence", f"{r.confidence:.0%}")
    if not r.feasible:
        st.error("This site fails the grid check: the transformer would overload or voltage would be violated.")
    b = data.breakdown(r.score_breakdown)
    if b.get("note"):
        st.warning(f"Planner note: {b['note']}")

    st.markdown("**Score breakdown** (component value, 0 to 1, and its weight)")
    comp = data.components(r.score_breakdown)
    st.bar_chart(comp.set_index("component")["value"])
    st.dataframe(comp, hide_index=True, width="stretch")

    st.markdown("**All charger types for this cell**")
    table = rows.drop(columns="score_breakdown").assign(payback_years=rows.payback_years.map(_fmt_payback))
    st.dataframe(table, hide_index=True, width="stretch")


def _site_view() -> pd.DataFrame | None:
    """Site assessment rows after the sidebar filters, or None when there is nothing to show."""
    path = data.site_assessment_path()
    try:
        df = _load(str(path), path.stat().st_mtime if path.exists() else 0.0)
    except FileNotFoundError as exc:
        st.error(str(exc))
        return None
    except Exception as exc:  # noqa: BLE001 - show contract problems instead of a stack trace
        st.error(f"Could not load {path}: {exc}")
        return None
    st.caption(f"Source: {path} ({len(df)} assessments, {df.h3_id.nunique()} cells)")
    only_feasible = st.sidebar.checkbox("Feasible sites only", value=False)
    types = st.sidebar.multiselect("Charger types", sorted(df.charger_type.unique()),
                                   default=sorted(df.charger_type.unique()))
    view = df[df.charger_type.isin(types)]
    if only_feasible:
        view = view[view.feasible]
    if view.empty:
        st.info("No sites match the filters.")
        return None
    return view


def _missing_or_error(exc: Exception, what: str) -> None:
    if isinstance(exc, FileNotFoundError):
        st.info(str(exc))
    else:
        st.error(f"Could not load {what}: {exc}")


OPS_FILES = ("schedule.csv", "grid_check_result.csv", "grid_check_result.parquet")
LOG_FILES = ("decision_log.json", "review_queue.json")


@st.cache_data(show_spinner=False)
def _load_schedule(directory: str, mtime: float) -> pd.DataFrame:
    return data.load_schedule(directory)


@st.cache_data(show_spinner=False)
def _load_grid(directory: str, mtime: float) -> pd.DataFrame:
    return data.load_grid_check(directory)


def _schedule_section(directory: str, mtime: float) -> None:
    st.markdown("**Schedule**")
    try:
        sched = _load_schedule(directory, mtime)
    except Exception as exc:  # noqa: BLE001 - missing files and contract problems both get a message
        _missing_or_error(exc, directory)
        return
    if sched.empty:
        st.info("schedule.csv has no rows.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Schedule steps", f"{len(sched)}")
    c2.metric("Peak commanded power", f"{sched.power_kw.max():.1f} kW")
    c3.metric("Chargers", f"{sched.groupby(['hub_id', 'charger_id']).ngroups}")
    power = sched.pivot_table(index="ts", columns=["hub_id", "charger_id"], values="power_kw")
    power.columns = [f"{h}/{c}" for h, c in power.columns]
    st.line_chart(power)
    st.dataframe(sched, hide_index=True, width="stretch")

    st.markdown("**Binding constraints** (what limited the commanded power, per schedule step)")
    bc = sched.binding_constraint.value_counts().rename_axis("binding_constraint").reset_index(name="steps")
    bc["share"] = (bc.steps / bc.steps.sum()).map("{:.0%}".format)
    st.dataframe(bc, hide_index=True, width="stretch")


def _grid_section(directory: str, mtime: float) -> None:
    st.markdown("**Grid loading** (grid_check_result)")
    try:
        grid = _load_grid(directory, mtime)
    except Exception as exc:  # noqa: BLE001
        _missing_or_error(exc, directory)
        return
    if grid.empty:
        st.info("grid_check_result has no rows.")
        return
    if bool(grid.overload.any()):
        st.error("Overload in at least one step: loading is above the rated limit.")
    if bool(grid.voltage_violation.any()):
        st.error("Voltage violation in at least one step.")
    st.line_chart(grid.pivot_table(index="ts", columns="transformer_id", values="loading_pct"))
    per_trafo = grid.groupby("transformer_id").agg(
        peak_loading_pct=("loading_pct", "max"), min_headroom_kw=("headroom_kw", "min"),
        overload_steps=("overload", "sum"), voltage_violation_steps=("voltage_violation", "sum"),
    ).reset_index()
    st.dataframe(per_trafo, hide_index=True, width="stretch")
    st.caption("Per transformer over all checked steps. Headroom is the extra load the transformer can still take.")


def render_operations(directory: str) -> None:
    st.subheader("Operations")
    st.caption("Schedules, grid loading and binding constraints, read from `schedule.csv` and "
               "`grid_check_result` in the pipeline output directory.")
    mtime = data.latest_mtime(directory, OPS_FILES)
    _kpi_section(directory)
    _schedule_section(directory, mtime)
    _grid_section(directory, mtime)


def _kpi_section(directory: str) -> None:
    """LP controller vs uncontrolled charging (written by real-data runs: ops_kpis.csv, grid_check_uncontrolled.csv)."""
    kp = Path(directory) / "ops_kpis.csv"
    if not kp.exists():
        return
    k = pd.read_csv(kp, index_col=0)
    st.markdown("**LP controller vs uncontrolled charging** (same sessions, same transformer)")
    if {"lp_p90", "uncontrolled"} <= set(k.index):
        lp, unc = k.loc["lp_p90"], k.loc["uncontrolled"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Energy cost", f"EUR {lp.energy_cost_eur:.2f}", f"{lp.energy_cost_eur - unc.energy_cost_eur:+.2f}",
                  delta_color="inverse")
        c2.metric("Requests fully met", f"{lp.requests_fully_met_share:.0%}",
                  f"{(lp.requests_fully_met_share - unc.requests_fully_met_share) * 100:+.0f} pp")
        c3.metric("Peak hub power", f"{lp.peak_demand_kw:.1f} kW", f"{lp.peak_demand_kw - unc.peak_demand_kw:+.1f}",
                  delta_color="inverse")
        c4.metric("Overload hours", f"{lp.transformer_overload_hours:g}",
                  f"{lp.transformer_overload_hours - unc.transformer_overload_hours:+g}", delta_color="inverse")
    st.dataframe(k, width="stretch")
    up = Path(directory) / "grid_check_uncontrolled.csv"
    gp = Path(directory) / "grid_check_result.csv"
    if up.exists() and gp.exists():
        both = pd.concat([pd.read_csv(gp).assign(controller="lp_p90"),
                          pd.read_csv(up).assign(controller="uncontrolled")])
        both["ts"] = pd.to_datetime(both.ts, utc=True)
        st.caption("Hub transformer loading (%) under each controller")
        st.line_chart(both.pivot_table(index="ts", columns="controller", values="loading_pct"))


@st.cache_data(show_spinner=False)
def _load_log(directory: str, mtime: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    return data.load_decision_log(directory), data.load_review_queue(directory)


def render_agent_log(directory: str) -> None:
    st.subheader("Agent log")
    st.caption("Decision records, their explanations and the human-review queue, read from "
               "`decision_log.json` and `review_queue.json` in the pipeline output directory.")
    try:
        dec, queue = _load_log(directory, data.latest_mtime(directory, LOG_FILES))
    except Exception as exc:  # noqa: BLE001
        _missing_or_error(exc, directory)
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Decisions", f"{len(dec)}")
    c2.metric("Need human review", f"{int((dec.status == 'human_review').sum())}")
    c3.metric("Review queue", f"{len(queue)}")

    st.markdown("**Human-review queue**")
    if queue.empty:
        st.success("The review queue is empty.")
    else:
        q = queue.assign(reasons=queue.reasons.map(lambda r: "; ".join(map(str, r)) if isinstance(r, list) else str(r)))
        q = q.merge(dec[["decision_id", "type", "action"]], on="decision_id", how="left")
        st.dataframe(q[["decision_id", "entity_id", "type", "action", "confidence", "reasons"]],
                     hide_index=True, width="stretch")

    st.markdown("**Decision records**")
    if dec.empty:
        st.info("decision_log.json has no records.")
        return
    cols = ["decision_id", "ts", "type", "action", "status", "confidence", "binding_constraint"]
    st.dataframe(dec[cols], hide_index=True, width="stretch")
    did = st.selectbox("Explain a decision", list(dec.decision_id), key="explain_id")
    r = dec[dec.decision_id == did].iloc[0]
    st.markdown(f"**{r.action}**  (status `{r.status}`, confidence {r.confidence:.0%})")
    st.markdown("Explanation")
    st.json(data.parse_json(r.explanation))
    e1, e2 = st.columns(2)
    e1.markdown("Input refs")
    e1.json(data.parse_json(r.input_refs))
    e2.markdown("Forecast refs")
    e2.json(data.parse_json(r.forecast_refs))


def main() -> None:
    st.set_page_config(page_title="GridSight", layout="wide")
    st.title("GridSight: charging site planning")
    view = _site_view()
    tab_map, tab_inv, tab_ops, tab_log = st.tabs(["Map", "Investment", "Operations", "Agent log"])
    with tab_map:
        if view is not None:
            render_map(view)
    with tab_inv:
        if view is not None:
            render_investment(view)
    out = str(data.output_dir())
    with tab_ops:
        render_operations(out)
    with tab_log:
        render_agent_log(out)


main()
