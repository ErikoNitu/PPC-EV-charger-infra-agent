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


def main() -> None:
    st.set_page_config(page_title="GridSight", layout="wide")
    st.title("GridSight: charging site planning")
    path = data.site_assessment_path()
    try:
        df = _load(str(path), path.stat().st_mtime if path.exists() else 0.0)
    except FileNotFoundError as exc:
        st.error(str(exc))
        return
    except Exception as exc:  # noqa: BLE001 - show contract problems instead of a stack trace
        st.error(f"Could not load {path}: {exc}")
        return
    st.caption(f"Source: {path} ({len(df)} assessments, {df.h3_id.nunique()} cells)")
    only_feasible = st.sidebar.checkbox("Feasible sites only", value=False)
    types = st.sidebar.multiselect("Charger types", sorted(df.charger_type.unique()),
                                   default=sorted(df.charger_type.unique()))
    view = df[df.charger_type.isin(types)]
    if only_feasible:
        view = view[view.feasible]
    if view.empty:
        st.info("No sites match the filters.")
        return
    tab_map, tab_inv = st.tabs(["Map", "Investment"])
    with tab_map:
        render_map(view)
    with tab_inv:
        render_investment(view)


main()
