"""GridSight dashboard (Streamlit). Reads pipeline outputs only; `Run agent` re-runs `gridsight.run`.

    make app            # or: streamlit run app/main.py
Output directory: GRIDSIGHT_OUTPUT_DIR (default outputs/); site assessment: GRIDSIGHT_SITE_ASSESSMENT.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import data, theme  # noqa: E402
from app.prepare_outputs import MODEL_META, _copy_assessment  # noqa: E402
from app.views import investment_view, load_ctx, log_view, map_view, operations_view, synthetic_banner  # noqa: E402

PAGES = {"Map": map_view, "Investment": investment_view, "Operations": operations_view, "Agent log": log_view}
REAL_DATA = Path("data/processed")


def _run_agent(ctx) -> None:
    from gridsight.run import run

    meta = ctx.run_meta
    real = REAL_DATA.joinpath("palo_alto", "site_hourly.parquet").exists()
    if ctx.real and not real:
        st.error("This is a real-data run, but its source data is missing. Restore data/processed before running again.")
        return
    if real and not MODEL_META.exists():
        st.error("Real data is present but Model A is missing. Run `make train` before running the agent.")
        return
    try:
        with st.spinner("Running the agent: perceive, estimate, operate, plan, log, act (about a minute on real data)"):
            city, date = meta.get("city", "bucharest"), meta.get("date", "2025-06-12")
            if real:
                r = run(city, date, ctx.out, data_dir=REAL_DATA)
                _copy_assessment(ctx.out, data.site_assessment_path())
            else:
                from app.demo_outputs import write_all
                write_all(data.site_assessment_path(), out_dir=ctx.out, city=city, date=date)
                r = {"n_alerts": len(data.read_json("alerts.json", ctx.out, [])),
                     "review_entries": len(data.load_review_queue(ctx.out))}
    except Exception as exc:  # noqa: BLE001 - a failed run must leave the dashboard usable
        st.error(f"Agent run failed: {exc}")
        return
    st.cache_data.clear()
    st.session_state.run_notice = f"Run finished: {r['n_alerts']} alerts, {r['review_entries']} items for review"
    st.rerun()


def _topbar(ctx) -> str:
    meta = ctx.run_meta
    badge = ("Real sessions (Palo Alto, transplanted) · grid: OSM positions, assumed ratings" if ctx.real else "Synthetic data · demo")
    with st.container(key="topbar"):
        c1, c2, c4 = st.columns([1.2, 4, 1], vertical_alignment="center")
        c1.markdown(f'<div class="gs-brand">{theme.LOGO}GridSight</div>', unsafe_allow_html=True)
        with c2:
            page = st.radio("Page", list(PAGES), horizontal=True, key="nav", label_visibility="collapsed")
        with c4:
            if st.button("Run agent", key="run_agent", width="stretch"):
                _run_agent(ctx)
        st.markdown(f'<div class="gs-chips"><span class="gs-chip">City: {theme.esc(meta.get("city", "bucharest").title())}'
                    f'</span><span class="gs-chip mono">{theme.esc(meta.get("date", "2025-06-12"))}</span>'
                    f'<span class="gs-chip warn">{theme.esc(badge)}</span></div>', unsafe_allow_html=True)
    return page


def main() -> None:
    st.set_page_config(page_title="GridSight", page_icon="⚡", layout="wide", initial_sidebar_state="collapsed")
    theme.inject()
    # Streamlit otherwise deletes a page's widget values when another page is rendered.
    preferences = {"budget", "max_sites", "inv_types", "inv_method", "tariff", "ecost", "opex", "util", "disc", "horizon", "growth"}
    if st.session_state.get("nav") != "Investment":
        for key in list(st.session_state):
            if key in preferences or key.startswith(("capex_", "tariff_")):
                st.session_state[key] = st.session_state[key]
    ctx = load_ctx()
    page = _topbar(ctx)
    if notice := st.session_state.pop("run_notice", None):
        st.success(notice)
    banner = synthetic_banner(ctx)
    if banner:
        st.warning(banner)
    for error in ctx.load_errors:
        st.warning(error)
    try:
        PAGES[page].render(ctx)
    except Exception as exc:  # noqa: BLE001 - keep navigation and Run agent available after corrupt outputs
        st.error(f"Could not display {page}: {exc}. Check the output files or run the agent again.")


main()
