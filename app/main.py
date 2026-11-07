"""GridSight dashboard (Streamlit). Reads pipeline outputs only; `Run agent` re-runs `gridsight.run`.

    make app            # or: streamlit run app/main.py
Output directory: GRIDSIGHT_OUTPUT_DIR (default outputs/); site assessment: GRIDSIGHT_SITE_ASSESSMENT.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import theme  # noqa: E402
from app.views import investment_view, load_ctx, log_view, map_view, operations_view, synthetic_banner  # noqa: E402

PAGES = {"Map": map_view, "Investment": investment_view, "Operations": operations_view, "Agent log": log_view}
REAL_DATA = Path("data/processed")


def _run_agent(ctx) -> None:
    from gridsight.run import run

    meta = ctx.run_meta
    real = REAL_DATA.joinpath("palo_alto", "site_hourly.parquet").exists()
    with st.spinner("Running the agent: perceive, estimate, operate, plan, log, act (about a minute on real data)"):
        r = run(meta.get("city", "bucharest"), meta.get("date", "2025-06-12"), ctx.out,
                data_dir=REAL_DATA if real else None)
    st.cache_data.clear()
    st.toast(f"Run finished: {r['n_alerts']} alerts, {r['review_entries']} items for review")


def _topbar(ctx) -> str:
    meta = ctx.run_meta
    badge = ("Real sessions (Palo Alto, transplanted) · grid: OSM positions, assumed ratings" if ctx.real else "Synthetic data · demo")
    with st.container(key="topbar"):
        c1, c2, c3, c4 = st.columns([1.1, 3.3, 3.6, 1.0], vertical_alignment="center")
        c1.markdown(f'<div class="gs-brand">{theme.LOGO}GridSight</div>', unsafe_allow_html=True)
        with c2:
            page = st.radio("Page", list(PAGES), horizontal=True, key="nav", label_visibility="collapsed")
        c3.markdown(f'<div class="gs-chips"><span class="gs-chip">City: {theme.esc(meta.get("city", "bucharest").title())}'
                    f'</span><span class="gs-chip mono">{theme.esc(meta.get("date", "2025-06-12"))}</span>'
                    f'<span class="gs-chip warn">{theme.esc(badge)}</span></div>', unsafe_allow_html=True)
        with c4:
            if st.button("Run agent", key="run_agent", width="stretch"):
                _run_agent(ctx)
                st.rerun()
    return page


def main() -> None:
    st.set_page_config(page_title="GridSight", page_icon="⚡", layout="wide", initial_sidebar_state="collapsed")
    theme.inject()
    ctx = load_ctx()
    page = _topbar(ctx)
    banner = synthetic_banner(ctx)
    if banner:
        st.warning(banner)
    PAGES[page].render(ctx)


main()
