"""Investment plan: re-solve the portfolio (ILP vs greedy) live under the chosen budget and assumptions."""
from __future__ import annotations

import copy
import json
from itertools import combinations

import h3
import pandas as pd
import streamlit as st

from app import data
from app.theme import COMPONENT_COLORS, COMPONENT_NAMES, esc, eur, kpi_row, md, pill, stack, table
from app.views import Ctx, cell_name, cell_sub, headroom_after, price_source_label
from gridsight.contracts.config import load_config
from gridsight.planning import finance
from gridsight.planning.portfolio import greedy_select, ilp_select, planning_param
from gridsight.planning.site_scoring import rescore_financials

N_TABLE = 12


def _seed_preference(key: str, default) -> None:
    """Initialize once; the widget receives its value through Session State."""
    if key not in st.session_state or st.session_state[key] is None:
        st.session_state[key] = default


def _number_input(label: str, *, key: str, default: int | float, **kwargs) -> int | float:
    _seed_preference(key, default)
    # The intrinsic value='min' default keeps the widget mandatory and avoids
    # competing with the value explicitly synchronized through Session State.
    return st.number_input(label, key=key, **kwargs)


def _assumptions(cfg: dict, price_mean: float | None, price_source: str) -> dict:
    fin = copy.deepcopy(cfg["financial"])
    with st.container(key="card_assumptions"):
        md('<div style="display:flex;justify-content:space-between"><b>Assumptions</b>'
           '<span class="gs-sub" style="margin:0">editable · feeds NPV</span></div>')
        for t in fin["charger_types"]:
            fin["charger_types"][t]["capex_eur"] = _number_input(
                f"Capex, {t} (€/charger)", min_value=0.0, step=500.0, key=f"capex_{t}", format="%.0f",
                default=float(fin["charger_types"][t]["capex_eur"]))
        fin["tariff_eur_per_kwh"] = _number_input("Default charging tariff (€/kWh)", min_value=0.0, step=0.01,
                                                  default=float(fin["tariff_eur_per_kwh"]), key="tariff")
        for t, charger in fin["charger_types"].items():
            if "tariff_eur_per_kwh" in charger:
                charger["tariff_eur_per_kwh"] = _number_input(
                    f"Charging tariff, {t} (€/kWh)", min_value=0.0, step=0.01, key=f"tariff_{t}",
                    default=float(charger["tariff_eur_per_kwh"]),
                    help="Overrides the default tariff for this charger type.")
        help_ = (f"{price_source} mean on the run day: {price_mean:.0f} €/MWh (wholesale only)"
                 if price_mean is not None else None)
        fin["energy_cost_eur_per_kwh"] = _number_input(
            "Energy cost incl. network (€/kWh)", min_value=0.0, step=0.01, key="ecost", help=help_,
            default=finance.assumption(fin, "energy_cost_eur_per_kwh"))
        fin["opex_fraction_of_capex"] = _number_input(
            "O&M (% capex/yr)", min_value=0.0, step=0.5, key="opex",
            default=100 * finance.assumption(fin, "opex_fraction_of_capex")) / 100
        fin["max_utilisation"] = _number_input("Max utilisation (% of year at rated power)", min_value=1.0,
                                                 max_value=100.0, step=1.0, key="util",
                                                 default=100 * finance.assumption(fin, "max_utilisation")) / 100
        fin["discount_rate"] = _number_input("Discount rate (%)", min_value=0.0, step=0.5, key="disc",
                                             default=100 * float(fin["discount_rate"])) / 100
        fin["horizon_years"] = _number_input("Horizon (years)", min_value=1, max_value=30, step=1, key="horizon",
                                             default=int(fin["horizon_years"]))
        fin["ev_growth_multiplier_per_year"] = _number_input(
            "EV adoption multiplier (×/year, scenario)", min_value=0.5, max_value=2.0, step=0.05, key="growth",
            default=float(fin["ev_growth_multiplier_per_year"]))
        md('<div class="gs-sub" style="margin-top:4px">EV adoption is a scenario multiplier, not a model output. '
           "Defaults come from <code>configs/default.yaml</code> and <code>planning/finance.py</code>.</div>")
    return fin


def _min_spacing_km(sel: pd.DataFrame) -> float | None:
    pts = [h3.cell_to_latlng(c) for c in sel.h3_id]
    if len(pts) < 2:
        return None
    return min(float(data.haversine_km(a[0], a[1], b[0], b[1])) for a, b in combinations(pts, 2))


def _why(ilp: pd.DataFrame, greedy: pd.DataFrame, sa: pd.DataFrame, names: dict | None = None) -> list[str]:
    key = lambda df: set(zip(df.h3_id, df.charger_type))  # noqa: E731
    out = []
    for h, t in sorted(key(greedy) - key(ilp)):
        r = sa[(sa.h3_id == h) & (sa.charger_type == t)].iloc[0]
        out.append(f"Drops {cell_name(h, names)} {t} (NPV {eur(r.npv_eur)}): a different combination gives more total NPV "
                   "within the budget, spacing and transformer limits.")
    for h, t in sorted(key(ilp) - key(greedy)):
        r = sa[(sa.h3_id == h) & (sa.charger_type == t)].iloc[0]
        out.append(f"Adds {cell_name(h, names)} {t}: NPV {eur(r.npv_eur)}, score {r.score / 100:.2f}.")
    d = ilp.npv_eur.sum() - greedy.npv_eur.sum()
    out.append(f"Net effect: {eur(d)} total NPV versus greedy top-N." if out else
               "The integer program picks the same sites as greedy top-N under these settings.")
    return out


def render(ctx: Ctx) -> None:
    if ctx.sa is None:
        st.error(ctx.sa_error or "No site assessment found.")
        return
    cfg = copy.deepcopy(load_config())
    spacing = planning_param(cfg, "min_site_distance_m")
    budget_default = int(planning_param(cfg, "budget_eur"))
    sites_default = int(planning_param(cfg, "max_sites"))
    head_l, head_r = st.columns([3, 1.4])
    with head_l:
        md('<h2 style="margin:0">Investment plan</h2>')
        md(f'<div class="gs-sub" style="margin:4px 0 12px">Pick up to N hubs under a budget, a minimum spacing of '
           f'{spacing / 1000:.1f} km and per-transformer capacity</div>')
    with head_r:
        _seed_preference("inv_method", "Portfolio (integer program)")
        method = st.radio("Method", ["Portfolio (integer program)", "Greedy top-N"], horizontal=True,
                          key="inv_method", label_visibility="collapsed")
    types = sorted(ctx.sa.charger_type.unique())
    with st.container(key="card_controls"):
        c1, c2, c3 = st.columns([3, 1, 2.2])
        _seed_preference("budget", budget_default)
        _seed_preference("max_sites", sites_default)
        _seed_preference("inv_types", types)
        budget = c1.slider("Budget (€)", 10_000, 1_000_000, step=5_000, key="budget",
                           format="€%d")
        n_sites = c2.selectbox("Max sites", list(range(1, 11)), key="max_sites")
        chosen = c3.multiselect("Charger", types, key="inv_types")

    with st.container(key="investment_layout"):
        main_col, side = st.columns([3, 1.25], gap="medium")
    ts = data.read_table("ops_timeseries.csv", ctx.out)
    price_mean = float(ts.price_eur_mwh.mean()) if ts is not None and "price_eur_mwh" in ts else None
    with side:
        fin = _assumptions(cfg, price_mean, price_source_label(ctx))
    cfg["financial"] = fin
    sa = rescore_financials(ctx.sa, fin)
    pool = sa[sa.charger_type.isin(chosen)] if chosen else sa.iloc[0:0]
    tof = dict(zip(ctx.zones.h3_id, ctx.zones.transformer_id)) if ctx.zones is not None else None
    required = data.planned_sites(ctx.out)
    with main_col:
        if required:
            st.markdown("**Added from map** — these sites are included when the plan satisfies all constraints.")
            for cid, ctype in required:
                label_col, remove_col = st.columns([4, 1])
                label_col.write(f"{cell_name(cid, ctx.names)} · {cid} · {ctype}")
                if remove_col.button("Remove", key=f"remove_plan_{cid}"):
                    data.record_action(f"site:{cid}:{ctype}", "remove_from_plan", ctx.out)
                    st.rerun()
    try:
        ilp = ilp_select(pool, float(budget), int(n_sites), tof, cfg, required=required)
        greedy = greedy_select(pool, float(budget), int(n_sites), tof, cfg, required=required)
    except ValueError as exc:
        main_col.error(str(exc))
        return
    sel = ilp if method.startswith("Portfolio") else greedy
    other = greedy if sel is ilp else ilp
    capex = lambda df: sum(fin["charger_types"][t]["capex_eur"] for t in df.charger_type)  # noqa: E731

    with main_col:
        spacing_km = _min_spacing_km(sel)
        over = 0
        if len(sel):
            heads = [json.loads(b).get("min_headroom_kw", 0.0) for b in sel.score_breakdown]
            over = int(sum(h < 0 for h in heads) + (~sel.feasible).sum())
        kpi_row([
            ("Total NPV, 10 y" if fin["horizon_years"] == 10 else f"Total NPV, {fin['horizon_years']} y",
             eur(sel.npv_eur.sum()), f"{eur(sel.npv_eur.sum() - other.npv_eur.sum())} vs "
             f"{'greedy' if sel is ilp else 'integer program'}", "good"),
            ("Capex used", eur(capex(sel)), f"of {eur(budget)} budget"),
            ("Sites selected", str(len(sel)), f"max {n_sites}"),
            ("Transformers over limit", str(over), "all within 100% at the forecast peak" if not over else "check grid"),
            ("Min spacing", f"{spacing_km:.1f} km" if spacing_km is not None else "n/a",
             f"constraint ≥ {spacing / 1000:.1f} km"),
        ])
        st.write("")
        best = (pool.sort_values(["feasible", "score"], ascending=[False, False]).drop_duplicates("h3_id")
                .sort_values("score", ascending=False).head(N_TABLE))
        best = pd.concat([best, sel[~sel.h3_id.isin(best.h3_id)]], ignore_index=True)
        chosen_rows = sel.set_index("h3_id")
        rows, hl = [], set()
        for i, r in enumerate(best.itertuples()):
            if r.h3_id in chosen_rows.index:                      # show the type the plan picked
                r = sa[(sa.h3_id == r.h3_id) & (sa.charger_type == chosen_rows.loc[r.h3_id, "charger_type"])].iloc[0]
                hl.add(i)
            b = json.loads(r.score_breakdown)
            w = b.get("weights", {})
            parts = [(w.get(k, 0) * b["components"].get(k, 0.0), COMPONENT_COLORS[k])
                     for k in ("demand", "competition", "grid", "financial", "access")]
            rr = r.copy() if isinstance(r, pd.Series) else pd.Series(r._asdict())
            rr["breakdown"] = b
            tl, pct = headroom_after(rr, ctx)
            if not r.feasible:
                grid = pill(f"{tl or ''} over limit at peak".strip(), "bad")
            elif pct is not None:
                grid = pill(f"{pct:+.0f}% headroom", "ok" if pct >= 15 else "warn")
            else:
                grid = pill("n/a", "muted")
            pay = "never" if pd.isna(r.payback_years) else f"{r.payback_years:.1f} y"
            rows.append(["✓" if i in hl else "", f"<b>{esc(cell_name(r.h3_id, ctx.names))}</b><br><span class='gs-sub'>"
                         f"{esc(cell_sub(r.h3_id, ctx.names) + ' · ' if cell_sub(r.h3_id, ctx.names) else '')}"
                         f"{esc(r.charger_type)}{' · ' + esc(tl) if tl else ''}</span>",
                         f"<div style='display:flex;gap:8px;align-items:center'>{stack(parts)}"
                         f"<span class='mono'>{r.score / 100:.2f}</span></div>",
                         f"{b['annual_demand_kwh'] / 1000:.0f} MWh/yr",
                         eur(fin["charger_types"][r.charger_type]["capex_eur"]), eur(r.npv_eur), pay, grid])
        legend = " ".join(f'<span style="color:{COMPONENT_COLORS[k]}">■</span> {COMPONENT_NAMES[k]}'
                          for k in ("demand", "competition", "grid", "financial", "access"))
        with st.container(key="card_candidates"):
            md(f'<div style="display:flex;justify-content:space-between;margin-bottom:6px"><b>Ranked candidates</b>'
               f'<span style="font-size:.8rem">{legend}</span></div>'
               + table(["In plan", "Site", "Score breakdown", "Demand P50", "Capex", "NPV", "Payback", "Grid"],
                       rows, highlight=hl, num_cols={3, 4, 5, 6}))
        b1, b2, _ = st.columns([1.2, 1.2, 3])
        b1.download_button("Export investment report", _report(ctx, sel, cfg, method, budget, n_sites),
                           "investment_report.md", "text/markdown", type="primary", key="dl_report")
        b2.download_button("Map layer (GeoJSON)", _geojson(sel), "portfolio.geojson", "application/geo+json",
                           key="dl_geojson")
    with side:
        with st.container(key="card_whygreedy"):
            md("<b>Why the portfolio differs from greedy</b>")
            md("".join(f'<div class="gs-why"><div class="d">{esc(t)}</div></div>' for t in _why(ilp, greedy, sa, ctx.names)))


def _geojson(sel: pd.DataFrame) -> str:
    feats = []
    for r in sel.itertuples():
        ring = [[lng, lat] for lat, lng in h3.cell_to_boundary(r.h3_id)]
        feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring + ring[:1]]},
                      "properties": {"h3_id": r.h3_id, "charger_type": r.charger_type, "score": round(r.score, 2),
                                     "npv_eur": round(r.npv_eur, 0)}})
    return json.dumps({"type": "FeatureCollection", "features": feats})


def _report(ctx: Ctx, sel: pd.DataFrame, cfg: dict, method: str, budget: float, n_sites: int) -> str:
    """Export the displayed scenario, including the edited assumptions and selected solver."""
    fin = cfg["financial"]
    capex = sum(fin["charger_types"][t]["capex_eur"] for t in sel.charger_type)
    lines = [f"# GridSight investment plan: {ctx.run_meta.get('city', 'bucharest')}", "",
             f"Run date: {ctx.run_meta.get('date', 'unknown')}; {'real' if ctx.real else 'SYNTHETIC'} inputs.",
             f"Method: {method}; budget EUR {budget:,.0f}; max {n_sites} sites.",
             f"Selected: {len(sel)} sites; capex EUR {capex:,.0f}; total NPV EUR {sel.npv_eur.sum():,.0f}.", "",
             "| Site | Charger | NPV (EUR) | Payback (years) | Confidence |",
             "|---|---|---:|---:|---:|"]
    for r in sel.itertuples():
        name = cell_name(r.h3_id, ctx.names).replace("|", "\\|").replace("\n", " ")
        payback = "never" if pd.isna(r.payback_years) else f"{r.payback_years:.1f}"
        lines.append(f"| {name} ({r.h3_id}) | {r.charger_type} | {r.npv_eur:,.0f} | {payback} | {r.confidence:.2f} |")
    lines += ["", "## Financial assumptions", "", "```json", json.dumps(fin, indent=2), "```", "",
              "## Planning assumptions", "", f"Minimum spacing: {planning_param(cfg, 'min_site_distance_m'):g} m.",
              "One charger type per cell; shared transformer headroom limits apply.", "",
              "## Limitations", "", "Site demand is a heuristic. Transformer ratings, base-load profiles and topology "
              "are assumed. This is an investment scenario, not a construction approval.", ""]
    return "\n".join(lines)
