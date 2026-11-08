"""Map: where to build next. Demand heat, existing stations, transformer zones, ranked candidates, detail panel."""
from __future__ import annotations

import h3
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

from app import data
from app.theme import (
    COMPONENT_COLORS,
    COMPONENT_NAMES,
    DEMAND_RAMP,
    INK,
    SURFACE,
    esc,
    eur,
    hbars,
    label,
    md,
    pill,
    table,
)
from app.views import Ctx, cell_name, cell_sub, headroom_after, ranked_sites, site_status
from gridsight.planning.heuristic_demand import COMPETITION_PER_CHARGER, WEIGHTS

N_SHOWN = 8
BAND = [(15.0, [17, 99, 79], "ok"), (5.0, [181, 120, 10], "warn"), (-1e9, [194, 65, 12], "bad")]


def _band(pct: float):
    return next(b for b in BAND if pct >= b[0])


def _left(ctx: Ctx, types: list[str]) -> tuple[dict, str | None, bool]:
    with st.container(key="card_layers"):
        label("Layers")
        layers = {k: st.checkbox(n, value=True, key=f"layer_{k}") for k, n in (
            ("demand", "Site demand potential"), ("stations", "Existing stations"),
            ("candidates", "Ranked candidates"), ("zones", "Transformer zones"))}
    with st.container(key="card_filters"):
        label("Filters")
        ctype = st.selectbox("Charger type", ["All types", *types], key="map_ctype")
        feasible = st.checkbox("Hide sites without grid headroom", key="map_feasible")
    with st.container(key="card_legend"):
        label("Legend")
        ramp = "".join(f'<span style="background:rgb({r},{g},{b})"></span>' for r, g, b in DEMAND_RAMP)
        md(f'<div style="font-size:.8rem">Expected energy per H3 cell (kWh/yr)<div class="gs-legend">{ramp}</div>'
           '<div style="display:flex;justify-content:space-between;color:#6b7280">'
           '<span>Low</span><span>High</span></div>'
           '<div style="margin-top:10px">Transformer headroom at the base-load peak</div>'
           + "".join(f'<div><span style="color:rgb({c[0]},{c[1]},{c[2]})">&#9711;</span> {t}</div>'
                     for t, c in (("15% or more", BAND[0][1]), ("5 to 15%", BAND[1][1]),
                                  ("Under 5% or overloaded", BAND[2][1])))
           + '<div style="margin-top:8px">&#9679; Existing station</div>'
             '<div>&#9312; Candidate site, by rank</div></div>')
    with st.container(key="card_modelb"):
        label("Site demand · Model B")
        md(table(["", ""], [["Leave-one-city-out ρ", '<span class="mono" style="white-space:nowrap">n/a</span>'],
                            ["Cities with sessions", '<span class="mono">1</span>'],
                            ["Heuristic fallback", "<b>On</b>"]]).replace("<thead><tr><th></th><th></th></tr></thead>", ""))
        md('<div class="gs-sub" style="margin-top:6px">Only Palo Alto has both stations and sessions, so a learned '
           'model could not be validated on a second city. Demand is the transparent POI/road/population score '
           'anchored on real Palo Alto site energy. See <code>reports/</code>.</div>')
    return layers, (None if ctype == "All types" else ctype), feasible


def _sources(ctx: Ctx) -> dict:
    """transformer_id -> `osm` (real position) or `assumed`; empty for runs without the column."""
    if ctx.zones is None or "transformer_source" not in ctx.zones:
        return {}
    return ctx.zones.drop_duplicates("transformer_id").set_index("transformer_id").transformer_source.to_dict()


def _grid_caption(ctx: Ctx) -> str:
    src = _sources(ctx)
    if not src:
        return "Grid: ASSUMED transformers (pandapower), not PPC topology"
    n = sum(v == "osm" for v in src.values())
    return (f"Grid: {n} of {len(src)} transformer positions REAL (OpenStreetMap, ODbL, orange dots); the other "
            f"{len(src) - n} positions, all ratings, base-load profiles and the topology are ASSUMED (not PPC data)")


def _deck(ctx: Ctx, ranked: pd.DataFrame, layers: dict) -> pdk.Deck:
    lyr = []
    if layers["demand"] and ctx.cells is not None and not ctx.cells.empty:
        c = ctx.cells[["h3_id", "label_kwh"]].copy()
        q = c.label_kwh.rank(pct=True).fillna(0)
        c["color"] = [DEMAND_RAMP[min(int(v * 5), 4)] + [170] for v in q]
        c["kwh"] = c.label_kwh.round(0)
        c["tooltip_title"] = [esc(cell_name(cid, ctx.names)) for cid in c.h3_id]
        c["tooltip_detail"] = [esc((f"Estimated demand: {energy:,.0f} kWh/year" if pd.notna(energy)
                                    else "Demand estimate unavailable") + f" · H3 {cid}")
                               for cid, energy in zip(c.h3_id, c.label_kwh)]
        lyr.append(pdk.Layer("H3HexagonLayer", c, get_hexagon="h3_id", get_fill_color="color", stroked=True, extruded=False,
                             get_line_color=[255, 255, 255, 120], line_width_min_pixels=0.5, pickable=True))
    if layers["zones"] and ctx.zones is not None and not ctx.zones.empty and ctx.headroom is not None and not ctx.headroom.empty:
        z = ctx.headroom.copy()
        par = ctx.zones.assign(parent=ctx.zones.h3_id.map(lambda x: h3.cell_to_parent(x, 7)))
        z = z.merge(par.drop_duplicates("transformer_id")[["transformer_id", "parent"]], on="transformer_id")
        z["line"] = [_band(p)[1] + [230] for p in z.headroom_pct]
        src = _sources(ctx)
        z["text"] = [ctx.tid.get(t, t) for t in z.transformer_id]
        z["tooltip_title"] = [esc(f"Transformer {ctx.tid.get(t, t)}") for t in z.transformer_id]
        z["tooltip_detail"] = [esc(f"Headroom at base-load peak: {pct:+.0f}% · "
                                   f"Position: {'OpenStreetMap' if src.get(tid) == 'osm' else 'assumed'} · "
                                   "Rating and topology: assumed")
                               for tid, pct in zip(z.transformer_id, z.headroom_pct)]
        z[["lat", "lon"]] = [h3.cell_to_latlng(p) for p in z.parent]
        lyr.append(pdk.Layer("H3HexagonLayer", z, get_hexagon="parent", filled=False, stroked=True, extruded=False,
                             get_line_color="line", line_width_min_pixels=2, pickable=True))
        lyr.append(pdk.Layer("TextLayer", z, get_position="[lon, lat]", get_text="text", get_size=12,
                             get_color=[31, 41, 51], background=True, get_background_color=[255, 255, 255, 220],
                             font_family="'IBM Plex Mono, monospace'", font_weight=600, pickable=True))
    if layers["zones"] and ctx.zones is not None and "transformer_source" in ctx.zones:
        real = ctx.zones[ctx.zones.transformer_source == "osm"].drop_duplicates("transformer_id")
        if len(real):                                   # REAL positions (OpenStreetMap), drawn as orange dots
            real = real.assign(
                tooltip_title=[esc(f"Transformer {ctx.tid.get(t, t)}") for t in real.transformer_id],
                tooltip_detail="Position from OpenStreetMap · Rating and topology: assumed")
            lyr.append(pdk.Layer("ScatterplotLayer", real, get_position="[trafo_lon, trafo_lat]",
                                 get_fill_color=[217, 119, 6], get_radius=5, radius_units="'pixels'", pickable=True))
    if layers["stations"] and ctx.stations is not None:
        stations = ctx.stations.copy()
        stations["tooltip_title"] = [esc(f"Station {sid}") for sid in stations.station_id]
        stations["tooltip_detail"] = [esc(f"Recorded power: {row.max_power_kw:g} kW · {row.n_connectors} connectors"
                                          + (f" · Operator: {row.operator}" if pd.notna(row.operator) else ""))
                                      for row in stations.itertuples()]
        lyr.append(pdk.Layer("ScatterplotLayer", stations, get_position="[lon, lat]", get_fill_color=[23, 35, 45],
                             get_radius=3, radius_units="'pixels'", pickable=True))
    pts = data.with_positions(ranked.head(N_SHOWN))
    if layers["candidates"] and len(pts):
        pts["fill"] = [[23, 35, 45] if r == 1 else [255, 255, 255] for r in pts["rank"]]
        pts["ink"] = [[255, 255, 255] if r == 1 else [23, 35, 45] for r in pts["rank"]]
        pts["label"] = pts["rank"].astype(str)
        pts["tooltip_title"] = [esc(f"Candidate #{rank}: {cell_name(cid, ctx.names)}")
                                for rank, cid in zip(pts["rank"], pts.h3_id)]
        pts["tooltip_detail"] = [esc(f"{row.charger_type} · Score {row.score / 100:.2f} · {site_status(row)[0]}")
                                 for row in pts.itertuples()]
        lyr.append(pdk.Layer("ScatterplotLayer", pts, get_position="[lon, lat]", get_fill_color="fill",
                             get_line_color=[23, 35, 45], stroked=True, line_width_min_pixels=2,
                             get_radius=12, radius_units="'pixels'", pickable=True))
        lyr.append(pdk.Layer("TextLayer", pts, get_position="[lon, lat]", get_text="label", get_size=13,
                             get_color="ink", font_weight=700))
    if ctx.cells is not None and not ctx.cells.empty:
        ll = np.array([h3.cell_to_latlng(c) for c in ctx.cells.h3_id])
    else:
        ll = pts[["lat", "lon"]].to_numpy() if len(pts) else np.array([[44.4268, 26.1025]])
    view = pdk.ViewState(latitude=float(ll[:, 0].mean()), longitude=float(ll[:, 1].mean()), zoom=10.4)
    tip = {"html": "<b>{tooltip_title}</b><br/>{tooltip_detail}",
           "style": {"fontSize": "12px", "maxWidth": "280px", "backgroundColor": SURFACE, "color": INK}}
    return pdk.Deck(layers=lyr, initial_view_state=view, map_provider="carto", map_style="light", tooltip=tip)


def _nearest_km(ctx: Ctx, h3_id: str) -> float | None:
    if ctx.stations is None or ctx.stations.empty:
        return None
    lat, lon = h3.cell_to_latlng(h3_id)
    return float(data.haversine_km(lat, lon, ctx.stations.lat.to_numpy(), ctx.stations.lon.to_numpy()).min())


def _name_html(ctx: Ctx, h3_id: str) -> str:
    sub = cell_sub(h3_id, ctx.names)
    return f"<b>{esc(cell_name(h3_id, ctx.names))}</b>" + (f"<br><span class='gs-sub'>{esc(sub)}</span>" if sub else "")


def _ranked_table(ctx: Ctx, ranked: pd.DataFrame, selected: str | None) -> None:
    rows, hl = [], set()
    for i, r in enumerate(ranked.head(N_SHOWN).itertuples()):
        status, kind = site_status(r)
        tl, pct = headroom_after(r, ctx)
        trafo = f"{tl} · {pct:+.0f}% headroom" if tl else "n/a"
        rows.append([str(r.rank), _name_html(ctx, r.h3_id), f"{r.score / 100:.2f}", esc(r.charger_type),
                     esc(trafo), pill(status, kind)])
        if r.h3_id == selected:
            hl.add(i)
    with st.container(key="card_ranked"):
        md(table(["#", "Site", "Score", "Charger", "Transformer", "Status"], rows, highlight=hl, num_cols={2, 4}))


def _detail(ctx: Ctx, ranked: pd.DataFrame) -> str | None:
    if ranked.empty:
        return None
    opts = list(ranked.h3_id.head(N_SHOWN))
    rank_of = dict(zip(ranked.h3_id, ranked["rank"]))
    with st.container(key="card_detail"):
        cid = st.selectbox("Candidate", opts, key="cell", label_visibility="collapsed",
                           format_func=lambda c: f"#{rank_of[c]} · {cell_name(c, ctx.names)}"
                           + (f" ({cell_sub(c, ctx.names)})" if cell_sub(c, ctx.names) else ""))
        r = ranked[ranked.h3_id == cid].iloc[0]
        status, kind = site_status(r)
        lat, lon = h3.cell_to_latlng(cid)
        md(f'<div style="display:flex;justify-content:space-between"><p class="gs-label">Candidate #{r["rank"]}</p>'
           f'{pill(status, kind)}</div><div style="font-size:1.25rem;font-weight:700">{esc(cell_name(cid, ctx.names))}</div>'
           f'<div class="gs-sub mono">H3 r{h3.get_resolution(cid)} · {esc(cid)} · {lat:.4f}, {lon:.4f}</div>'
           f'<div style="margin:12px 0 4px"><span class="gs-big">{r.score / 100:.2f}</span> '
           f'<span style="color:#6b7280">composite score</span></div>')
        b = r.breakdown
        w = b.get("weights", {})
        md("".join(
            f'<div class="gs-bar"><span>{esc(COMPONENT_NAMES.get(k, k))} · weight {w.get(k, 0):.0%}</span>'
            f'<span class="val">{v:.2f}</span><div class="track"><div class="fill" style="width:{v * 100:.0f}%;'
            f'background:{COMPONENT_COLORS.get(k, "#64748b")}"></div></div></div>'
            for k, v in sorted(b["components"].items(), key=lambda kv: -w.get(kv[0], 0))))
        annual = float(b.get("annual_demand_kwh", 0.0))
        tl, pct = headroom_after(r, ctx)
        near = _nearest_km(ctx, cid)
        payback = "never" if pd.isna(r.payback_years) else f"{r.payback_years:.1f} years"
        facts = [("Charger plan", r.charger_type), ("Demand P50 (P10 to P90)",
                  f"{annual / 1000:.0f} MWh/yr ({0.8 * annual / 1000:.0f} to {1.25 * annual / 1000:.0f})"),
                 ("NPV, 10 years", eur(r.npv_eur)), ("Payback", payback),
                 ("Transformer headroom after", f"{tl} · {pct:+.0f}%" if tl else "n/a"),
                 ("Nearest existing station", f"{near:.1f} km" if near is not None else "n/a")]
        md('<div class="gs-facts">' + "".join(f'<div><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div></div>'
                                             for k, v in facts) + "</div>")
        md('<div class="gs-sub" style="margin-top:8px">P10/P90 are the heuristic\'s fixed band (x0.8 / x1.25), '
           "not a model interval.</div>")
        in_plan = (cid, r.charger_type) in data.planned_sites(ctx.out)
        if in_plan:
            st.success("Added to your investment plan.")
        if st.button("Add to plan", key="add_plan", type="primary", width="stretch", disabled=in_plan or not r.feasible):
            data.record_action(f"site:{cid}:{r.charger_type}", "add_to_plan", ctx.out)
            st.rerun()
        if st.button("Send to human review", key="send_review", width="stretch"):
            data.record_action(f"site:{cid}:{r.charger_type}", "send_to_review", ctx.out,
                               details={"confidence": float(r.confidence), "npv_eur": float(r.npv_eur),
                                        "score": float(r.score), "feasible": bool(r.feasible)})
            st.success(f"{cell_name(cid, ctx.names)} is in the Agent log review queue.")
    if ctx.cells is not None and cid in set(ctx.cells.h3_id):
        cell = ctx.cells[ctx.cells.h3_id == cid].iloc[0]
        vals = {"poi_retail": cell.poi_retail, "poi_office": cell.poi_office, "poi_restaurant": cell.poi_restaurant,
                "poi_parking": cell.poi_parking, "road_density": cell.road_density,
                "population_k": cell.population / 1000.0}
        names = {"poi_retail": "Retail POIs", "poi_office": "Office POIs", "poi_restaurant": "Restaurants",
                 "poi_parking": "Parking", "road_density": "Road density", "population_k": "Population"}
        contrib = sorted(((names[k], WEIGHTS[k] * float(v)) for k, v in vals.items()), key=lambda x: -x[1])
        comp = 1.0 / (1.0 + COMPETITION_PER_CHARGER * float(cell.existing_chargers))
        items = [(n, v, f"+{v:.0f}") for n, v in contrib if v > 0]
        if cell.existing_chargers:
            drop = -(1 - comp) * sum(v for _, v in contrib)
            items.append((f"Chargers in cell ({int(cell.existing_chargers)})", drop, f"{drop:.0f}"))
        with st.container(key="card_why"):
            md('<div style="font-weight:700">Why this demand estimate</div><div class="gs-sub" style="margin:2px 0 8px">'
               "Weighted contributions to the heuristic activity index (weights x cell values). The heuristic "
               "is the Model B fallback, so these are its exact terms, not SHAP values.</div>" + hbars(items))
    return cid


def _open_investment() -> None:
    st.session_state.nav = "Investment"


def render(ctx: Ctx) -> None:
    if ctx.sa is None:
        st.error(ctx.sa_error or "No site assessment found.")
        return
    if ctx.dropped_ids:
        st.warning(f"{len(ctx.dropped_ids)} site id(s) are not valid H3 cells and cannot be mapped: "
                   + ", ".join(ctx.dropped_ids[:5]))
    with st.container(key="map_layout"):
        left, mid, right = st.columns([1.05, 3.1, 1.5], gap="medium")
    with left:
        layers, ctype, feasible = _left(ctx, sorted(ctx.sa.charger_type.unique()))
    ranked = ranked_sites(ctx.sa, ctype, feasible)
    with right:
        selected = _detail(ctx, ranked)
    with mid:
        n_cells = len(ctx.cells) if ctx.cells is not None else ctx.sa.h3_id.nunique()
        md('<h2 style="margin:0">Where to build next</h2>')
        md(f'<div class="gs-sub" style="margin:4px 0 10px">{min(N_SHOWN, len(ranked))} ranked candidates across '
           f'{n_cells:,} H3 cells · grid checked with pandapower at the forecast peak</div>')
        st.button("Open investment plan", key="open_invest", type="primary", on_click=_open_investment)
        if ranked.empty:
            st.info("No sites match the filters.")
            return
        with st.container(key="card_map"):
            st.pydeck_chart(_deck(ctx, ranked, layers), height=520, width="stretch")
            md('<div class="gs-sub" style="margin-top:6px">Basemap © CARTO, © OpenStreetMap contributors · POIs and '
               f"stations: OpenStreetMap · {_grid_caption(ctx)}</div>")
        _ranked_table(ctx, ranked, selected)
