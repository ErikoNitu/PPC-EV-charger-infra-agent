"""Operations: learned charging previews and LP controller vs uncontrolled charging."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from app import charts, data
from app.theme import esc, kpi_row, md, pill
from app.views import Ctx, price_source_label
from app.views.world_model_view import render as render_world_model
from gridsight.explain.constraints import explain_constraint

CTRL = {"LP controller": "lp", "Uncontrolled": "uncontrolled"}
KPI_ROW = {"lp": "lp_p90", "uncontrolled": "uncontrolled"}


def _windows(sched: pd.DataFrame, constraint: str) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    """Contiguous 15-min windows where at least one charger is limited by `constraint` (start, end, steps)."""
    steps = sorted(sched.loc[sched.binding_constraint == constraint, "ts"].unique())
    out, start, prev, n = [], None, None, 0
    for t in steps:
        t = pd.Timestamp(t)
        if prev is not None and t - prev == pd.Timedelta(minutes=15):
            prev, n = t, n + 1
            continue
        if start is not None:
            out.append((start, prev + pd.Timedelta(minutes=15), n))
        start, prev, n = t, t, 1
    if start is not None:
        out.append((start, prev + pd.Timedelta(minutes=15), n))
    return out


def _why(sched: pd.DataFrame, ts: pd.DataFrame, meta: dict, controller: str = "lp") -> str:
    if controller == "uncontrolled":
        return ('<div class="gs-why"><div class="d">Uncontrolled charging starts when each vehicle connects, '
                'at its charger limit until its energy is delivered or it departs. It ignores prices and '
                'transformer headroom.</div></div>')
    cards = []
    tags = {"transformer": ("BINDING", "bad", "Limited by transformer headroom"),
            "price": ("DEFERRED", "info", "Charging moved to cheaper steps"),
            "departure": ("UNMET", "warn", "Vehicle leaves before it is full")}
    for c, (tag, kind, title) in tags.items():
        for a, b, n in _windows(sched, c)[:3]:
            extra = ""
            if c == "price":
                p = ts[(ts.ts >= a) & (ts.ts < b)].price_eur_mwh.mean()
                extra = f" Price in the window averages {p:.0f} €/MWh."
            if c == "transformer":
                cap = ts[(ts.ts >= a) & (ts.ts < b)].cap_kw.min()
                extra = f" Hub cap from headroom falls to {cap:.0f} kW."
            cards.append(f'<div class="gs-why"><div class="w"><span>{a:%H:%M} to {b:%H:%M} UTC</span>{pill(tag, kind)}'
                         f'</div><div class="ti">{esc(title)}</div><div class="d">{esc(explain_constraint(c))}{esc(extra)}'
                         "</div></div>")
    surplus = ts[ts.pv_kw > ts.lp_kw + 1e-6]
    if len(surplus) and ts.pv_kw.max() > 0:
        a, b = surplus.ts.min(), surplus.ts.max() + pd.Timedelta(minutes=15)
        share = (ts.lp_kw.clip(upper=ts.pv_kw).sum() / max(ts.lp_kw.sum(), 1e-9))
        cards.append(f'<div class="gs-why"><div class="w"><span>{a:%H:%M} to {b:%H:%M} UTC</span>{pill("PV", "ok")}</div>'
                     f'<div class="ti">PV covers part of the charging</div><div class="d">{share:.0%} of the LP\'s '
                     f'hub energy falls within the {meta.get("pv_kwp", 0):.0f} kWp PV output. The LP has no PV term; '
                     "it optimises price under the grid cap.</div></div>")
    if not cards:
        cards.append('<div class="gs-why"><div class="d">No constraint bound: every charger ran at its own limit.</div></div>')
    return "".join(cards)


def _fallback(ctx: Ctx) -> None:
    """Synthetic demo outputs (no ops_* files): schedule, binding constraints and grid tables only."""
    st.info("This output directory has no hub simulation (ops_timeseries.csv). Run the real-data pipeline "
            "(`make data FETCH=1`, `make run`) for the full Operations view. Showing the schedule as written.")

    def problem(exc: Exception) -> None:
        if isinstance(exc, FileNotFoundError):
            st.info(str(exc))
        else:
            st.error(f"Could not load {ctx.out}: {exc}")
    try:
        sched = data.load_schedule(ctx.out)
    except Exception as exc:  # noqa: BLE001 - missing files and contract problems both become messages
        problem(exc)
        sched = None
    if sched is not None and len(sched):
        kpi_row([("Schedule steps", str(len(sched)), ""), ("Peak commanded power", f"{sched.power_kw.max():.1f} kW", ""),
                 ("Chargers", str(sched.groupby(["hub_id", "charger_id"]).ngroups), "")])
        st.dataframe(sched, hide_index=True, width="stretch")
        bc = sched.binding_constraint.value_counts().rename_axis("binding_constraint").reset_index(name="steps")
        st.dataframe(bc, hide_index=True, width="stretch")
        _export(sched)
    try:
        grid = data.load_grid_check(ctx.out)
    except Exception as exc:  # noqa: BLE001
        problem(exc)
        return
    if len(grid):
        if grid.overload.any():
            st.error("Overload in at least one step: loading is above the rated limit.")
        if grid.voltage_violation.any():
            st.error("Voltage violation in at least one step.")
        st.dataframe(grid.groupby("transformer_id").agg(
            peak_loading_pct=("loading_pct", "max"), min_headroom_kw=("headroom_kw", "min"),
            overload_steps=("overload", "sum"), voltage_violation_steps=("voltage_violation", "sum")).reset_index(),
            hide_index=True, width="stretch")


def render(ctx: Ctx) -> None:
    render_world_model(ctx)
    ts = data.read_table("ops_timeseries.csv", ctx.out)
    meta = data.read_json("ops_meta.json", ctx.out, None)
    kp = data.read_table("ops_kpis.csv", ctx.out, ts_cols=())
    if ts is None or meta is None or kp is None:
        md('<h2 style="margin:0 0 8px">Smart charging · session replay</h2>')
        _fallback(ctx)
        return
    kp = kp.set_index("controller")
    sessions = data.read_table("ops_sessions.csv", ctx.out, ts_cols=("connect_ts", "disconnect_ts"))
    tl = ctx.tid.get(meta["transformer_id"], meta["transformer_id"])

    h1, h2 = st.columns([3, 1.3])
    with h1:
        md('<h2 style="margin:0">Smart charging · session replay</h2>')
        replay_h = (ts.ts.max() - ts.ts.min()).total_seconds() / 3600 + 0.25
        st.caption(f"24 h of arrivals replayed through departure. Schedules and KPIs cover the full {replay_h:g} h replay, "
                   "including overnight departures.")
        chips = [f"Hub {meta['hub_id']} (replayed in Bucharest)", f"{meta['n_chargers']}× AC {meta['charger_kw']:g} kW",
                 f"PV {meta['pv_kwp']:g} kWp", f"Transformer {tl} · {meta['rated_kva']:.0f} kVA (synthetic"
                 + (f", demo-sized: zone rule {meta['catalog_kva']:.0f} kVA)" if meta.get("rating_synthetic_demo") else ")"),
                 "Battery: off (P2)"]
        md('<div style="display:flex;gap:6px;flex-wrap:wrap;margin:8px 0 10px">' +
           "".join(f'<span class="gs-pill muted" style="font-weight:500">{esc(c)}</span>' for c in chips) + "</div>")
    with h2:
        ctrl = CTRL[st.radio("Controller", list(CTRL), horizontal=True, key="ops_ctrl", label_visibility="collapsed")]
    schedule_name = "schedule.csv" if ctrl == "lp" else "schedule_uncontrolled.csv"
    sched = None
    try:
        sched = data.load_schedule(ctx.out, schedule_name)
    except FileNotFoundError:
        st.info(f"{schedule_name} is missing. Run the agent to generate this controller's timeline and export.")

    alerts = data.read_json("alerts.json", ctx.out, []) or []
    avoided = [a["message"] for a in alerts if a["message"].startswith("transformer_overload_avoided")]
    unc_peak, lp_peak = ts.loading_uncontrolled_pct.max(), ts.loading_lp_pct.max()
    if lp_peak > 100:
        md(f'<div class="gs-banner bad"><b>Overload remains on {esc(tl)}.</b> '
           f'The LP schedule peaks at {lp_peak:.0f}% of rating; uncontrolled peaks at {unc_peak:.0f}%. '
           'Review transformer capacity and base load.</div>')
    elif unc_peak > 100:
        md(f'<div class="gs-banner ok"><b>Overload avoided on {esc(tl)}.</b> '
           f'Uncontrolled charging peaks at {unc_peak:.0f}% of rating; the LP peaks at {lp_peak:.0f}%.</div>')
    elif avoided:
        md(f'<div class="gs-banner ok">⚠ <b>Overload avoided on {esc(tl)}</b> &nbsp; {esc(avoided[0].split(": ", 1)[1])}</div>')
    else:
        md(f'<div class="gs-banner ok"><b>No overload on {esc(tl)} today.</b> &nbsp;Uncontrolled charging peaks at '
           f'{unc_peak:.0f}% and the LP schedule at {lp_peak:.0f}% of the transformer rating.</div>')

    k, o = kp.loc[KPI_ROW[ctrl]], kp.loc[KPI_ROW["lp" if ctrl == "uncontrolled" else "uncontrolled"]]
    req = float(sessions.kwh_requested.sum(min_count=1)) if sessions is not None else float("nan")
    met_share = k.requests_fully_met_share
    if sessions is None:
        target_count = "Session details unavailable"
    elif sessions.empty:
        target_count = "No sessions in replay"
        met_share = float("nan")
    else:
        known = sessions.kwh_requested.dropna()
        positive_targets = int(known.gt(0).sum())
        if known.empty:
            target_count = "Replay targets unavailable"
            met_share = float("nan")
        elif not positive_targets:
            target_count = "No positive replay targets"
            met_share = float("nan")
        else:
            target_count = (f"{round(met_share * positive_targets)} of {positive_targets} sessions with positive targets"
                            if pd.notna(met_share) else f"{positive_targets} sessions with positive targets")
    energy_target = f"of {req / 1000:.2f} MWh replay target" if pd.notna(req) else "Replay targets unavailable"
    pv_kwh = float(ts.pv_kw.sum() * 0.25)
    st.caption("Session energy targets replay historical delivered energy as a proxy for charging need. "
               "Actual driver requests are unavailable for this replay.")
    kpi_row([
        ("Energy delivered", f"{k.energy_delivered_kwh / 1000:.2f} MWh", energy_target),
        ("Replay targets fully met", f"{met_share:.0%}" if pd.notna(met_share) else "n/a", target_count),
        ("Energy cost", f"€{k.energy_cost_eur:.2f}", f"{k.energy_cost_eur - o.energy_cost_eur:+.2f} vs {'uncontrolled' if ctrl == 'lp' else 'LP'}",
         "good" if k.energy_cost_eur <= o.energy_cost_eur else ""),
        ("Peak hub demand", f"{k.peak_demand_kw:.0f} kW", f"min hub cap {ts.cap_kw.min():.0f} kW"),
        ("PV self-consumption", f"{k.pv_self_consumption_share:.0%}" if k.pv_self_consumption_share == k.pv_self_consumption_share else "n/a",
         f"of {pv_kwh / 1000:.2f} MWh PV"),
        ("Transformer overload", f"{k.transformer_overload_hours:.1f} h", f"{tl} above 100%",
         "good" if k.transformer_overload_hours == 0 else "bad"),
        ("Voltage violations", f"{k.voltage_violation_hours:.1f} h", "outside ±5%",
         "good" if k.voltage_violation_hours == 0 else "bad"),
    ])
    st.write("")
    with st.container(key="operations_layout"):
        left, right = st.columns([2.6, 1.1], gap="medium")
    with left:
        with st.container(key="card_power"):
            md("<b>Hub power, kW</b> <span class='gs-sub'>UTC</span>")
            st.altair_chart(charts.hub_power(ts, ctrl), width="stretch", theme=None)
            md(f"<b>Transformer {esc(tl)} loading, %</b> <span class='gs-sub'>UTC</span>")
            st.altair_chart(charts.transformer_loading(ts, ctrl), width="stretch", theme=None)
            md(f'<span class="gs-sub">{esc(price_source_label(ctx))}: <span style="color:#c9d8f3">■</span> under 80 '
               '<span style="color:#86a8e6">■</span> 80 to 140 <span style="color:#2f5fc4">■</span> over 140 €/MWh</span>')
            st.altair_chart(charts.price_strip(ts), width="stretch", height=70, theme=None)
        if sched is not None and sessions is not None and len(sessions):
            with st.container(key="card_gantt"):
                md("<b>Per-charger schedule · replayed Palo Alto sessions</b> "
                   '<span class="gs-sub">grey = plugged in, red outline = replay target unmet at departure</span>')
                st.altair_chart(charts.gantt(sessions, sched, float(meta["charger_kw"]),
                                            (ts.ts.min(), ts.ts.max() + pd.Timedelta(minutes=15)), ctrl),
                                width="stretch", theme=None)
    with right:
        with st.container(key="card_whyschedule"):
            if sched is not None:
                md("<b>Why this schedule</b>" + _why(sched, ts, meta, ctrl))
        fc = data.read_table("forecast.csv", ctx.out)
        if fc is not None:
            f = fc[fc.entity_id == meta["hub_id"]]
            if len(f):
                peak = f.loc[f.p50.idxmax()]
                rows = [("Energy, 24 h (kWh)", f.p10.sum(), f.p50.sum(), f.p90.sum()),
                        (f"Peak hour {peak.ts:%H:%M} (kWh)", peak.p10, peak.p50, peak.p90)]
                actual = req if pd.notna(req) else None
                body = "".join(f"<tr><td>{esc(a)}</td><td class='num'>{b:.0f}</td><td class='num'><b>{c:.0f}</b></td>"
                               f"<td class='num'>{d:.0f}</td></tr>" for a, b, c, d in rows)
                with st.container(key="card_forecast"):
                    md('<b>Forecast used · Model A</b><table class="gs-table"><thead><tr><th></th><th>P10</th>'
                       f"<th>P50</th><th>P90</th></tr></thead><tbody>{body}</tbody></table>"
                       f'<div class="gs-sub" style="margin-top:8px">Model {esc(f.model_version.iloc[0])}. The P90 is the '
                       "reserve the LP keeps for arrivals it cannot see yet."
                       + (f" Historical delivered-energy target: {actual:.0f} kWh." if actual is not None else "") + "</div>")
        if sched is not None:
            _export(sched, schedule_name)


def _export(sched: pd.DataFrame, filename: str = "schedule.csv") -> None:
    with st.container(key="card_export"):
        md("<b>Export schedule</b><div class='gs-sub' style='margin:4px 0 8px'>Power limits per charger, "
           "ready for a charge-point management system. Not sent to hardware.</div>")
        c1, c2 = st.columns(2)
        c1.download_button("Download CSV", sched.to_csv(index=False), filename, "text/csv",
                           type="primary", key="dl_csv")
        prof = {c: [{"ts": t.isoformat(), "power_kw": round(p, 3)} for t, p in zip(g.ts, g.power_kw)]
                for c, g in sched.groupby("charger_id")}
        c2.download_button("JSON profile", json.dumps(prof, indent=1), "schedule_profile.json", "application/json",
                           key="dl_json")
