"""Agent log: run stages, alerts, human-review queue, input validation, decision records and their explanations."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app import data
from app.theme import esc, hbars, md, pill, table
from app.views import Ctx
from gridsight.contracts.config import load_config

N_ALERTS, N_QUEUE = 5, 4
LEVEL = {"critical": "CRITICAL", "warning": "WARNING", "info": "INFO"}


def _conf(c: float) -> str:
    return pill("High", "ok") if c >= 0.7 else (pill("Medium", "info") if c >= 0.5 else pill("Low", "warn"))


def _header(meta: dict, n_queue: int) -> None:
    started = pd.Timestamp(meta["started"]) if meta.get("started") else None
    finished = pd.Timestamp(meta["finished"]) if meta.get("finished") else None
    status = (pill("Degraded run", "bad") if meta.get("degraded") else
              pill(f"Completed · {n_queue} waiting for review", "warn") if n_queue else pill("Completed", "ok"))
    run_id = f"{meta.get('date', '')}-{started:%H%M}" if started is not None else meta.get("date", "")
    with st.container(key="card_runheader"):
        c1, c2 = st.columns([3, 1.2])
        c1.markdown(f'<div style="display:flex;gap:10px;align-items:center"><span style="font-size:1.35rem;'
                    f'font-weight:700">Run {esc(run_id)}</span>{status}</div>'
                    f'<div style="margin:8px 0"><span class="gs-code">{esc(meta.get("command", ""))}</span></div>'
                    f'<div class="gs-sub mono" style="margin:0">'
                    + (f"Started {started:%H:%M:%S} · " if started is not None else "")
                    + (f"finished {finished:%H:%M:%S} UTC · " if finished is not None else "")
                    + f'{meta.get("seconds_total", 0):.0f} s · seed {meta.get("seed", "")} · '
                      f'{"real data" if meta.get("mode") == "real" else "synthetic data"}</div>', unsafe_allow_html=True)
        c2.markdown('<div class="gs-kpi"><b>Stress test</b><div class="s">Inject bad or missing data and watch the '
                    'agent fall back: <code>make stress</code> (10 scenarios, '
                    '<code>docs/stress_scenarios.md</code>).</div></div>', unsafe_allow_html=True)


def _stages(meta: dict) -> None:
    stages = meta.get("stages", [])
    if not stages:
        return
    cards = []
    for i, s in enumerate(stages, start=1):
        secs = f"{s['seconds']:.1f} s" if s.get("seconds") is not None else ""
        cards.append(f'<div class="gs-step {esc(s["status"])}"><div class="h"><span>{i}. {esc(s["name"])}</span>'
                   f'<span class="st">{esc(s["status"].upper())}</span></div><div class="b">{esc(s["summary"])}</div>'
                   f'<div class="t">{secs}</div></div>')
    md('<div class="gs-stage-grid">' + "".join(cards) + "</div>")


def _alerts(alerts: list[dict]) -> None:
    items = [(data.severity(a["message"]), a["message"]) for a in alerts if not a["message"].startswith("data_note")]
    order = {"critical": 0, "warning": 1, "info": 2}
    items.sort(key=lambda x: order[x[0]])

    def card(level: str, msg: str) -> str:
        kind, _, body = msg.partition(": ")
        return (f'<div class="gs-alert {level}"><b class="lvl">{LEVEL[level]}</b><b>{esc(kind.replace("_", " "))}</b>'
                f'<div>{esc(body or kind)}</div></div>')
    with st.container(key="card_alerts"):
        md(f'<div style="display:flex;justify-content:space-between"><b>Alerts</b>'
           f'<span class="gs-sub" style="margin:0">{len(items)} this run</span></div>')
        if not items:
            st.success("No alerts.")
        md("".join(card(*x) for x in items[:N_ALERTS]))
        if len(items) > N_ALERTS:
            with st.expander(f"Show {len(items) - N_ALERTS} more"):
                md("".join(card(*x) for x in items[N_ALERTS:]))


def _queue(ctx: Ctx, dec: pd.DataFrame, queue: pd.DataFrame) -> None:
    done = data.resolved_reviews(ctx.out)
    with st.container(key="card_queue"):
        open_n = sum(f"review:{d}" not in done for d in queue.decision_id) if len(queue) else 0
        md(f'<div style="display:flex;justify-content:space-between"><b>Needs a person</b>'
           f'<span class="gs-sub" style="margin:0">{open_n} open</span></div>')
        if queue.empty:
            st.success("The review queue is empty.")
            return
        q = queue.merge(dec[["decision_id", "action"]], on="decision_id", how="left")

        def entry(r) -> None:
            reasons = "; ".join(map(str, r.reasons)) if isinstance(r.reasons, list) else str(r.reasons)
            md(f'<div style="border:1px solid #e4e6e1;border-radius:8px;padding:8px 10px;margin:6px 0">'
               f'<div style="display:flex;justify-content:space-between"><b>{esc(r.entity_id)}</b>'
               f'<span class="mono gs-sub" style="margin:0">{esc(r.decision_id)}</span></div>'
               f'<div style="font-size:.84rem">{esc(r.action if isinstance(r.action, str) else "")}</div>'
               f'<div class="gs-sub" style="margin:2px 0 0">{esc(reasons)} · confidence {r.confidence:.2f}</div></div>')
            subj = f"review:{r.decision_id}"
            if subj in done:
                md(pill(f"Resolved: {done[subj].replace('_', ' ')}", "ok"))
                return
            note = st.text_input("Reason for override", key=f"override_reason_{r.decision_id}",
                                 placeholder="Required only when overriding")
            a, b = st.columns(2)
            if a.button("Accept decision", key=f"acc_{r.decision_id}", type="primary", width="stretch"):
                data.record_action(subj, "accepted", ctx.out)
                st.rerun()
            if b.button("Override", key=f"rej_{r.decision_id}", width="stretch"):
                if not note.strip():
                    st.error("Enter a reason before overriding this decision.")
                else:
                    data.record_action(subj, "overridden", ctx.out, details={"reason": note.strip()})
                    st.rerun()
            st.caption("Review actions record your decision. They do not send a schedule to chargers.")
        rows = list(q.itertuples())
        for r in rows[:N_QUEUE]:
            entry(r)
        if len(rows) > N_QUEUE:
            with st.expander(f"{len(rows) - N_QUEUE} more"):
                for r in rows[N_QUEUE:]:
                    entry(r)


def _validation(meta: dict) -> None:
    with st.container(key="card_validation"):
        md("<b>Input validation</b>")
        checks = meta.get("input_checks", [])
        rows = [[esc(c["reason"].replace("_", " ")), f"{c['rows']:,}", pill("flagged", "warn")] for c in checks]
        md(table(["Check", "Rows", ""], rows, num_cols={1}) if rows else
           '<div class="gs-sub">No rows flagged in this run.</div>')
        notes = meta.get("notes", [])
        if notes:
            md('<div class="gs-label" style="margin-top:12px">Data notes</div>' +
               "".join(f'<div style="font-size:.82rem;margin:4px 0">· {esc(n)}</div>' for n in notes))
        md('<div class="gs-sub" style="margin-top:8px">Flagged rows are kept with their reason, never silently '
           "dropped.</div>")


def _detail(dec: pd.DataFrame, done: dict[str, str]) -> None:
    with st.container(key="card_decision"):
        did = st.selectbox("Explain a decision", list(dec.decision_id), key="explain_id",
                           format_func=lambda d: f"{d} · {dec.set_index('decision_id').action[d][:48]}")
        r = dec[dec.decision_id == did].iloc[0]
        e = data.parse_json(r.explanation)
        md(f'<div class="gs-sub mono" style="margin:6px 0 2px">{esc(r.decision_id)} · {r.ts:%Y-%m-%d %H:%M} UTC</div>'
           f'<div style="font-weight:700;font-size:1.05rem">{esc(r.action)}</div>')
        bind = e.get("binding_constraint") if isinstance(e, dict) else None
        text = bind.get("text") if isinstance(bind, dict) else (e.get("reason") if isinstance(e, dict) else None)
        if text:
            md(f'<div style="background:#f3f4f1;border-radius:6px;padding:8px 10px;margin:8px 0">'
               f'<div class="gs-label">Binding constraint or rule</div><div style="font-size:.86rem">{esc(text)}</div></div>')
        facts = [("Status", done.get(f"review:{r.decision_id}", r.status).replace("_", " ")), ("Confidence", f"{r.confidence:.2f}"),
                 ("Inputs", ", ".join(map(str, data.parse_json(r.input_refs))) if r.input_refs else ""),
                 ("Forecast", ", ".join(map(str, data.parse_json(r.forecast_refs))) if r.forecast_refs else "")]
        if isinstance(e, dict):
            for k in ("score", "npv_eur", "payback_years"):
                if e.get(k) is not None:
                    facts.append((k.replace("_", " "), f"{e[k]:,.2f}" if isinstance(e[k], float) else str(e[k])))
            if e.get("review_reasons"):
                facts.append(("Review reasons", "; ".join(e["review_reasons"])))
        md('<div class="gs-label">Inputs and predictions</div>' + table(
            ["", ""], [[esc(k), f"<span class='mono'>{esc(v)}</span>"] for k, v in facts]).replace(
            "<thead><tr><th></th><th></th></tr></thead>", ""))
        attrs = e.get("feature_attributions") if isinstance(e, dict) else None
        if isinstance(attrs, dict) and attrs.get("top_features"):
            items = [(f"{a['feature']} ({a['value']:.3g})", a["contribution"], f"{a['contribution']:+.2f}")
                     for a in attrs["top_features"]]
            md(f'<div class="gs-label" style="margin-top:10px">SHAP, Model A (kWh, {esc(attrs.get("target", "p50"))})</div>'
               + hbars(items))
        with st.expander("Raw explanation JSON"):
            st.json(e)


def _model_card(ctx: Ctx) -> None:
    p = ctx.out / "model_a" / "test_metrics.csv"
    if not p.exists():
        return
    m = pd.read_csv(p, index_col="model")
    lo, hi = load_config()["splits"]["test"]
    rows = [[f"<b>{esc(i)}</b>" if i == "lgbm_quantile" else esc(i), f"{r.mae:.2f}", f"{r.pinball_p50:.2f}",
             f"{r.coverage_p10_p90:.0%}"] for i, r in m.iterrows()]
    with st.container(key="card_modela"):
        md(f'<b>Model A · held-out test</b><div class="gs-sub" style="margin:2px 0 6px">{lo} to {hi}, rolling '
           "day-ahead forecasts, kWh per site-hour</div>" +
           table(["Model", "MAE", "Pinball P50", "P10-P90 cover"], rows, num_cols={1, 2, 3}))


def _summary(meta: dict, dec: pd.DataFrame, ctx: Ctx, n_review: int) -> None:
    kp = data.read_table("ops_kpis.csv", ctx.out, ts_cols=())
    parts = []
    ops = data.read_json("ops_meta.json", ctx.out, None)
    if kp is not None and ops is not None:
        k = kp.set_index("controller")
        lp, unc = k.loc["lp_p90"], k.loc["uncontrolled"]
        parts.append(f"At hub {ops['hub_id']} the LP schedule delivers {lp.energy_delivered_kwh:.0f} kWh, meets "
                     f"{lp.requests_fully_met_share:.0%} of replayed energy targets and costs €{lp.energy_cost_eur:.2f} versus "
                     f"€{unc.energy_cost_eur:.2f} uncontrolled; transformer overload is "
                     f"{lp.transformer_overload_hours:.1f} h (uncontrolled {unc.transformer_overload_hours:.1f} h).")
    sites = dec[(dec.type == "site") & dec.action.str.startswith("select ")]
    if len(sites):
        parts.append(f"The investment plan selects {len(sites)} sites.")
    parts.append(f"{n_review} of {len(dec)} decisions wait for a person." if n_review else "No decision needs a person.")
    with st.container(key="card_summary"):
        md('<div style="display:flex;justify-content:space-between"><b>Run summary</b>'
           '<span class="gs-label" style="margin:0">template · no LLM</span></div>'
           f'<div style="font-size:.88rem;margin:6px 0">{esc(" ".join(parts))}</div>'
           '<div class="gs-sub">Written from the decision log and KPIs by a fixed template. No decision depends on it.</div>')


def render(ctx: Ctx) -> None:
    try:
        dec, queue = data.load_review_state(ctx.out)
    except FileNotFoundError as exc:
        st.info(str(exc))
        return
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load {ctx.out}: {exc}")
        return
    meta = ctx.run_meta
    done = data.resolved_reviews(ctx.out)
    n_review = sum(f"review:{d}" not in done for d in queue.decision_id)
    if meta:
        _header(meta, n_review)
        st.write("")
        _stages(meta)
        st.write("")
    with st.container(key="log_top"):
        a, b, c = st.columns([1.1, 1.1, 1], gap="medium")
    with a:
        _alerts(data.read_json("alerts.json", ctx.out, []) or [])
    with b:
        _queue(ctx, dec, queue)
    with c:
        _validation(meta)
    st.write("")
    with st.container(key="log_bottom"):
        left, right = st.columns([2.3, 1.1], gap="medium")
    with left:
        with st.container(key="card_declog"):
            md('<div style="display:flex;justify-content:space-between"><b>Decision log</b><span class="gs-sub" '
               'style="margin:0">select a decision on the right to see its inputs, prediction and constraint</span></div>')
            if dec.empty:
                st.info("decision_log.json has no records.")
            else:
                rows = [[f"<span class='mono'>{r.ts:%H:%M}</span>", pill(r.type, "muted"), esc(r.action),
                         esc(r.binding_constraint), _conf(r.confidence),
                         pill(done[f"review:{r.decision_id}"], "ok") if f"review:{r.decision_id}" in done else
                         pill("review", "warn") if r.status == "human_review" else pill("auto", "ok")]
                        for r in dec.itertuples()]
                md(table(["Time", "Step", "Decision", "Caused by", "Confidence", "Status"], rows))
        _summary(meta, dec, ctx, n_review)
    with right:
        if not dec.empty:
            _detail(dec, done)
        _model_card(ctx)
