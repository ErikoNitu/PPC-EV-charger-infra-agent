"""Interactive charging previews from saved world-model artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app import world_model
from app.charts import style_chart
from app.theme import BLUE, RED, TEAL, kpi, md
from app.views import Ctx

_RESULT_KEY = "_world_model_preview"


@st.cache_resource(show_spinner=False)
def _load(directory: str, signature: tuple):
    """A changed metadata or weights signature reloads the saved model."""
    return world_model.load_model(Path(directory))


@st.cache_resource(show_spinner=False)
def _load_sessions(directory: str, signature: tuple):
    return world_model.load_session_model(Path(directory))


def _session_controls(ctx: Ctx, grid_model):
    directory = None
    try:
        directory = world_model.find_session_model_dir(ctx.out)
        signature = world_model.session_artifact_signature(directory)
        model = _load_sessions(str(directory.resolve()), signature)
        sites = model.metadata["sites"]
        if not sites:
            raise ValueError("the session model contains no charging sites")
        train_end = pd.Timestamp(model.metadata["train_end"])
        train_end = train_end.tz_localize("UTC") if train_end.tzinfo is None else train_end.tz_convert("UTC")
        if pd.isna(train_end):
            raise ValueError("the session model has an invalid training cutoff")
    except Exception as exc:  # noqa: BLE001 - the learned behavior model is optional
        st.session_state.pop(_RESULT_KEY, None)
        missing = directory is None or not (directory / "behavior_model.json").exists()
        if missing:
            st.info(f"Session model unavailable: {exc}. Train a session model to predict vehicle arrivals, "
                    "dwell times and charging-need proxies. The aggregate queue preview remains available.")
            st.code("python -m gridsight.extra.world_model train-sessions "
                    "--sessions data/processed/sessions_palo_alto.parquet --out outputs/session_world_model",
                    language="bash")
        else:
            st.error(f"Could not load the session model: {exc}")
        return None
    sources = model.metadata.get("sources", [])
    if not isinstance(sources, (list, tuple, set)):
        sources = [sources]
    training_source = ("synthetic demo sessions" if model.metadata.get("source_is_synthetic")
                       else "historical sessions" + (f" ({', '.join(map(str, sources))})" if sources else ""))
    st.caption(f"Vehicle scenarios are sampled from a model trained on {training_source}. "
               "Delivered energy is a proxy for charging need; unmet proxy energy does not measure actual unmet driver demand.")
    selection = {"lightgbm_poisson": "LightGBM Poisson", "seasonal_baseline": "seasonal baseline"}.get(
        str(model.metadata.get("arrival_selection")), "LightGBM Poisson")
    validation = model.metadata.get("validation_status")
    if validation == "evaluated":
        st.caption(f"Arrival predictor: {selection}. Validation was evaluated on held-out sessions.")
    else:
        st.caption(f"Arrival predictor: {selection}. Validation is unavailable or has not been recorded for this artifact.")
    if timezone := model.metadata.get("timezone"):
        st.caption(f"Arrival patterns use {timezone} calendar time. Preview timestamps use UTC.")
    st.caption("Both charging caps use the same sampled arrivals, dwell times and proxy needs. "
               "Charging ends when each vehicle departs; the preview begins with no vehicles connected.")
    site = st.selectbox("Charging site", sites, key="wm_session_site")
    try:
        preferred = pd.Timestamp(ctx.run_meta.get("date", train_end))
        preferred = preferred.tz_localize("UTC") if preferred.tzinfo is None else preferred.tz_convert("UTC")
        if pd.isna(preferred):
            preferred = train_end
    except (TypeError, ValueError):
        preferred = train_end
    default_start = max(preferred, train_end).ceil("15min")
    left, right = st.columns([2, 1])
    with left:
        start_text = st.text_input("Forecast start (UTC)", value=default_start.isoformat(), key="wm_session_start")
    with right:
        seed = st.number_input("Scenario seed", min_value=0, max_value=2**32 - 1, value=42, step=1,
                               key="wm_session_seed")
    model_limit = float(grid_model.spec.max_charge_kw)
    minimum = min(0.1, model_limit)
    if "wm_session_charger" in st.session_state:
        bounded = min(model_limit, max(minimum, st.session_state.wm_session_charger))
        if bounded != st.session_state.wm_session_charger:
            st.session_state.wm_session_charger = bounded
    charger = st.number_input("Charger power per vehicle (kW)", min_value=minimum,
                              max_value=model_limit, value=min(6.6, model_limit), step=0.1, key="wm_session_charger")
    st.caption("Each generated vehicle has its own virtual charger with this power limit. "
               "Physical connector availability is not modeled.")
    try:
        start = pd.Timestamp(start_text)
        if pd.isna(start):
            raise ValueError("enter a valid UTC date and time")
        start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
        if start != start.floor("15min"):
            raise ValueError("forecast start must fall on a 15-minute boundary")
        if start < train_end:
            raise ValueError(f"forecast start must be at or after the training cutoff {train_end.isoformat()}")
    except (TypeError, ValueError) as exc:
        st.session_state.pop(_RESULT_KEY, None)
        st.error(f"Invalid forecast start: {exc}")
        return None
    return {"model": model, "directory": str(directory.resolve()), "signature": signature,
            "site_id": site, "start": start, "seed": seed, "charger_max_kw": charger}


def _bounded_number(label: str, key: str, default: float, maximum: float, step: float = 1.0) -> float:
    if key in st.session_state:
        bounded = min(maximum, max(0.0, float(st.session_state[key])))
        if bounded != st.session_state[key]:
            st.session_state[key] = bounded
    return st.number_input(label, min_value=0.0, max_value=float(maximum), value=float(min(default, maximum)),
                           step=step, key=key)


def _chart(frame: pd.DataFrame, field: str, title: str, limits=()) -> alt.Chart:
    frame = frame.copy()
    frame["candidate"] = frame.scenario + " · " + frame.cap_kw.map(lambda cap: f"{cap:g} kW")
    if "ts" in frame:
        frame["ts"] = pd.to_datetime(frame.ts, utc=True).dt.tz_localize(None)
        x = alt.X("ts:T", title="Time (UTC)", axis=alt.Axis(format="%H:%M"))
    else:
        frame["hour"] = frame.step * 0.25
        x = alt.X("hour:Q", title="Hours from start")
    fields = [field]
    if f"actual_{field}" in frame:
        fields.append(f"actual_{field}")
    long = frame.melt(id_vars=[c for c in frame if c not in fields], value_vars=fields,
                      var_name="source", value_name="value")
    long["source"] = long.source.map({field: "World model", f"actual_{field}": "Physics"})
    sources = ["World model", "Physics"] if len(fields) > 1 else ["World model"]
    lines = alt.Chart(long).mark_line().encode(
        x=x, y=alt.Y("value:Q", title=title, scale=alt.Scale(zero=False)),
        color=alt.Color("candidate:N", title="Charging cap", scale=alt.Scale(range=[TEAL, BLUE])),
        strokeDash=alt.StrokeDash("source:N", title=None,
                                 scale=alt.Scale(domain=sources, range=[[1, 0], [5, 3]][:len(sources)])),
        tooltip=["candidate:N", "source:N", alt.Tooltip("value:Q", title=title, format=".4f")])
    if limits:
        rules = alt.Chart(pd.DataFrame({"limit": list(limits)})).mark_rule(color=RED, strokeDash=[3, 3]).encode(
            y="limit:Q")
        lines += rules
    return style_chart(lines, 210)


def _scenario_cards(model, summary: pd.DataFrame, session_mode: bool) -> None:
    """Keep the comparison readable without horizontally scrolling a wide metrics table."""
    limits = model.metadata["grid_limits"]
    columns = st.columns(2, gap="medium")
    for column, (_, row) in zip(columns, summary.iterrows()):
        with column:
            st.markdown(f"**Scenario {row.scenario} · {row.cap_kw:g} kW cap**")
            outstanding = float(row.unmet_departure_kwh if session_mode else row.remaining_kwh)
            items = [
                ("Delivered in preview", f"{row.delivered_kwh:.1f} kWh", "Proxy energy" if session_mode else "Energy delivered", ""),
                ("Unmet at departure" if session_mode else "Remaining energy", f"{outstanding:.1f} kWh",
                 f"{row.pending_kwh:.1f} kWh pending beyond preview" if session_mode else "At the end of the preview",
                 "bad" if outstanding > 1e-6 else "good"),
                ("Peak grid loading", f"{row.peak_loading_pct:.1f}%", f"Limit: {limits['max_loading_pct']:g}%",
                 "bad" if row.peak_loading_pct > limits["max_loading_pct"] else "good"),
                ("Minimum voltage", f"{row.min_voltage_pu:.3f} p.u.", "See the chart for both voltage limits",
                 "bad" if row.min_voltage_pu < limits["voltage_pu"][0] else ""),
            ]
            md('<div class="gs-kpi-grid gs-preview-metrics">' + "".join(kpi(*item) for item in items) + "</div>")


def _results(model, result: dict) -> None:
    if st.button("Verify with physics", key="wm_verify"):
        try:
            with st.spinner("Checking both charging previews with the grid simulator..."):
                result["verified"] = world_model.verify_rollouts(model, result["rollouts"])
                st.session_state[_RESULT_KEY] = result
        except Exception as exc:  # noqa: BLE001 - a failed optional check must leave Operations usable
            st.error(f"The physics check failed: {exc}")
    verified = result.get("verified")
    frame, summary = result["rollouts"], result["summary"]
    if verified is not None:
        frame, physics_summary = verified
        summary = summary.merge(physics_summary, on="scenario", validate="one_to_one")
        st.caption("Physics checked. Missed overloads and missed voltage violations are shown separately; "
                   "false alarms count steps the model marked unsafe but physics marked safe.")
    else:
        st.caption("These are model predictions. Verify with physics to check errors and missed grid violations.")
    labels = {
        "scenario": "Scenario", "cap_kw": "Cap (kW)", "delivered_kwh": "Delivered (kWh)",
        "remaining_kwh": "Remaining (kWh)", "peak_loading_pct": "Peak loading (%)",
        "min_voltage_pu": "Min voltage (p.u.)", "overload_hours": "Overload (h)",
        "voltage_violation_hours": "Voltage violations (h)", "loading_mae": "Loading MAE (percentage points)",
        "voltage_mae": "Voltage MAE (p.u.)", "missed_overload_steps": "Missed overloads (steps)",
        "missed_voltage_steps": "Missed voltage violations (steps)", "false_unsafe_steps": "False alarms (steps)",
        "unmet_departure_kwh": "Departed unmet proxy (kWh)", "pending_kwh": "Pending proxy (kWh)",
        "served_share": "Departed proxy requests met (share)",
        "arrived_proxy_kwh": "Arrived proxy need (kWh)", "n_arrived": "Vehicles arrived",
        "n_departed": "Vehicles departed",
    }
    session_mode = "session_results" in result
    if session_mode:
        labels["delivered_kwh"] = "Proxy energy delivered (kWh)"
        labels["remaining_kwh"] = "Unserved or pending proxy (kWh)"
        labels["overload_hours"] = "Intervals with overload (h)"
        labels["voltage_violation_hours"] = "Intervals with voltage violations (h)"
        st.caption("Grid loading and voltage use the peak charging power within each 15-minute interval. "
                   "Violation hours count whole intervals containing violations; energy accounting follows exact arrival and departure times.")
    _scenario_cards(model, summary, session_mode)
    with st.expander("Detailed comparison and verification metrics"):
        st.dataframe(summary, hide_index=True, width="stretch", column_config=labels)
    left, right = st.columns(2)
    limits = model.metadata["grid_limits"]
    with left:
        st.altair_chart(_chart(frame, "loading_pct", "Transformer loading (%)", [limits["max_loading_pct"]]),
                        width="stretch", theme=None)
    with right:
        st.altair_chart(_chart(frame, "voltage_pu", "Voltage (p.u.)", limits["voltage_pu"]),
                        width="stretch", theme=None)
    energy_label = "Outstanding proxy energy (kWh)" if session_mode else "Energy remaining (kWh)"
    st.altair_chart(_chart(frame, "remaining_kwh", energy_label), width="stretch", theme=None)
    left, right = st.columns(2)
    left.download_button("Download preview CSV", frame.to_csv(index=False), "world_model_preview.csv", "text/csv",
                         key="wm_download_rollouts", width="stretch")
    right.download_button("Download comparison CSV", summary.to_csv(index=False), "world_model_comparison.csv",
                          "text/csv", key="wm_download_summary", width="stretch")
    if session_mode:
        st.markdown("**Predicted arrivals and departures**")
        st.caption("Unmet proxy energy counts vehicles that depart during the preview with energy outstanding. "
                   "Pending energy belongs to vehicles whose departure is later. "
                   "The served share includes departed vehicles with positive proxy need.")
        outcomes = result["session_results"]
        display_columns = [column for column in ("scenario", "cap_kw", "session_id", "site_id", "connect_ts", "disconnect_ts",
                                                 "energy_proxy_kwh", "delivered_kwh", "unmet_departure_kwh", "pending_kwh", "status")
                           if column in outcomes]
        if result["generated_sessions"].empty:
            st.info("No arrivals were sampled for this site, horizon and seed. Try another seed or a longer horizon.")
        st.dataframe(outcomes[display_columns], hide_index=True, width="stretch", column_config={
            "session_id": "Vehicle scenario", "connect_ts": "Arrival (UTC)", "disconnect_ts": "Departure (UTC)",
            "energy_proxy_kwh": "Charging-need proxy (kWh)", "scenario": "Cap scenario", "cap_kw": "Cap (kW)",
            "delivered_kwh": "Proxy delivered (kWh)", "remaining_kwh": "Proxy outstanding (kWh)",
            "unmet_departure_kwh": "Departed unmet proxy (kWh)", "pending_kwh": "Pending proxy (kWh)",
            "status": "Outcome", "source": "Scenario source"})
        left, right = st.columns(2)
        left.download_button("Download vehicle outcomes CSV", outcomes.to_csv(index=False),
                             "world_model_vehicle_outcomes.csv", "text/csv", key="wm_download_sessions", width="stretch")
        right.download_button("Download shared arrival scenario CSV", result["generated_sessions"].to_csv(index=False),
                              "world_model_arrivals.csv", "text/csv", key="wm_download_arrivals", width="stretch")


def render(ctx: Ctx) -> None:
    with st.container(key="card_worldmodel"):
        st.subheader("World model · charging preview")
        directory = None
        try:
            directory = world_model.find_model_dir(ctx.out)
            signature = world_model.artifact_signature(directory)
            model = _load(str(directory.resolve()), signature)
        except Exception as exc:  # noqa: BLE001 - optional model dependencies and artifacts may be absent
            st.session_state.pop(_RESULT_KEY, None)
            if directory is None or not (directory / "model.json").exists():
                st.info(f"World model unavailable: {exc}. Train a world model to enable charging previews, "
                        "then reopen Operations. Choose a different trained directory with GRIDSIGHT_WORLD_MODEL_DIR.")
                st.code("make world-train", language="bash")
            else:
                st.error(f"Could not load the world model: {exc}")
            return
        neural = model.metadata.get("backend") == "neural"
        st.caption(f"{'Neural ensemble' if neural else 'LightGBM'} · {model.spec.rated_kva:g} kVA synthetic transformer "
                   f"· model {directory.name}")
        mode = st.radio("Charging demand", ["Aggregate energy queue", "Predicted vehicle sessions"], horizontal=True,
                        key="wm_demand_mode")
        sessions = None
        if mode == "Predicted vehicle sessions":
            sessions = _session_controls(ctx, model)
            if sessions is None:
                return
        else:
            st.caption("The whole energy queue is available at the start. This preview uses one aggregate queue; "
                       "individual vehicle arrivals and departure deadlines are not replayed.")
        saved, saved_error = None, None
        try:
            saved = (world_model.hub_background(model, ctx.out) if sessions is None else
                     world_model.future_hub_background(model, ctx.out, sessions["start"], 0.25))
        except Exception as exc:  # noqa: BLE001 - unavailable or incompatible hub data leaves the synthetic scenario usable
            saved_error = str(exc)
        options = ["Synthetic background"] + (["Saved hub background"] if saved is not None else [])
        source = st.selectbox("Background load", options, key="wm_background")
        if saved_error and (ctx.out / "ops_meta.json").exists():
            st.caption(f"Saved hub background is unavailable: {saved_error}")
        maximum_horizon = (min(24.0, len(saved) * 0.25)
                           if source == "Saved hub background" and sessions is None else 24.0)
        horizon_key = "wm_horizon" if sessions is None else "wm_session_horizon"
        if horizon_key in st.session_state:
            bounded = min(maximum_horizon, max(0.25, st.session_state[horizon_key]))
            if bounded != st.session_state[horizon_key]:
                st.session_state[horizon_key] = bounded
        initial = 0.0
        if sessions is None:
            left, horizon_container = st.columns(2)
            with left:
                initial = st.number_input("Energy queued at start (kWh)", min_value=0.0, value=120.0, step=5.0,
                                          key="wm_energy")
        else:
            horizon_container = st.container()
        with horizon_container:
            horizon = st.number_input("Horizon (hours)", min_value=0.25, max_value=maximum_horizon,
                                      value=min(8.0 if sessions is None else 24.0, maximum_horizon),
                                      step=0.25, key=horizon_key)
        steps = int(round(horizon * 4))
        if not np.isclose(horizon * 4, steps, rtol=0.0, atol=1e-8):
            st.session_state.pop(_RESULT_KEY, None)
            st.error("Choose a horizon in 15-minute increments (0.25 hours).")
            return
        if source == "Saved hub background":
            if sessions is None:
                base = saved.iloc[:steps]
                st.caption("Background follows the saved hub's assumed grid profile. The charging queue below is hypothetical.")
            else:
                try:
                    base = world_model.future_hub_background(model, ctx.out, sessions["start"], horizon)
                except Exception as exc:  # noqa: BLE001 - retain other Operations components if context fails
                    st.session_state.pop(_RESULT_KEY, None)
                    st.error(f"Could not build the future hub background: {exc}")
                    return
                st.caption("Background uses the hub's assumed grid profile at the selected future timestamps; "
                           "it is an assumed scenario, not a measured background forecast.")
        else:
            left, right = st.columns(2)
            with left:
                start = _bounded_number("Background at start (kW)", "wm_base_start", 32.0, model.spec.max_base_kw)
            with right:
                end = _bounded_number("Background at end (kW)", "wm_base_end", 64.0, model.spec.max_base_kw)
            base = np.linspace(start, end, steps)
        if sessions is not None and not isinstance(base, pd.Series):
            base = pd.Series(base, index=pd.date_range(sessions["start"], periods=steps, freq="15min"),
                             name="base_load_kw")
        left, right = st.columns(2)
        with left:
            cap_a = _bounded_number("Charging cap A (kW)", "wm_cap_a", 20.0, model.spec.max_charge_kw)
        with right:
            cap_b = _bounded_number("Charging cap B (kW)", "wm_cap_b", 60.0, model.spec.max_charge_kw)
        pf, vm = 0.95, 1.0
        if neural:
            with st.expander("Grid conditions"):
                left, right = st.columns(2)
                with left:
                    pf = st.number_input("Power factor", min_value=0.85, max_value=1.0, value=0.95, step=0.01,
                                         key="wm_pf")
                with right:
                    vm = st.number_input("Supply voltage (p.u.)", min_value=0.97, max_value=1.03, value=1.0,
                                         step=0.005, format="%.3f", key="wm_supply")
            st.caption("Ensemble disagreement is not calibrated confidence. Physics verification checks this scenario.")
        fingerprint = (str(directory.resolve()), signature, str(ctx.out.resolve()), initial, horizon, cap_a, cap_b,
                       json.dumps(ctx.run_meta, sort_keys=True, default=str), pf, vm, source,
                       tuple(np.asarray(base, dtype=float)),
                       tuple(str(t) for t in base.index) if isinstance(base, pd.Series) else (), mode,
                       tuple((key, value) for key, value in sessions.items() if key != "model") if sessions else ())
        result = st.session_state.get(_RESULT_KEY)
        if result is not None and result["fingerprint"] != fingerprint:
            st.session_state.pop(_RESULT_KEY)
            result = None
        if st.button("Compare charging caps", type="primary", key="wm_compare", width="stretch"):
            try:
                if sessions is None:
                    rollouts, summary = world_model.compare_caps(model, initial_kwh=initial, base_kw=base,
                                                                 caps_kw=(cap_a, cap_b), power_factor=pf,
                                                                 supply_voltage_pu=vm)
                    result = {"fingerprint": fingerprint, "rollouts": rollouts, "summary": summary}
                else:
                    rollouts, summary, outcomes, generated = world_model.compare_predicted_sessions(
                        model, sessions["model"], site_id=sessions["site_id"], start=sessions["start"],
                        horizon_h=horizon, seed=sessions["seed"], base_kw=base, caps_kw=(cap_a, cap_b),
                        charger_max_kw=sessions["charger_max_kw"], power_factor=pf, supply_voltage_pu=vm)
                    result = {"fingerprint": fingerprint, "rollouts": rollouts, "summary": summary,
                              "session_results": outcomes, "generated_sessions": generated}
                st.session_state[_RESULT_KEY] = result
            except Exception as exc:  # noqa: BLE001 - prediction failures must leave existing Operations usable
                st.session_state.pop(_RESULT_KEY, None)
                st.error(f"Could not compare the charging caps: {exc}")
                return
        if result is not None:
            _results(model, result)
